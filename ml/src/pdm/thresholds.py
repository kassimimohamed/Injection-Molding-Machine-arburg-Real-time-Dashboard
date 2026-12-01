"""Grenzwert nach dem Verfahren gleicher Fehlalarmrate (20 × zweifache Aufteilung der Validierungsrezepturen).

Je Aufteilung (Seeds 0–19) werden die Validierungsrezepturen in zwei Hälften gemischt; in jeder Richtung wird der
Grenzwert als Quantil q der normalen Scores der einen Hälfte gesetzt und alle Kennzahlen auf der anderen Hälfte
gemessen (40 Richtungen, „ehrlich“). Gewählt wird das q aus {0,95 … 0,99}, dessen mittlere Fehlalarmrate 5 % am
nächsten kommt, ohne sie zu überschreiten. Finaler Grenzwert = dieses Quantil aller normalen Validierungsscores.
"""
import numpy as np
import pandas as pd
from scipy.stats import rankdata


class Evaluation:
    """Validierungszyklen mit Abweichungen und die 40 Auswertungsrichtungen."""

    def __init__(self, meta, deviations, n_repeats=20):
        """meta: Tabelle der Validierungszeilen (recipe_id, deviation; 'keine' = normal), Reihenfolge = Scorevektoren."""
        self.meta = meta.reset_index(drop=True)
        self.deviations = list(deviations)
        self.is_clean = self.meta["deviation"].eq("keine").to_numpy()
        self.positive = {d: self.meta["deviation"].eq(d).to_numpy() for d in self.deviations}
        recipes = np.unique(self.meta.loc[self.is_clean, "recipe_id"])
        self.recipes = recipes
        self.directions = []
        for seed in range(n_repeats):
            first = set(np.random.default_rng(seed).permutation(recipes)[: len(recipes) // 2])
            in_first = self.meta["recipe_id"].isin(first).to_numpy()
            self.directions += [(in_first, ~in_first), (~in_first, in_first)]

    def threshold(self, scores, rows, q):
        """Quantil q der normalen Scores in rows (T² + SPE: je Spalte)."""
        return np.quantile(scores[rows & self.is_clean], q, axis=0)

    def metrics(self, scores, thresholds, member):
        """Fehlalarmrate, Erkennungsrate, MCC, ROC-AUC und PR-AUC je Abweichung auf den Zeilen in member."""
        flags, rank = ranked(scores, thresholds)
        clean = member & self.is_clean
        row = {"FPR": float(flags[clean].mean())}
        for name in self.deviations:
            positive = member & self.positive[name]
            pool = positive | clean
            y, f = positive[pool], flags[pool]
            tp, fp, fn, tn = (float(np.sum(m)) for m in (y & f, ~y & f, y & ~f, ~y & ~f))
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn)
            row.update({f"detection__{name}": recall, f"MCC__{name}": mcc(tp, fp, fn, tn),
                        f"ROC__{name}": roc_auc(y, rank[pool]), f"PR__{name}": average_precision(y, rank[pool]),
                        f"precision__{name}": precision,
                        f"F1__{name}": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
                        f"balanced_accuracy__{name}": (recall + tn / (tn + fp)) / 2})
        for metric in ["MCC", "ROC", "PR", "precision", "F1", "balanced_accuracy"]:
            row[f"mean_{metric}"] = float(np.mean([row[f"{metric}__{d}"] for d in self.deviations]))
        return row

    def honest(self, scores, q):
        """Mittelwert (und Standardabweichung) der Kennzahlen über die 40 Richtungen."""
        per = pd.DataFrame([self.metrics(scores, self.threshold(scores, fit, q), test) for fit, test in self.directions])
        row = per.mean().to_dict()
        for column in ["FPR", "mean_MCC", "mean_ROC"]:
            row[f"{column}_sd"] = float(per[column].std(ddof=1))
        return row

    def choose_quantile(self, scores, quantiles, target):
        """Quantil mit mittlerer Fehlalarmrate am nächsten am Ziel, ohne es zu überschreiten (sonst das größte)."""
        by_q = {q: self.honest(scores, q)["FPR"] for q in quantiles}
        allowed = [q for q in quantiles if by_q[q] <= target + 1e-12]
        return (max(allowed, key=lambda v: by_q[v]) if allowed else max(quantiles)), by_q

    def final_threshold(self, scores, q):
        """Finaler Grenzwert: Quantil q aller normalen Validierungsscores."""
        return np.quantile(scores[self.is_clean], q, axis=0)


def ranked(scores, thresholds):
    """Alarm und Rangscore; T² + SPE (zwei Spalten): ODER-Regel, Rang = größeres Verhältnis Statistik / Grenzwert."""
    if scores.ndim == 2:
        return (scores > thresholds).any(axis=1), np.max(scores / thresholds, axis=1)
    return scores > thresholds, scores


def mcc(tp, fp, fn, tn):
    """Matthews-Korrelationskoeffizient (Zählwerte als float, sonst Überlauf bei int32)."""
    denominator = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    return float((tp * tn - fp * fn) / denominator) if denominator > 0 else 0.0


def roc_auc(y, scores):
    """ROC-AUC über Ränge (gleich sklearn.roc_auc_score)."""
    ranks = rankdata(scores)
    n_pos = y.sum()
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * (len(y) - n_pos)))


def average_precision(y, scores):
    """PR-AUC als mittlere Präzision (gleich sklearn.average_precision_score)."""
    order = np.argsort(-scores, kind="mergesort")
    s, t = scores[order], y[order]
    last = np.r_[np.flatnonzero(np.diff(s) != 0), len(s) - 1]
    tps = np.cumsum(t)[last]
    return float(np.sum(np.diff(np.r_[0.0, tps / t.sum()]) * tps / (last + 1)))
