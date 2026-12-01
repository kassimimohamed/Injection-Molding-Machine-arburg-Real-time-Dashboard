"""Bewertung nach den sechs Kernkriterien (Validierung) und den Testkriterien.

Kernkriterien (Validierung, ehrlich über 40 Richtungen):
  K1 Fehlalarmrate ≤ 5 %   K2 mittlerer MCC ≥ 0,30   K3 mittlere ROC-AUC ≥ 0,80
  K4 Abdeckung: Erkennung ≥ 50 % bei ≥ 4 von 6 Abweichungstypen (Referenzstufen)
  K5 max |Spearman ρ| des Scores mit den 5 Einstellwerten ≤ 0,3   K6 Variationskoeffizient des Grenzwerts über
  1000 Bootstrap-Stichproben der Validierungsrezepturen ≤ 0,20
Test zusätzlich: Fehlalarmrate neue Rezepturen ≤ 10 %, Recall „Düse verstopft“ ≥ 0,90.
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .data import SETPOINT_COLUMNS
from .thresholds import average_precision, mcc, ranked, roc_auc

SETPOINT_LABEL = dict(zip(SETPOINT_COLUMNS, ["Zylinderheizzone", "Nachdruckhöhe", "Nachdruckzeit", "Restkühlzeit",
                                             "Einspritzvolumenstrom"]))


def bootstrap_rows(clean_recipe, n=1000, seed=42):
    """Zeilenindizes von n Bootstrap-Stichproben der Rezepturen (ganze Rezepturen werden gezogen)."""
    recipes = np.unique(clean_recipe)
    rows = {r: np.flatnonzero(clean_recipe == r) for r in recipes}
    rng = np.random.default_rng(seed)
    return [np.concatenate([rows[r] for r in rng.choice(recipes, len(recipes), replace=True)]) for _ in range(n)]


def threshold_cv(clean_scores, q, boot):
    """Variationskoeffizient des Grenzwerts (T² + SPE: größerer der beiden Werte)."""
    taus = np.array([np.quantile(clean_scores[rows], q, axis=0) for rows in boot])
    return float(np.max(np.atleast_1d(taus.std(axis=0, ddof=1) / np.abs(taus.mean(axis=0)))))


def core_criteria(evaluation, scores, q, setpoints, cfg, boot):
    """Alle sechs Kriterien und Zusatzkennzahlen einer Konfiguration auf der Validierung."""
    honest = evaluation.honest(scores, q)
    clean = evaluation.is_clean
    final_tau = evaluation.final_threshold(scores, q)
    _, clean_rank = ranked(scores[clean], final_tau)
    clean_keys = evaluation.meta.loc[clean, "cycle_key"]
    rho = {SETPOINT_LABEL[c]: float(spearmanr(clean_rank, setpoints.loc[clean_keys, c].to_numpy(float))[0]) for c in SETPOINT_COLUMNS}
    coverage_levels = cfg["deviations"]["coverage_levels"]
    covered = [d for d in coverage_levels if honest[f"detection__{d}"] >= cfg["criteria"]["coverage_detection_min"]]
    c = cfg["criteria"]
    row = {"q": q, "threshold": np.round(np.atleast_1d(final_tau), 4).tolist(), "FPR": honest["FPR"], "FPR_sd": honest["FPR_sd"],
           "MCC": honest["mean_MCC"], "ROC_AUC": honest["mean_ROC"], "coverage": len(covered), "covered": "; ".join(covered),
           "max_abs_rho": max(abs(v) for v in rho.values()), "threshold_CV": threshold_cv(scores[clean], q, boot),
           "precision": honest["mean_precision"], "F1": honest["mean_F1"], "PR_AUC": honest["mean_PR"],
           **{f"rho__{k}": v for k, v in rho.items()}, **{f"detection__{d}": honest[f"detection__{d}"] for d in evaluation.deviations}}
    row["criteria"] = {"K1": row["FPR"] <= c["fpr_known_max"] + 1e-12, "K2": row["MCC"] >= c["mcc_min"],
                       "K3": row["ROC_AUC"] >= c["roc_auc_min"], "K4": row["coverage"] >= c["coverage_min"],
                       "K5": row["max_abs_rho"] <= c["max_abs_rho"], "K6": row["threshold_CV"] <= c["threshold_cv_max"]}
    row["passed"] = int(sum(row["criteria"].values()))
    return row


def test_metrics(cycles, scores, threshold, passed, references):
    """Testkennzahlen eines Modells mit eingefrorenem Grenzwert.

    cycles: Testzeilen mit set ('test_seen' / 'test_unseen' / 'Düse verstopft'), deviation ('keine' = normal), level;
    passed: Phasenprüfung bestanden (sonst Alarm ohne Score); references: {Typ: Referenzstufe}.
    """
    flags = (scores > threshold) | ~passed
    rank = np.where(passed, scores, np.inf)
    out = {}
    for name in ["test_seen", "test_unseen"]:
        clean = (cycles["set"].eq(name) & cycles["deviation"].eq("keine")).to_numpy()
        out[f"FPR__{name}"] = float(flags[clean].mean())
        rows = []
        for kind, ref in references.items():
            pos = (cycles["set"].eq(name) & cycles["deviation"].eq(kind) & cycles["level"].eq(ref)).to_numpy()
            pool = pos | clean
            y, f = pos[pool], flags[pool]
            tp, fp, fn, tn = (float(np.sum(m)) for m in (y & f, ~y & f, y & ~f, ~y & ~f))
            rows.append({"detection": tp / (tp + fn), "MCC": mcc(tp, fp, fn, tn), "ROC": roc_auc(y, rank[pool])})
        frame = pd.DataFrame(rows)
        out[f"MCC__{name}"], out[f"ROC_AUC__{name}"] = float(frame.MCC.mean()), float(frame.ROC.mean())
        out[f"coverage__{name}"] = int((frame.detection >= 0.5).sum())
    nozzle = cycles["deviation"].eq("Düse verstopft").to_numpy()
    out["nozzle_recall"] = float(flags[nozzle].mean())
    out["nozzle_phase_flagged"] = int((~passed & nozzle).sum())
    return out


def detection_per_level(cycles, scores, threshold, passed):
    """Erkennungsrate, MCC und ROC-AUC je Abweichung und Stufe gegen die normalen Zyklen desselben Testsatzes."""
    flags = (scores > threshold) | ~passed
    rank = np.where(passed, scores, np.inf)
    rows = []
    for name in ["test_seen", "test_unseen"]:
        clean = (cycles["set"].eq(name) & cycles["deviation"].eq("keine")).to_numpy()
        for (kind, level), group in cycles[cycles["set"].eq(name) & cycles["deviation"].ne("keine")].groupby(["deviation", "level"], sort=False):
            pos = cycles.index.isin(group.index)
            pool = pos | clean
            y, f = pos[pool], flags[pool]
            tp, fp, fn, tn = (float(np.sum(m)) for m in (y & f, ~y & f, y & ~f, ~y & ~f))
            rows.append({"set": name, "deviation": kind, "level": level, "n": int(pos.sum()), "detection": tp / (tp + fn),
                         "MCC": mcc(tp, fp, fn, tn), "ROC_AUC": roc_auc(y, rank[pool]), "PR_AUC": average_precision(y, rank[pool])})
    return pd.DataFrame(rows)
