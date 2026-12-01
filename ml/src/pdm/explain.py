"""Diagnose auffälliger Zyklen mit SHAP (Kapitel 10). Reine Analyse: kein neues Modell, kein Training.

Erklärt wird der Score der eingefrorenen Hauptkonfiguration als Funktion der normierten Residuenmerkmale.
Die Beiträge der Merkmale werden zu Signalen (Prozesskurven und Prozessgrößen) und Teilsystemen (Einspritzen,
Nachdruck, Dosieren, Werkzeugbewegung, Auswerfen, Prozessgrößen) zusammengefasst und an synthetischen Abweichungen
mit bekannter Ursache geprüft (MRR, MAP, R-Precision), bevor die Fehlalarme des Tests erklärt werden.
"""
import hashlib
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import deviations, models, residualize
from .config import project_path
from .data import cycle_setpoints, cycle_table, load_raw, prepare_samples
from .features import CORE_DEFINITIONS, build_features, feature_manifest
from .pca import model_inputs
from .split import assign_split

SUBSYSTEMS = ["Einspritzen", "Nachdruck", "Dosieren", "Werkzeugbewegung", "Auswerfen", "Prozessgrößen"]
CURVE_SIGNALS = ["Einspritzdruck", "Einspritzvolumenstrom", "Schneckenvolumen", "Werkzeugweg", "Werkzeuggeschwindigkeit",
                 "Werkzeugkraft", "Auswerferweg", "Auswerfergeschwindigkeit", "Druckmesssystem 3", "Temperaturmesssystem 5"]
PROCESS_SIGNALS = ["Zykluszeit", "Dosierzeit", "Öltemperatur", "Heizzone 5 Ist", "Netzspannung", "Werkzeugsicherungszeit"]
# Referenzstufen der sechs Abweichungstypen (Validierungsnamen) und ihre bekannte Ursache
GROUND_TRUTH = {
    "Einspritzdruck +10 %": (["Einspritzdruck"], ["Einspritzen"]),
    "Nachdruckhöhe −10 %": (["Einspritzdruck"], ["Nachdruck"]),
    "Einspritzvolumenstrom −10 %": (["Einspritzvolumenstrom"], ["Einspritzen"]),
    "Schneckenvolumen +0,5 cm³": (["Schneckenvolumen"], ["Dosieren"]),
    "Werkzeugöffnung +0,6 s": (["Werkzeugweg", "Werkzeuggeschwindigkeit", "Werkzeugkraft", "Auswerferweg", "Auswerfergeschwindigkeit"],
                               ["Werkzeugbewegung", "Auswerfen"]),
    "Auswerferhub −10 %": (["Auswerferweg", "Auswerfergeschwindigkeit"], ["Auswerfen"]),
}
# Rohsignal (Spalte) → Signalname; dient dem Abgleich der Grundwahrheit mit dem Abweichungscode
RAW_TO_SIGNAL = {"einspritzdruck_ist_bar": "Einspritzdruck", "einspritzstrom_ist_cm3_per_s": "Einspritzvolumenstrom",
                 "schneckenvolumen_ist_cm3": "Schneckenvolumen", "werkzeugweg_ist_mm": "Werkzeugweg",
                 "werkzeuggeschwindigkeit_ist_mm_per_s": "Werkzeuggeschwindigkeit", "werkzeugkraft_ist_kn": "Werkzeugkraft",
                 "auswerferweg_ist_mm": "Auswerferweg", "auswerfergeschwindigkeit_ist_mm_per_s": "Auswerfergeschwindigkeit"}
# falscher Einstellwert (Labelkorrektur) → Signale, in denen sich der Fehler zeigen sollte
SETPOINT_SIGNALS = {"Zylinderheizzone": ["Heizzone 5 Ist"], "Nachdruckhöhe": ["Einspritzdruck"], "Nachdruckzeit": ["Einspritzdruck"],
                    "Restkühlzeit": ["Werkzeugweg", "Werkzeuggeschwindigkeit", "Werkzeugkraft", "Zykluszeit"],
                    "Einspritzvolumenstrom": ["Einspritzvolumenstrom"]}
SETPOINT_ORDER = ["Zylinderheizzone", "Nachdruckhöhe", "Nachdruckzeit", "Restkühlzeit", "Einspritzvolumenstrom"]


# ---------------------------------------------------------------------------- Prüfprotokoll
def write_check(path, step, passed, lines):
    """Hängt das Ergebnis einer Prüfung an checks.md an und gibt passed zurück."""
    path = Path(path)
    if not path.exists():
        path.write_text("# Prüfprotokoll – Diagnose mit SHAP (Kapitel 10)\n", encoding="utf-8")
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(f"\n## {step} – {'bestanden' if passed else 'NICHT bestanden'} ({time.strftime('%Y-%m-%d %H:%M')})\n\n")
        handle.write("\n".join(f"- {line}" for line in lines) + "\n")
    return passed


# ---------------------------------------------------------------------------- Schritt 0
def prerequisites(cfg, report="results/t5/checks.md"):
    """Hash-Prüfung des eingefrorenen Modells und Auswertung des Prüfprotokolls des Modelllaufs (keine fehlgeschlagene Prüfung)."""
    import shap
    import sklearn
    inventory = models.verify_frozen(cfg)
    report = project_path(report)
    text = report.read_text(encoding="utf-8") if report.exists() else ""
    failed = [line for line in text.splitlines() if "NICHT bestanden" in line or "CHECK FAILED" in line]
    return {"hashes_ok": True, "n_files": len(inventory), "frozen_model": cfg["paths"]["frozen_model"],
            "verification_report": str(report.relative_to(project_path("."))), "verification_exists": report.exists(),
            "verification_deviations": failed, "shap": shap.__version__, "numpy": np.__version__,
            "pandas": pd.__version__, "scikit-learn": sklearn.__version__}


# ---------------------------------------------------------------------------- Schritt 1
def score_function(frozen):
    """f(X): normierte Residuen (Zeilen = Zyklen) → Score der eingefrorenen Hauptkonfiguration (frozen["main"]).

    Kappung und Standardisierung der Residuen, PCA, gegebenenfalls log T² und log SPE (Trainingsstatistik), Modell der
    Hauptkonfiguration; größer = auffälliger. Nur für einspaltige Scores (nicht T² + SPE).
    """
    name = frozen["main"]
    if frozen["configurations"][name]["family"] == "T² + SPE":
        raise ValueError("T² + SPE hat zwei Scores und ist nicht als eine Funktion erklärbar.")

    def f(X):
        return models.residual_scores(frozen, np.atleast_2d(np.asarray(X, dtype=float)), [name])[name]
    return f


def build_inputs(cfg, frozen):
    """Residuen aller benötigten Zyklen mit dem Projektcode und der eingefrorenen Kette.

    Enthält: Validierung (normale Zyklen + 8 Abweichungsstufen in der Zeilenfolge der gespeicherten Validierungsscores),
    die normalen Testzyklen und – falls im Datensatz – die Zyklen „Düse verstopft“. Rückgabe: (Tabelle der Zeilen,
    Residuen, Rohmerkmale der Düsenzyklen).
    """
    raw = load_raw(cfg)
    split = assign_split(cycle_table(raw, cfg), raw.groupby("cycle_key")[cfg["data"]["recipe_setpoints"]].median(), cfg)
    samples = prepare_samples(raw, cfg)
    labels = split[["cycle_key", "recipe_id", "split"]]
    val = split[split.split.eq("validation")].sort_values(["cycle_start", "cycle_key"])
    dev_samples, dev_meta = deviations.apply_deviations(samples, val.cycle_key, list(deviations.validation_deviations(cfg).items()),
                                                        lambda key, i: f"{key}__dev{i}")
    dev_labels = dev_meta.assign(recipe_id=val.set_index("cycle_key").loc[dev_meta.source_key, "recipe_id"].to_numpy(), split="validation")
    used = split[split.split.isin(["train", "validation", "test_seen_recipe", "test_unseen_recipe", "isolated_known_anomaly"])]
    frame = pd.concat([samples[samples.cycle_key.isin(used.cycle_key)], dev_samples])
    feats = build_features(frame, pd.concat([labels, dev_labels[["cycle_key", "recipe_id", "split"]]]), cfg)
    setpoints = cycle_setpoints(frame)
    group = {"validation": "Validierung", "test_seen_recipe": "Test bekannte Rezepturen",
             "test_unseen_recipe": "Test neue Rezepturen", "isolated_known_anomaly": "Düse verstopft"}
    rows = pd.concat([
        val.assign(deviation="keine", source_key=val.cycle_key)[["cycle_key", "source_key", "recipe_id", "deviation"]].assign(group="Validierung"),
        dev_labels.assign(deviation=dev_meta.label.to_numpy())[["cycle_key", "source_key", "recipe_id", "deviation"]].assign(group="Validierung"),
        split[split.split.isin(["test_seen_recipe", "test_unseen_recipe", "isolated_known_anomaly"])]
        .assign(deviation="keine", source_key=lambda d: d.cycle_key, group=lambda d: d.split.map(group))[["cycle_key", "source_key", "recipe_id", "deviation", "group"]],
    ], ignore_index=True)
    rows["source_group"] = split.set_index("cycle_key").loc[rows.source_key, "source_group"].to_numpy()
    residuals = residualize.normalized_residuals(feats.loc[rows.cycle_key], setpoints.loc[rows.cycle_key], frozen["scaler"],
                                                 frozen["compressors"], frozen["recipe_regressor"])
    nozzle_raw = feats.loc[rows.cycle_key[rows.group.eq("Düse verstopft")], frozen["scaler"]["features"]]
    return rows, residuals.reset_index(drop=True), nozzle_raw


def reproduction_check(f, rows, residuals, frozen):
    """Maximale Abweichung von f zu den gespeicherten Validierungsscores und den Testscores aus Notebook 04."""
    stored_val = frozen["validation_scores"][models.config_score_key(frozen)]
    val = rows.group.eq("Validierung").to_numpy()
    val_diff = float(np.max(np.abs(f(residuals[val].to_numpy()) - stored_val)))
    per_cycle = pd.read_csv(project_path("results/tables/per_cycle_test.csv")).set_index("cycle_key")
    test = rows.cycle_key.isin(per_cycle.index).to_numpy()
    test_diff = float(np.max(np.abs(f(residuals[test].to_numpy()) - per_cycle.loc[rows.cycle_key[test], "score"].to_numpy())))
    return {"validation_rows": int(val.sum()), "validation_max_abs_diff": val_diff, "test_rows": int(test.sum()), "test_max_abs_diff": test_diff}


# ---------------------------------------------------------------------------- Schritt 2
def feature_map(features):
    """Ordnet jedes Residuenmerkmal genau einem Signal und einem Teilsystem zu.

    Regeln: Phasenmerkmal → Signal und Phase seiner Definition (Werkzeug → Werkzeugbewegung); kanalübergreifendes
    Merkmal → erstes Signal; Prozessgrößen → Teilsystem Prozessgrößen; Einspritzdruck: Spitze, Spannweite und
    Spitzenzeit → Einspritzen, übrige Kennwerte → Nachdruck (die Druckkurve wird zeitlich vom Nachdruck bestimmt).
    """
    manifest = feature_manifest(features)
    core = CORE_DEFINITIONS.set_index("feature")
    by_signal = {"Einspritzvolumenstrom": "Einspritzen", "Schneckenvolumen": "Dosieren", "Werkzeugweg": "Werkzeugbewegung",
                 "Werkzeuggeschwindigkeit": "Werkzeugbewegung", "Werkzeugkraft": "Werkzeugbewegung",
                 "Auswerferweg": "Auswerfen", "Auswerfergeschwindigkeit": "Auswerfen"}
    phase_sub = {"Einspritzen": "Einspritzen", "Nachdruck": "Nachdruck", "Dosieren": "Dosieren", "Werkzeug": "Werkzeugbewegung",
                 "Auswerfen": "Auswerfen", "Prozessgrößen": "Prozessgrößen"}
    rows = []
    for f in features:
        signal = manifest.at[f, "signals"].split(", ")[0]
        if f.startswith("core__"):
            subsystem, rule = phase_sub[core.at[f, "phase"]], "Phasenmerkmal: Phase der Definition"
        elif signal in PROCESS_SIGNALS:
            subsystem, rule = "Prozessgrößen", "Prozessgröße"
        elif signal == "Einspritzdruck":
            injection = f.startswith("cross__") or any(s in f for s in ["__max", "__range", "__peak_time_ratio"])
            subsystem = "Einspritzen" if injection else "Nachdruck"
            rule = "Einspritzdruck: Spitze/Spannweite/Spitzenzeit bzw. Arbeit" if injection else "Einspritzdruck: Kennwert vom Nachdruck dominiert"
        else:
            subsystem, rule = by_signal[signal], "Signal"
        if f.startswith("cross__"):
            rule += " (erstes Signal)"
        rows.append({"feature": f, "category": manifest.at[f, "category"], "signals_all": manifest.at[f, "signals"],
                     "signal": signal, "subsystem": subsystem, "rule": rule})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------- Schritt 3
def background_sample(frozen, n=100, seed=0):
    """Hintergrund für KernelExplainer: n zufällige Trainingszyklen (Residuen außerhalb der Falte)."""
    table = frozen["residuals_training"]
    columns = [f"residual__{f}" for f in frozen["compressors"]["residual_features"]]
    rows = np.random.default_rng(seed).choice(len(table), n, replace=False)
    return table[columns].to_numpy()[rows]


def shap_values(f, X, background, nsamples, seed=0):
    """Kernel-SHAP-Werte (Zyklen × Merkmale) und Erwartungswert; l1_reg=False, damit alle Merkmale geschätzt werden."""
    import shap
    np.random.seed(seed)
    explainer = shap.KernelExplainer(f, background)
    values = explainer.shap_values(np.asarray(X, dtype=float), nsamples=nsamples, l1_reg=False, silent=True)
    return np.asarray(values), float(explainer.expected_value)


def comparison_contributions(X, frozen):
    """Vergleichsverfahren: |standardisiertes Residuum| je Merkmal (Median und IQR der Trainingsresiduen)."""
    table = frozen["residuals_training"]
    train = table[[f"residual__{f}" for f in frozen["compressors"]["residual_features"]]].to_numpy()
    q1, q3 = np.percentile(train, [25, 75], axis=0)
    iqr = np.where(q3 - q1 > 1e-12, q3 - q1, 1.0)
    return np.abs((np.asarray(X, dtype=float) - np.median(train, axis=0)) / iqr)


def aggregate(contributions, mapping, level):
    """Beitrag je Signal bzw. Teilsystem = Summe der |Merkmalsbeiträge| seiner Merkmale (Spalten in fester Reihenfolge)."""
    frame = pd.DataFrame(np.abs(np.asarray(contributions)), columns=mapping["feature"])
    groups = [g for g in (SUBSYSTEMS if level == "subsystem" else CURVE_SIGNALS + PROCESS_SIGNALS) if g in set(mapping[level])]
    return pd.DataFrame({g: frame[mapping.loc[mapping[level].eq(g), "feature"]].sum(axis=1) for g in groups})


def ranking_spearman(a, b):
    """Spearman-ρ zweier Beitragsvektoren je Zeile (Rangfolge der Signale)."""
    return np.array([spearmanr(x, y)[0] for x, y in zip(np.asarray(a), np.asarray(b))])


# ---------------------------------------------------------------------------- Schritt 5: Rangmetriken
def rank_metrics(scores, relevant_columns):
    """MRR-Anteil (1/Rang des ersten relevanten), Average Precision und R-Precision einer Rangfolge."""
    order = list(pd.Series(scores).sort_values(ascending=False, kind="mergesort").index)
    hits = np.array([g in relevant_columns for g in order])
    ranks = np.flatnonzero(hits) + 1
    R = len(relevant_columns)
    ap = float(np.mean([(i + 1) / r for i, r in enumerate(ranks)]))
    return {"RR": 1.0 / ranks[0], "AP": ap, "RPrec": float(hits[:R].mean())}


def random_expectation(N, R):
    """Analytischer Erwartungswert von RR, AP und R-Precision einer zufälligen Rangfolge (N Gruppen, R relevant)."""
    rr = sum(math.comb(N - k, R - 1) / math.comb(N, R) / k for k in range(1, N - R + 2))
    harmonic = sum(1 / k for k in range(1, N + 1))
    ap = (harmonic + (R - 1) / (N - 1) * (N - harmonic)) / N if N > 1 else 1.0
    return {"RR": rr, "AP": ap, "RPrec": R / N}


def random_metrics(N, R, n_random, rng):
    """Mittel von RR, AP und R-Precision über n_random zufällige Rangfolgen (Rangplätze der R relevanten Gruppen)."""
    positions = np.sort(np.argsort(rng.random((n_random, N)), axis=1)[:, :R] + 1, axis=1)
    ap = ((np.arange(R) + 1) / positions).mean(axis=1)
    return {"RR": float((1.0 / positions[:, 0]).mean()), "AP": float(ap.mean()), "RPrec": float((positions <= R).mean())}


def validation_metrics(contrib_by_method, meta, level, flagged, n_random=1000, seed=0, ground_truth=None):
    """MRR, MAP und R-Precision je Abweichungstyp und gesamt (alle abgewandelten / nur alarmierte Zyklen).

    contrib_by_method: {Verfahren: DataFrame Zyklen × Gruppen}; „Zufall“ wird als Mittel über n_random zufällige
    Rangfolgen je Zyklus berechnet und mit dem analytischen Erwartungswert verglichen.
    ground_truth: {Abweichung: (Signale, Teilsysteme)}; Voreinstellung GROUND_TRUTH (Aufgabenstellung).
    """
    ground_truth = ground_truth or GROUND_TRUTH
    rng = np.random.default_rng(seed)
    index = 0 if level == "signal" else 1
    columns = list(next(iter(contrib_by_method.values())).columns)
    rows, per_cycle = [], []
    for i, dev in enumerate(meta.deviation):
        relevant = ground_truth[dev][index]
        for method, frame in contrib_by_method.items():
            per_cycle.append({"row": i, "deviation": dev, "method": method, **rank_metrics(frame.iloc[i], relevant)})
        per_cycle.append({"row": i, "deviation": dev, "method": "Zufall", **random_metrics(len(columns), len(relevant), n_random, rng)})
    per_cycle = pd.DataFrame(per_cycle)
    per_cycle["flagged"] = per_cycle["row"].map(dict(enumerate(np.asarray(flagged))))
    for subset, mask in [("alle", per_cycle.row >= 0), ("alarmiert", per_cycle.flagged)]:
        part = per_cycle[mask]
        for (dev, method), g in list(part.groupby(["deviation", "method"], sort=False)) + list(part.assign(deviation="gesamt").groupby(["deviation", "method"], sort=False)):
            rows.append({"level": level, "subset": subset, "deviation": dev, "method": method, "n": len(g),
                         "MRR": g.RR.mean(), "MAP": g.AP.mean(), "R_Precision": g.RPrec.mean()})
    expected = {dev: random_expectation(len(columns), len(ground_truth[dev][index])) for dev in ground_truth}
    return pd.DataFrame(rows), expected


# ---------------------------------------------------------------------------- Teilsystem-Grundwahrheit aus dem Code
PHASE_TO_SUBSYSTEM = {"Schließen": "Werkzeugbewegung", "Einspritzen": "Einspritzen", "Nachdruck": "Nachdruck", "Dosieren": "Dosieren",
                      "Restkühlzeit": None, "Öffnen": "Werkzeugbewegung", "Auswerfen": "Auswerfen"}


def phase_labels(cycle):
    """Phase je Abtastwert des eigenen Zyklus aus den Phasenmarken (Priorität: Auswerfen > Öffnen > … > Schließen)."""
    from .phase_check import EJECTOR_LIMIT_MM, landmarks, own_cycle
    own = own_cycle(cycle)
    t = own["time_s"].to_numpy(float)
    lm = landmarks(cycle)
    ejector = own["auswerferweg_ist_mm"].to_numpy(float)
    eject_start = lm["Auswerfen"]
    after = np.flatnonzero((t > eject_start) & (ejector < EJECTOR_LIMIT_MM)) if np.isfinite(eject_start) else []
    eject_end = t[after[0]] if len(after) else np.nan
    conditions = [(t >= eject_start) & (t <= eject_end), t >= lm["Werkzeugöffnung"], t > lm["Dosierende"],
                  (t >= lm["Dosierbeginn"]) & (t <= lm["Dosierende"]), t >= lm["Umschaltpunkt"], t >= lm["Einspritzbeginn"]]
    labels = np.select(conditions, ["Auswerfen", "Öffnen", "Restkühlzeit", "Dosieren", "Nachdruck", "Einspritzen"], default="Schließen")
    return own.index, labels


def deviation_effects(samples, cycle_keys, cfg, share_min=0.10):
    """Welche Signale und Phasen jede Abweichung (Referenzstufe) tatsächlich verändert.

    Je Abweichung und Rohsignal: Summe |Δ| über die eigenen Zyklen der Validierungszyklen, aufgeteilt nach Phase.
    Eine Phase gilt als verändert, wenn sie mindestens share_min (10 %) der gesamten Änderung des Signals trägt.
    """
    funcs = {k: v for k, v in deviations.validation_deviations(cfg).items() if k in GROUND_TRUTH}
    rows = []
    grouped = samples[samples.cycle_key.isin(cycle_keys)].groupby("cycle_key", sort=False)
    for name, func in funcs.items():
        totals = {}
        for _, cycle in grouped:
            index, labels = phase_labels(cycle)
            changed = func(cycle)
            for column, signal in RAW_TO_SIGNAL.items():
                delta = np.abs(changed.loc[index, column].to_numpy(float) - cycle.loc[index, column].to_numpy(float))
                for phase in PHASE_TO_SUBSYSTEM:
                    totals[(signal, phase)] = totals.get((signal, phase), 0.0) + float(np.nansum(delta[labels == phase]))
        for signal in RAW_TO_SIGNAL.values():
            total = sum(totals[(signal, p)] for p in PHASE_TO_SUBSYSTEM)
            if total <= 0:
                continue
            for phase in PHASE_TO_SUBSYSTEM:
                share = totals[(signal, phase)] / total
                rows.append({"deviation": name, "signal": signal, "phase": phase, "subsystem": PHASE_TO_SUBSYSTEM[phase] or "–",
                             "share_of_change": round(share, 4), "changed": share >= share_min})
    return pd.DataFrame(rows)


def code_subsystem_truth(effects, mapping):
    """Teilsystem-Grundwahrheit je Abweichung aus dem Abweichungscode.

    Ein Teilsystem zählt, wenn (1) der Code ein Signal in einer Phase dieses Teilsystems verändert (≥ 10 % der
    Änderung des Signals) und (2) das Teilsystem Merkmale dieses Signals enthält – nur dann kann die Erklärung über
    das veränderte Signal überhaupt auf das Teilsystem zeigen. Restkühlzeit gehört zu keinem Teilsystem.
    """
    out = {}
    for name, g in effects[effects.changed].groupby("deviation", sort=False):
        found = set()
        for signal, part in g.groupby("signal"):
            has_features = set(mapping.loc[mapping.signal.eq(signal), "subsystem"])
            found |= set(part.subsystem) & has_features
        out[name] = [s for s in SUBSYSTEMS if s in found]
    return out


def validation_samples(cfg):
    """Rohdaten (vorbereitet) der Validierungszyklen."""
    raw = load_raw(cfg)
    split = assign_split(cycle_table(raw, cfg), raw.groupby("cycle_key")[cfg["data"]["recipe_setpoints"]].median(), cfg)
    keys = split.loc[split.split.eq("validation"), "cycle_key"]
    return prepare_samples(raw[raw.cycle_key.isin(keys)], cfg)


def write_effects(effects, pressure_scope, truth, path):
    """deviation_effects.csv (Anteile je Abweichung, Signal, Phase) und .md mit Druckmerkmalen und Grundwahrheit."""
    path = Path(path)
    effects.to_csv(path.with_suffix(".csv"), index=False, encoding="utf-8-sig")
    table = effects[effects.share_of_change > 0].pivot_table(index=["deviation", "signal"], columns="phase", values="share_of_change",
                                                              fill_value=0, sort=False)[list(PHASE_TO_SUBSYSTEM)]
    lines = ["# Wirkung der Abweichungen (Referenzstufe) je Signal und Phase", "",
             "Anteil der gesamten Änderung |Δ| eines Signals, der in die Phase fällt (Validierungszyklen, eigene Zyklen; "
             "Phasen aus den Marken der Phasenprüfung). Eine Phase gilt als verändert ab 10 %.", "",
             "| Abweichung | Signal | " + " | ".join(table.columns) + " |", "|---|---|" + "---|" * len(table.columns)]
    lines += [f"| {d} | {s} | " + " | ".join(f"{v:.3f}" for v in row) + " |" for (d, s), row in table.iterrows()]
    lines += ["", "## Druckmerkmale: ganze Kurve oder eine Phase (bestehende Zuordnung)", "", "| Merkmal | Signal | Teilsystem | Umfang |", "|---|---|---|---|"]
    lines += [f"| {r.feature} | {r.signal} | {r.subsystem} | {r.scope} |" for r in pressure_scope.itertuples()]
    lines += ["", "## Grundwahrheit je Abweichungstyp", "", "| Abweichung | Signale | Teilsysteme (vorgegeben) | Teilsysteme (aus dem Code) |", "|---|---|---|---|"]
    lines += [f"| {d} | {', '.join(truth[d][0])} | {', '.join(GROUND_TRUTH[d][1])} | {', '.join(truth[d][1])} |" for d in GROUND_TRUTH]
    path.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")


def subsystem_old_new(metrics_all):
    """Teilsystemmetriken nebeneinander: vorgegebene (alt) und aus dem Code abgeleitete (neu) Grundwahrheit."""
    keys = ["subset", "deviation", "method"]
    old = metrics_all[metrics_all.level.eq("subsystem_vorgabe")].set_index(keys)[["MRR", "MAP", "R_Precision"]]
    new = metrics_all[metrics_all.level.eq("subsystem")].set_index(keys)[["MRR", "MAP", "R_Precision", "n"]]
    out = new.join(old, rsuffix="_alt").reset_index()
    out = out.rename(columns={"MRR": "MRR_neu", "MAP": "MAP_neu", "R_Precision": "R_Precision_neu"})
    return out[["subset", "deviation", "method", "n", "MRR_alt", "MRR_neu", "MAP_alt", "MAP_neu", "R_Precision_alt", "R_Precision_neu"]]


def pressure_feature_scope(mapping):
    """Druckmerkmale: ganze Kurve (statistische Kennwerte, kanalübergreifend) oder eine Phase (Phasenmerkmale)."""
    pressure = mapping[mapping.signals_all.str.contains("Einspritzdruck")].copy()
    core = CORE_DEFINITIONS.set_index("feature")
    pressure["scope"] = [f"eine Phase ({core.at[f, 'phase']})" if f.startswith("core__") else "ganze Kurve" for f in pressure.feature]
    return pressure[["feature", "signal", "subsystem", "scope"]]


def code_ground_truth(cfg):
    """Signale, die der Abweichungscode tatsächlich verändert (Abgleich mit der vorgegebenen Grundwahrheit)."""
    t = np.linspace(0, 10, 201)
    probe = pd.DataFrame({c: np.sin(t + i) * 10 + 20 for i, c in enumerate(RAW_TO_SIGNAL)})
    probe["time_s"] = t
    probe["einspritzstrom_ist_cm3_per_s"] = np.r_[np.full(20, 20.0), np.full(181, 0.0)]  # Einspritzen, dann Umschalten
    probe["werkzeuggeschwindigkeit_ist_mm_per_s"] = np.r_[np.zeros(120), np.full(81, -400.0)]  # Öffnung bei t = 6 s
    probe["influx_nachdruckzeit_s"] = 1.0
    out = {}
    for name, func in deviations.validation_deviations(cfg).items():
        if name not in GROUND_TRUTH:
            continue
        changed = func(probe.copy())
        out[name] = sorted(RAW_TO_SIGNAL[c] for c in RAW_TO_SIGNAL if not np.allclose(changed[c].to_numpy(float), probe[c].to_numpy(float)))
    return out


# ---------------------------------------------------------------------------- Schritt 6
def wrong_setpoints(log):
    """Welche Einstellwerte die Labelkorrektur geändert hat (T/p/t/tc/V), je umbenanntem Zyklus."""
    out = {}
    for key, r in log[log.action.eq("relabel")].iterrows():
        old = [float(x) for x in str(r.old_setpoints_T_p_t_tc_V).split("/")]
        new = [float(x) for x in str(r.new_setpoints_T_p_t_tc_V).split("/")]
        out[key] = [SETPOINT_ORDER[i] for i in range(5) if not np.isclose(old[i], new[i])]
    return out


def false_alarm_table(meta, signal_contrib, subsystem_contrib, log):
    """Je Fehlalarm: Top-3-Signale, Top-Teilsystem und Abgleich mit dem später korrigierten Einstellwert."""
    wrong = wrong_setpoints(log)
    rows = []
    for i, r in meta.reset_index(drop=True).iterrows():
        top = signal_contrib.iloc[i].sort_values(ascending=False)
        share = top / top.sum()
        expected = sorted({s for sp in wrong.get(r.cycle_key, []) for s in SETPOINT_SIGNALS[sp]})
        rows.append({"cycle_key": r.cycle_key, "group": r.group, "source_group": r.source_group, "recipe_id": r.recipe_id,
                     "top1_signal": top.index[0], "top1_share": round(float(share.iloc[0]), 3), "top2_signal": top.index[1],
                     "top3_signal": top.index[2], "top_subsystem": subsystem_contrib.iloc[i].idxmax(),
                     "label_action": log.action.get(r.cycle_key, ""), "wrong_setpoints": ", ".join(wrong.get(r.cycle_key, [])),
                     "expected_signals": ", ".join(expected),
                     "top1_matches": (top.index[0] in expected) if expected else None,
                     "top3_matches": bool(set(top.index[:3]) & set(expected)) if expected else None})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------- Schritt 7: Abbildungen
def _style():
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    return plt


def figure_example(signal_row, title, path):
    """Abbildung 10.1: Signalbeiträge eines alarmierten abgewandelten Zyklus (Balkendiagramm)."""
    plt = _style()
    s = signal_row.sort_values()
    fig, ax = plt.subplots(figsize=(6.3, 3.6))
    ax.barh(s.index, s.values, color="#2f4b7c")
    ax.set_xlabel("Beitrag zum Anomaliescore (Σ |SHAP| der Merkmale)")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def figure_mrr(table, expected, level, path):
    """Abbildung 10.2: MRR je Abweichungstyp – SHAP, Vergleichsverfahren, Zufall (analytische Erwartung als Strich)."""
    plt = _style()
    part = table[(table.level == level) & (table.subset == "alle") & (table.deviation != "gesamt")]
    devs = list(GROUND_TRUTH)
    x = np.arange(len(devs))
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    for offset, (method, color) in zip([-0.27, 0, 0.27], [("SHAP", "#2f4b7c"), ("Vergleich |z|", "#f95d6a"), ("Zufall", "#bbbbbb")]):
        values = [part[(part.deviation == d) & (part.method == method)].MRR.iloc[0] for d in devs]
        ax.bar(x + offset, values, 0.27, label=method, color=color)
    ax.scatter(x + 0.27, [expected[d]["RR"] for d in devs], marker="_", s=200, color="black", label="Zufall (Erwartung)")
    ax.set_xticks(x)
    ax.set_xticklabels([d.replace(" ", "\n", 1) for d in devs], fontsize=7)
    ax.set_ylabel(f"MRR ({'Signal' if level == 'signal' else 'Teilsystem'})")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def figure_false_alarms(fa_table, path):
    """Abbildung 10.3: Top-Teilsystem der Testfehlalarme, bekannte vs. neue Rezepturen (Anteil in %)."""
    plt = _style()
    shares = pd.crosstab(fa_table.top_subsystem, fa_table.group, normalize="columns").reindex(SUBSYSTEMS).fillna(0) * 100
    x = np.arange(len(SUBSYSTEMS))
    fig, ax = plt.subplots(figsize=(6.3, 3.4))
    for offset, (group, color) in zip([-0.2, 0.2], [("Test bekannte Rezepturen", "#2f4b7c"), ("Test neue Rezepturen", "#f95d6a")]):
        ax.bar(x + offset, shares.get(group, pd.Series(0, index=SUBSYSTEMS)).values, 0.4, label=group, color=color)
    ax.set_xticks(x)
    ax.set_xticklabels(SUBSYSTEMS, fontsize=8, rotation=15)
    ax.set_ylabel("Anteil der Fehlalarme [%]")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def to_markdown(frame, path, title, note=""):
    """Speichert eine Tabelle als CSV und Markdown (gleicher Dateiname)."""
    path = Path(path)
    frame.to_csv(path.with_suffix(".csv"), index=False, encoding="utf-8-sig")
    fmt = lambda v: f"{v:.3f}" if isinstance(v, (float, np.floating)) else str(v)
    lines = [f"# {title}", "", note, "", "| " + " | ".join(map(str, frame.columns)) + " |", "|" + "---|" * frame.shape[1]]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    path.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")


def file_sha256(path):
    """SHA-256 einer Datei (für Protokolle)."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
