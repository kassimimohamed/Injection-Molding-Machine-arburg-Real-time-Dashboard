"""Anomaliemodelle (LOF, Isolation Forest, OCSVM, Autoencoder, T² + SPE) und Laden des eingefrorenen Modells.

Alle Modelle werden nur auf den Trainingszyklen angepasst; der Score ist so gerichtet, dass größer = auffälliger:
  LOF / Isolation Forest: −score_samples, OCSVM: −decision_function, Autoencoder: mittlerer quadratischer
  Rekonstruktionsfehler (Mittel über 3 Seeds), T² + SPE: zwei Spalten (ODER-Regel).
"""
import hashlib
import itertools
import json
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.exceptions import ConvergenceWarning
from sklearn.neighbors import LocalOutlierFactor
from sklearn.neural_network import MLPRegressor
from sklearn.svm import OneClassSVM

from . import residualize
from .pca import model_inputs, t2_spe
from .thresholds import ranked
from .config import project_path

FAMILIES = ["LOF", "Isolation Forest", "OCSVM", "Autoencoder"]


def grid(cfg, family):
    """Alle Einstellungen einer Familie als Liste von Wörterbüchern (Reihenfolge wie im T3-Lauf)."""
    spec = cfg["models"]["grids"][family]
    keys = list(spec)
    settings = [dict(zip(keys, values)) for values in itertools.product(*(spec[k] for k in keys))]
    if family == "Autoencoder":
        for s in settings:
            s["hidden_layer_sizes"] = tuple(s["hidden_layer_sizes"])
    return settings


def fit_score(family, params, train_matrix, eval_matrix, cfg):
    """Passt ein Modell auf den Trainingszyklen an und bewertet die Auswertungszyklen. Gibt (Score, Info) zurück."""
    if family == "Autoencoder":
        errors, iterations, hit_max = [], [], 0
        for seed in cfg["models"]["autoencoder_seeds"]:
            model = MLPRegressor(hidden_layer_sizes=params["hidden_layer_sizes"], alpha=params["alpha"], activation="relu",
                                 solver="adam", early_stopping=True, validation_fraction=0.15, n_iter_no_change=10,
                                 max_iter=cfg["models"]["autoencoder_max_iter"], random_state=seed)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                model.fit(train_matrix, train_matrix)
            hit_max += any(issubclass(w.category, ConvergenceWarning) for w in caught)
            iterations.append(model.n_iter_)
            errors.append(np.mean(np.square(eval_matrix - model.predict(eval_matrix)), axis=1))
        return np.mean(errors, axis=0), {"AE_iterations_mean": float(np.mean(iterations)), "AE_seeds_hit_max_iter": int(hit_max)}
    if family == "LOF":
        model = LocalOutlierFactor(novelty=True, contamination="auto", **params).fit(train_matrix)
        return -model.score_samples(eval_matrix), {}
    if family == "Isolation Forest":
        model = IsolationForest(random_state=cfg["seed"], n_jobs=-1, **params).fit(train_matrix)
        return -model.score_samples(eval_matrix), {}
    model = OneClassSVM(kernel="rbf", **params).fit(train_matrix)
    return -model.decision_function(eval_matrix), {}


def complexity(family, params, n_inputs, train_matrix):
    """Sortierschlüssel (kleiner = einfacher); bei MCC-Abstand ≤ 0,02 wird die einfachste Einstellung gewählt."""
    if family == "LOF":
        return (params["n_neighbors"], params["metric"] != "euclidean")
    if family == "Isolation Forest":
        return (params["n_estimators"], params["max_samples"], params["max_features"])
    if family == "OCSVM":
        gamma = 1 / (n_inputs * train_matrix.var()) if params["gamma"] == "scale" else params["gamma"]
        return (-params["nu"], gamma)
    if family == "T² + SPE":
        return (0,)
    sizes = [n_inputs, *params["hidden_layer_sizes"], n_inputs]
    return (sum(a * b + b for a, b in zip(sizes[:-1], sizes[1:])), -params["alpha"])


def run_search(variants, evaluation, cfg, pca=None, Z_eval=None):
    """Vollständige Modellsuche des T3-Laufs (rechenintensiv, im Notebook nur mit RUN_SEARCH = True).

    variants: {Variante: (Trainingsmatrix, Auswertungsmatrix)}; evaluation: thresholds.Evaluation der Validierung.
    Je Konfiguration wird die Einstellung mit dem höchsten ehrlichen mittleren MCC bei q 0,95 gewählt
    (innerhalb von 0,02 → einfachste). T² + SPE (Variante B) wird ohne Einstellungen mitgeführt.
    Gibt (Gitterergebnisse, gewählte Einstellungen, Scores je Schlüssel) zurück.
    """
    q, margin = cfg["thresholds"]["selection_quantile"], cfg["thresholds"]["simplicity_margin"]
    rows, scores = [], {}
    for variant, (train_matrix, eval_matrix) in variants.items():
        for family in FAMILIES:
            for params in grid(cfg, family):
                key = score_key(variant, family, params)
                scores[key], info = fit_score(family, params, train_matrix, eval_matrix, cfg)
                rows.append({"variant": variant, "family": family, "params": json.dumps(params),
                             "complexity": complexity(family, params, train_matrix.shape[1], train_matrix),
                             **info, **evaluation.honest(scores[key], q)})
    if pca is not None:
        key = score_key("B", "T² + SPE", "{}")
        scores[key] = np.column_stack(t2_spe(pca, Z_eval))
        rows.append({"variant": "B", "family": "T² + SPE", "params": "{}", "complexity": (0,), **evaluation.honest(scores[key], q)})
    results = pd.DataFrame(rows)
    chosen = []
    for (variant, family), frame in results.groupby(["variant", "family"], sort=False):
        near = frame[frame.mean_MCC >= frame.mean_MCC.max() - margin]
        chosen.append(near.loc[sorted(near.index, key=lambda i: near.loc[i, "complexity"])[0]])
    return results.drop(columns="complexity"), pd.DataFrame(chosen).drop(columns="complexity"), scores


def model_score(family, model, inputs, Z, pca):
    """Score eines angepassten Modells (gleiche Richtung wie fit_score: größer = auffälliger); T² + SPE: zwei Spalten."""
    if family in ("LOF", "Isolation Forest"):
        return -model.score_samples(inputs)
    if family == "OCSVM":
        return -model.decision_function(inputs)
    if family == "Autoencoder":
        return np.mean([np.mean(np.square(inputs - m.predict(inputs)), axis=1) for m in model], axis=0)
    return np.column_stack(t2_spe(pca, Z))


def residual_scores(frozen, residuals, names=None):
    """Scores der eingefrorenen Konfigurationen aus normierten Residuen {Name: Score}."""
    Z = residualize.standardized(np.asarray(residuals, dtype=float), frozen["compressors"])
    pca = frozen["pca"]["pca"]
    inputs = model_inputs(pca, Z, frozen["c_variant_log_t2_spe_stats"])
    out = {}
    for name in names or frozen["configurations"]:
        c = frozen["configurations"][name]
        out[name] = model_score(c["family"], c["model"], inputs[c["variant"]], Z, pca)
    return out


def frozen_scores(frozen, features, setpoints):
    """Scores aller eingefrorenen Konfigurationen für neue Zyklen {Name: Score} (Hauptkonfiguration: frozen["main"])."""
    resid = residualize.normalized_residuals(features, setpoints, frozen["scaler"], frozen["compressors"], frozen["recipe_regressor"])
    return residual_scores(frozen, resid)


def alarms(frozen, name, scores):
    """Alarm je Zyklus: Score > τ (T² + SPE: eine der beiden Kennzahlen über ihrem Grenzwert)."""
    flags, _ = ranked(np.asarray(scores), np.asarray(frozen["configurations"][name]["threshold"]))
    return flags


def score_key(variant, family, params):
    """Schlüssel der gespeicherten Validierungsscores (validation_scores.npz)."""
    return "|".join([variant, family, params if isinstance(params, str) else json.dumps(params)])


def config_score_key(frozen, name=None):
    """Schlüssel der gespeicherten Validierungsscores einer eingefrorenen Konfiguration (Voreinstellung: Hauptkonfiguration)."""
    c = frozen["configurations"][name or frozen["main"]]
    return score_key(c["variant"], c["family"], c["params"] if c["params"] else "{}")


# ---------------------------------------------------------------------------- eingefrorenes Modell
def verify_frozen(cfg):
    """Prüft die SHA-256-Werte aller Dateien im Ordner paths.frozen_model gegen frozen_objects.csv."""
    folder = project_path(cfg["paths"]["frozen_model"])
    inventory = pd.read_csv(folder / "frozen_objects.csv")
    for _, row in inventory.iterrows():
        digest = hashlib.sha256((folder / row.file).read_bytes()).hexdigest()
        if digest != row.sha256:
            raise RuntimeError(f"SHA-256 stimmt nicht: {row.file}")
    return inventory


def load_frozen(cfg):
    """Lädt die eingefrorenen Objekte (nach Hash-Prüfung) als Wörterbuch.

    Gemeinsame Form beider Ablagen: frozen["configurations"] = {Name: {model, variant, family, params, q, threshold}},
    frozen["main"] = Name der Hauptkonfiguration. T4/T5-Ablage: thresholds.json mit "configurations" (Modelldateien je
    Konfiguration, step5_freeze.py); T3-Ablage: lof_C/B/A.joblib und thresholds.json mit "thresholds".
    Die T3-Dateien wurden mit den Modulnamen 'final_features_preprocessing' und 'robust_preprocessing' gespeichert;
    beide Namen werden hier auf pdm.residualize abgebildet, damit die Dateien unverändert (gleicher Hash) bleiben.
    """
    verify_frozen(cfg)
    sys.modules.setdefault("final_features_preprocessing", residualize)
    sys.modules.setdefault("robust_preprocessing", residualize)
    folder = project_path(cfg["paths"]["frozen_model"])
    frozen = {name: joblib.load(folder / f"{name}.joblib") for name in
              ["scaler", "compressors", "recipe_regressor", "pca", "c_variant_log_t2_spe_stats"]}
    thresholds = json.loads((folder / "thresholds.json").read_text(encoding="utf-8"))
    frozen["thresholds"] = thresholds
    configurations = {}
    if "configurations" in thresholds:
        for name, spec in thresholds["configurations"].items():
            saved = joblib.load(folder / spec["file"])
            configurations[name] = {"model": saved["model"], "variant": saved["variant"], "family": saved["family"],
                                    "params": saved["params"], "q": spec["q"], "threshold": list(spec["threshold"])}
    else:
        for v in ["C", "B", "A"]:
            saved = joblib.load(folder / f"lof_{v}.joblib")
            configurations[f"{v} / LOF"] = {"model": saved["model"], "variant": v, "family": "LOF", "params": saved["params"],
                                            "q": thresholds["q"], "threshold": [thresholds["thresholds"][f"{v} / LOF"]]}
    frozen["configurations"] = configurations
    frozen["main"] = thresholds["main_configuration"]
    frozen["residuals_training"] = pd.read_parquet(folder / "residuals_training.parquet")
    frozen["validation_scores"] = np.load(folder / "validation_scores.npz")
    return frozen
