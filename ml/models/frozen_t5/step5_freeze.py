"""T5, Schritt 5: Einfrieren vor jeder Testauswertung (Verfahren wie freeze_lof.py der T3, verallgemeinert).

- Vorverarbeitung aus Schritt 3 (Skalierung, Kappung, Regressor, Residuen, PCA, log-T²/SPE-Statistik) unverändert kopiert
- Modelle der Ränge 1–3 aus Schritt 4 einmal auf den Trainingszyklen angepasst (gleiche Klassen und Einstellungen wie
  pdm.models.fit_score) und gespeichert; Grenzwerte = Quantil q der normalen Validierungsscores
- Prüfung: neu geladene Objekte reproduzieren die Validierungsscores aus Schritt 4 (max. |Δ| < 1e-9)
- frozen_objects.csv mit SHA-256 aller Dateien
Keine Testdaten.

Aufruf (Container, aus /project): python scripts/t5/step5_freeze.py
"""
import hashlib
import json
import shutil
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.neural_network import MLPRegressor
from sklearn.svm import OneClassSVM

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")
from pdm import models, residualize  # noqa: E402
from pdm.config import load_config  # noqa: E402
from pdm.pca import model_inputs, t2_spe  # noqa: E402

WORK = ROOT / "results/t5/work"
STEP4 = ROOT / "results/t5/step4"
OUT = ROOT / "models/frozen_t5"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "scripts/t5"))
from t5_config import t5_config  # noqa: E402
cfg = t5_config()  # config.yaml + T5-Datensatz + Ausschluss kurzer Originalaufzeichnungen
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()

# ---------- Vorverarbeitung
for name in ["scaler.joblib", "compressors.joblib", "recipe_regressor.joblib", "pca.joblib", "c_variant_log_t2_spe_stats.joblib",
             "residuals_training.parquet", "validation_scores.npz"]:
    shutil.copy2(WORK / name, OUT / name)
for name in ["search_configurations.csv", "validation_core_criteria.csv", "search_grid_results.csv", "selected.json", "validation_rows.csv"]:
    shutil.copy2(STEP4 / name, OUT / name)
shutil.copy2(Path(__file__), OUT / "step5_freeze.py")

scaler, compressors = joblib.load(OUT / "scaler.joblib"), joblib.load(OUT / "compressors.joblib")
regressor, pca = joblib.load(OUT / "recipe_regressor.joblib"), joblib.load(OUT / "pca.joblib")["pca"]
c_stats = joblib.load(OUT / "c_variant_log_t2_spe_stats.joblib")
train = pd.read_parquet(OUT / "residuals_training.parquet")
Z_train = residualize.standardized(train[[f"residual__{f}" for f in compressors["residual_features"]]], compressors)
train_in = model_inputs(pca, Z_train, c_stats)


def fit(family, params, X):
    """Gleiche Modelle wie pdm.models.fit_score, aber das angepasste Objekt wird zurückgegeben."""
    if family == "LOF":
        return LocalOutlierFactor(novelty=True, contamination="auto", **params).fit(X)
    if family == "Isolation Forest":
        return IsolationForest(random_state=cfg["seed"], n_jobs=-1, **params).fit(X)
    if family == "OCSVM":
        return OneClassSVM(kernel="rbf", **params).fit(X)
    if family == "Autoencoder":
        return [MLPRegressor(hidden_layer_sizes=tuple(params["hidden_layer_sizes"]), alpha=params["alpha"], activation="relu",
                             solver="adam", early_stopping=True, validation_fraction=0.15, n_iter_no_change=10,
                             max_iter=cfg["models"]["autoencoder_max_iter"], random_state=seed).fit(X, X)
                for seed in cfg["models"]["autoencoder_seeds"]]
    return None                                                          # T² + SPE: nur PCA


def score(family, model, inputs, Z):
    if family in ("LOF", "Isolation Forest"):
        return -model.score_samples(inputs)
    if family == "OCSVM":
        return -model.decision_function(inputs)
    if family == "Autoencoder":
        return np.mean([np.mean(np.square(inputs - m.predict(inputs)), axis=1) for m in model], axis=0)
    return np.column_stack(t2_spe(pca, Z))


table = pd.read_csv(OUT / "validation_core_criteria.csv")
frozen_configs = table.head(3)
val_features = pd.read_parquet(WORK / "validation_features.parquet")
val_setpoints = pd.read_parquet(WORK / "validation_setpoints.parquet")
Z_val = residualize.standardized(residualize.normalized_residuals(val_features, val_setpoints, scaler, compressors, regressor), compressors)
val_in = model_inputs(pca, Z_val, c_stats)
stored = np.load(OUT / "validation_scores.npz")
is_clean = pd.read_csv(OUT / "validation_rows.csv").deviation.eq("keine").to_numpy()
thresholds, checks = {}, {}
for _, c in frozen_configs.iterrows():
    params = json.loads(c.params)
    name = f"{c.variant} / {c.family}"
    file = OUT / f"model_{c.variant}_{c.family.replace(' ', '_').replace('²', '2').replace('+', 'plus')}.joblib"
    joblib.dump({"model": fit(c.family, params, train_in[c.variant]), "variant": c.variant, "family": c.family, "params": params,
                 "n_train": len(train)}, file)
    reloaded = joblib.load(file)["model"]
    s = score(c.family, reloaded, val_in[c.variant], Z_val)
    reference = stored[models.score_key(c.variant, c.family, c.params)]
    checks[name] = float(np.max(np.abs(s - reference)))
    tau = np.atleast_1d(np.quantile(s[is_clean], c.q, axis=0))
    thresholds[name] = {"file": file.name, "q": float(c.q), "threshold": tau.tolist(), "rank": int(c["rank"])}
    print(f"{name}: max |Δ| Validierungsscores {checks[name]:.2e}, τ {tau}")

selected = json.loads((OUT / "selected.json").read_text(encoding="utf-8"))
(OUT / "thresholds.json").write_text(json.dumps({
    "rule": "Score > τ (T² + SPE: eine der beiden Kennzahlen über ihrem Grenzwert); τ = Quantil q der normalen Validierungsscores",
    "main_configuration": f"{selected['variant']} / {selected['family']}", "configurations": thresholds,
    "validation_reproduction_max_abs_diff": checks}, indent=1, ensure_ascii=False), encoding="utf-8")

inventory = [{"file": p.name, "bytes": p.stat().st_size, "sha256": sha(p)} for p in sorted(OUT.iterdir())
             if p.is_file() and p.name != "frozen_objects.csv"]
pd.DataFrame(inventory).to_csv(OUT / "frozen_objects.csv", index=False, encoding="utf-8-sig")
print(pd.DataFrame(inventory).to_string())
ok = all(v < 1e-9 for v in checks.values())
print("CHECK", "OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
