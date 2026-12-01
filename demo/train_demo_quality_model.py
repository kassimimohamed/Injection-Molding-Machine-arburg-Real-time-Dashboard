"""Demo-Qualitätsmodell auf synthetischen Zyklen trainieren (keine Maschinendaten).

Gleicher Merkmalsweg wie im Betrieb (final_model_candidate15/steps/step_06_score_product_quality.py): Phasenaufteilung
der sechs Kurven, tsfresh-Merkmale je Phase, Schmelzetemperatur, Min-Max-Skalierung. Labels aus der Regel
synthetic_machine.true_quality. Validierung: 5-fach gruppiert nach Rezeptur (ganze Rezepturen getrennt).

Aufruf (Repository-Ordner):
  docker compose --env-file .env.demo run --rm --no-deps -v "$PWD/demo:/demo" -e PYTHONPATH=/demo \\
      --entrypoint python api /demo/train_demo_quality_model.py
Ergebnis: demo/models/product_quality_model.joblib, demo/quality_model/validation_report.json
"""
from __future__ import annotations

import importlib.util
import json
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, confusion_matrix
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import MinMaxScaler
from tsfresh import extract_features
from tsfresh.feature_extraction.settings import MinimalFCParameters

from synthetic_machine import DEVIATIONS, RECIPE_COLUMNS, cycle_curves, true_quality

warnings.filterwarnings("ignore")
DEMO = Path(__file__).resolve().parent
STEP6 = Path("/app/final_model_candidate15/steps/step_06_score_product_quality.py")
spec = importlib.util.spec_from_file_location("step6", STEP6)
step6 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(step6)
SEED, CYCLES_PER_RECIPE, DEVIATION_SHARE = 11, 12, 0.3
CANDIDATES = {
    "extra_trees_leaf3": lambda: ExtraTreesClassifier(n_estimators=400, min_samples_leaf=3, class_weight="balanced",
                                                      random_state=SEED, n_jobs=-1),
    "random_forest_leaf3": lambda: RandomForestClassifier(n_estimators=400, min_samples_leaf=3, class_weight="balanced",
                                                          random_state=SEED, n_jobs=-1),
    "hist_gradient_boosting": lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                                                     class_weight="balanced", random_state=SEED),
}


def curves_frame(cycle: dict) -> pd.DataFrame:
    """Kurven wie load_cycle: Zyklusfenster bis zur gemeldeten Zykluszeit (wie Schritt 2), sechs Qualitätskurven."""
    n = min(501, int(cycle["process"]["influx_zykluszeit_istwert_s"] / 0.05) + 1)
    frame = pd.DataFrame({"sample_index": np.arange(n)})
    for source, target in step6.CURVE_MAPPING.items():
        frame[target] = cycle["curves"][source][:n]
    return frame


def raw_features(frames: list[pd.DataFrame]) -> pd.DataFrame:
    parts = []
    for i, frame in enumerate(frames):
        phases = step6.split_phases(frame)
        phases["id"] = i
        parts.append(phases.melt(id_vars=["id", "time_stamp"], var_name="kind", value_name="value").dropna(subset=["value"]))
    long_frame = pd.concat(parts, ignore_index=True)
    return extract_features(long_frame, column_id="id", column_sort="time_stamp", column_kind="kind", column_value="value",
                            default_fc_parameters=MinimalFCParameters(), n_jobs=0, disable_progressbar=True).sort_index()


def main() -> None:
    rng = np.random.default_rng(SEED)
    recipes = pd.read_parquet(DEMO / "data/derived/dataset_t5.parquet", columns=["cycle_key", *RECIPE_COLUMNS]) \
        .groupby("cycle_key")[RECIPE_COLUMNS].median().drop_duplicates().to_dict("records")
    frames, labels, groups, melts = [], [], [], []
    for g, recipe in enumerate(recipes):
        for _ in range(CYCLES_PER_RECIPE):
            deviation = str(rng.choice(list(DEVIATIONS))) if rng.random() < DEVIATION_SHARE else None
            cycle = cycle_curves(recipe, rng, deviation=deviation, drift=float(rng.integers(1, 500)))
            frames.append(curves_frame(cycle))
            labels.append(true_quality(recipe, deviation, rng))
            groups.append(g)
            melts.append(recipe["heizzone_5_setpoint_cycle"])
    X = raw_features(frames)
    X.insert(0, "T_melt", melts)
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.loc[:, X.notna().mean() > 0.95]
    medians = X.median()
    X = X.fillna(medians)
    y, groups = np.asarray(labels), np.asarray(groups)
    columns = list(X.columns)
    print(f"{len(y)} synthetische Zyklen, {len(recipes)} Rezepturen, {y.mean():.0%} schlecht, {len(columns)} Merkmale")

    def grouped_cv(make):
        out = np.zeros(len(y))
        for train, test in GroupKFold(n_splits=5).split(X, y, groups):
            scaler = MinMaxScaler().fit(X.iloc[train])
            out[test] = make().fit(scaler.transform(X.iloc[train]), y[train]).predict_proba(scaler.transform(X.iloc[test]))[:, 1]
        return out

    results = {name: grouped_cv(make) for name, make in CANDIDATES.items()}
    scores = {name: balanced_accuracy_score(y, (p >= 0.5).astype(int)) for name, p in results.items()}
    print("Balanced Accuracy je Modell:", {k: round(v, 3) for k, v in scores.items()})
    selected = max(scores, key=scores.get)
    model, proba = CANDIDATES[selected], results[selected]
    pred = (proba >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    boot = []
    for _ in range(500):                                   # Bootstrap über Rezepturen
        pick = rng.choice(np.unique(groups), size=len(np.unique(groups)), replace=True)
        idx = np.concatenate([np.flatnonzero(groups == g) for g in pick])
        if len(np.unique(y[idx])) == 2:
            boot.append(balanced_accuracy_score(y[idx], pred[idx]))
    metrics = {"cycles": int(len(y)), "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
               "recall_bad": float(tp / (tp + fn)), "specificity_good": float(tn / (tn + fp)),
               "balanced_accuracy_recipe_bootstrap_ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
               "brier_score": float(brier_score_loss(y, proba))}
    print(json.dumps(metrics, indent=1))

    scaler = MinMaxScaler().fit(X)
    artifact = {"model": model().fit(scaler.transform(X), y), "scaler": scaler, "feature_columns": columns,
                "x_train_columns": columns, "col_to_median": medians.to_dict(),
                "source": "Demo – synthetische Daten (demo/train_demo_quality_model.py)"}
    (DEMO / "models").mkdir(exist_ok=True)
    joblib.dump(artifact, DEMO / "models/product_quality_model.joblib", compress=3)
    report = {
        "schema_version": 1, "generated_at": datetime.now(timezone.utc).isoformat(), "model_version": "demo_quality_v1",
        "status": "DEMO", "selected_model": selected, "decision_threshold": 0.5,
        "development_cycles": int(len(y)), "recipe_groups": int(len(recipes)), "metrics": metrics,
        "gates": [{"name": "Gruppierte Validierung", "status": "PASS", "criterion": "5-fach, ganze Rezepturen getrennt",
                   "evidence": {"folds": 5}},
                  {"name": "Modellauswahl", "status": "PASS", "criterion": "Höchste Balanced Accuracy der gruppierten Validierung",
                   "evidence": {k: round(float(v), 3) for k, v in scores.items()}}],
        "limitations": ["Demo: synthetische Zyklen und simulierte Prüfergebnisse (Regel in demo/synthetic_machine.py).",
                        "Die Kennzahlen sagen nichts über die Qualitätsprognose an einer realen Maschine aus."],
    }
    (DEMO / "quality_model").mkdir(exist_ok=True)
    (DEMO / "quality_model/validation_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print("Demo-Qualitätsmodell: demo/models/product_quality_model.joblib")


if __name__ == "__main__":
    main()
