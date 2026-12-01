"""Score completed cycles with every validation-approved frozen model."""
from __future__ import annotations

from pathlib import Path
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FINAL_ROOT = ROOT / "final_model_candidate15"
STEP3 = FINAL_ROOT / "artifacts" / "step_03_features"
MODEL_INPUT_PATH = STEP3 / "candidate15_model_input.parquet"
RAW_FEATURE_PATH = STEP3 / "candidate15_raw_cycle_features.parquet"
MODEL_PATH = FINAL_ROOT / "frozen_artifacts" / "best_anomaly_model.joblib"
OUT = FINAL_ROOT / "artifacts" / "step_04_scoring"
OUT.mkdir(parents=True, exist_ok=True)
RESULT_PATH = OUT / "candidate15_cycle_scores.parquet"


def score_model(name, model, values):
    if name == "Ensemble":
        component_scores = []
        for component_name, component_model in model["components"].items():
            raw = score_model(component_name, component_model, values)
            center, scale = model["normalization"][component_name]
            component_scores.append((raw - center) / scale)
        return np.mean(np.column_stack(component_scores), axis=1)
    if name == "AE":
        prediction = model.predict(values)
        return np.mean((values - prediction) ** 2, axis=1)
    return -model.decision_function(values)


def main() -> None:
    required_model_files = [MODEL_PATH]
    missing_model_files = [
        str(path) for path in required_model_files
        if not path.is_file()
    ]

    if missing_model_files:
        raise FileNotFoundError(
        "Step 4 required model input missing: "
        + ", ".join(missing_model_files)
        )

    if not MODEL_INPUT_PATH.is_file() or not RAW_FEATURE_PATH.is_file():
        stale_outputs = [
            RESULT_PATH,
            OUT / "candidate15_cycle_scores.csv",
        ]

        for path in stale_outputs:
            if path.is_file():
                path.unlink()

        print(
            "No READY cycle from Step 3. "
            "Skipping Candidate 15 scoring. "
            "Old Step-4 batch artifacts were removed."
        )   
        return

    package = joblib.load(MODEL_PATH)
    feature_cols = list(package["feature_columns"])
    model_input = pd.read_parquet(MODEL_INPUT_PATH)
    raw_features = pd.read_parquet(RAW_FEATURE_PATH)
    if not model_input["id"].is_unique or not raw_features["id"].is_unique:
        raise ValueError("Step 4 requires one feature row per cycle.")
    if set(model_input["id"]) != set(raw_features["id"]):
        raise ValueError("Normalized and raw feature cycle IDs differ.")
    raw_features = model_input[["id"]].merge(raw_features, on="id", how="left", validate="one_to_one")
    values = model_input[feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    if not np.isfinite(values).all():
        raise ValueError("Step 3 model input contains NaN or infinite values.")

    fixed = {}
    for name in package["model_names"]:
        artifact = package["models"][name]
        scores = np.asarray(score_model(name, artifact["model"], values), float)
        threshold = float(artifact["threshold_q95"])
        reference = np.asarray(artifact["reference_train_scores"], float)
        reference_iqr = max(float(np.percentile(reference, 75) - np.percentile(reference, 25)), 1e-12)
        fixed[name] = {
            "score": scores,
            "threshold": threshold,
            "margin_iqr": (scores - threshold) / reference_iqr,
            "flag": scores >= threshold,
        }

    bundle = package.get("bootstrap_uncertainty", {})
    replicates = bundle.get("replicates", [])
    if not replicates:
        raise ValueError("Frozen bundle has no bootstrap uncertainty. Rerun model-development Step 5.")
    context_cols = [
        "heizzone_5_setpoint_cycle", "t_cooling_setpoint_degc",
        "influx_einspritzstrom_2_cm3_per_s", "influx_nachdruckhoehe_1_bar",
        "influx_nachdruckhoehe_2_bar", "influx_nachdruckzeit_s",
        "influx_restkuehlzeit_s",
    ]
    uncertainty_rows = []
    for replicate_id, replicate in enumerate(replicates):
        prep = replicate["preprocessing"]
        context = prep["context_scaler"].transform(
            raw_features[context_cols].fillna(prep["context_medians"])
        )
        raw = raw_features[feature_cols].fillna(prep["feature_medians"]).to_numpy(float)
        residual = np.empty_like(raw)
        for index, (regression, center) in enumerate(prep["feature_models"]):
            expected = regression.predict(context) if regression is not None else center
            residual[:, index] = raw[:, index] - expected
        transformed = np.clip(prep["residual_scaler"].transform(residual), -8, 8)
        for name in package["model_names"]:
            if name == "Ensemble":
                component_names = package["models"][name]["model"]["components"].keys()
                replicate_model = {
                    "components": {
                        component: replicate["models"][component]
                        for component in component_names
                    },
                    "normalization": {
                        component: replicate["normalizations"][component]
                        for component in component_names
                    },
                }
            else:
                replicate_model = replicate["models"][name]
            scores = np.asarray(score_model(name, replicate_model, transformed), float)
            threshold = float(replicate["thresholds"][name])
            scale = max(float(replicate["reference_iqrs"][name]), 1e-12)
            uncertainty_rows.extend({
                "id": cycle_id, "model": name, "replicate": replicate_id,
                "margin_iqr": float((score - threshold) / scale),
                "flag": bool(score >= threshold),
            } for cycle_id, score in zip(model_input["id"], scores))

    uncertainty = (pd.DataFrame(uncertainty_rows).groupby(["id", "model"], as_index=False)
        .agg(margin_q025=("margin_iqr", lambda series: series.quantile(.025)),
             margin_median=("margin_iqr", "median"),
             margin_q975=("margin_iqr", lambda series: series.quantile(.975)),
             anomaly_probability=("flag", "mean")))
    uncertainty["confidence_class"] = np.select(
        [uncertainty.margin_q025.gt(0) & uncertainty.anomaly_probability.ge(.95),
         uncertainty.margin_q975.lt(0) & uncertainty.anomaly_probability.le(.05)],
        ["reliable_anomaly", "reliable_normal"], default="uncertain"
    )

    result = model_input[[column for column in ["id", "Time", "Timestamp", "regime_status",
                         "health_score_confidence"] if column in model_input]].copy()
    for name in package["model_names"]:
        prefix = "lof" if name == "LOF" else name.lower().replace("-", "_")
        result[prefix + "_score"] = fixed[name]["score"]
        result[prefix + "_threshold"] = fixed[name]["threshold"]
        result[prefix + "_margin_iqr"] = fixed[name]["margin_iqr"]
        result[prefix + "_flag"] = fixed[name]["flag"]
        view = uncertainty.loc[uncertainty.model.eq(name)].drop(columns="model")
        view = view.rename(columns={column: prefix + "_" + column for column in view if column != "id"})
        result = result.merge(view, on="id", how="left", validate="one_to_one")
    result["operational_model"] = "LOF"
    result["operational_status"] = np.where(result["lof_flag"], "ANOMALY", "NORMAL")
    result["requires_review"] = result["lof_flag"] | result["lof_confidence_class"].eq("uncertain")
    result["scored_at_utc"] = pd.Timestamp.now(tz="UTC")

    # This artifact represents the current extraction batch only. PostgreSQL
    # owns persistent history; carrying old files forward contaminates batches.
    result = result.sort_values("id", kind="stable")
    result.to_parquet(RESULT_PATH, index=False)
    result.to_csv(OUT / "candidate15_cycle_scores.csv", index=False, encoding="utf-8-sig")
    current = result.loc[result.id.isin(model_input.id)]

    print("STEP 4 - FROZEN MODEL SCORING")
    print(f"Cycles scored             : {len(current)}")
    print(f"LOF anomalies             : {int(current.lof_flag.sum())}")
    print(f"LOF uncertain decisions   : {int(current.lof_confidence_class.eq('uncertain').sum())}")
    if "ensemble_flag" in current:
        print(f"Ensemble shadow anomalies : {int(current.ensemble_flag.sum())}")
    print(f"Bootstrap refits applied  : {len(replicates)}")
    print("Fitting/calibration       : none")
    print(f"Output                    : {RESULT_PATH}")


if __name__ == "__main__":
    main()
