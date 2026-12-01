"""Transform prospective raw cycles with the frozen Candidate 15 pipeline."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

preprocessing_path = Path(globals().get(
    "CANDIDATE15_PREPROCESSING_PATH",
    output_root / "step_3_cycle_features" / "candidate15_physical_preprocessing.joblib",
))
if not preprocessing_path.exists():
    raise FileNotFoundError(
        "Candidate 15 preprocessing artifact is missing. Rerun Steps 3a and 3b, then 4-5d."
    )
prep = joblib.load(preprocessing_path)
feature_cols = list(prep["feature_columns"])
if feature_cols != frozen_feature_cols:
    raise ValueError("Frozen model and Candidate 15 preprocessing feature schemas differ. Rerun Steps 3b-5d.")
frozen_model_path = Path(globals().get(
    "CANDIDATE15_MODEL_PATH", output_root / "best_anomaly_model.joblib"
))
frozen_package = joblib.load(frozen_model_path)
frozen_center = np.asarray(frozen_package["scaling_center"], dtype=float)
frozen_scale = np.asarray(frozen_package["scaling_scale"], dtype=float)
if not (np.allclose(frozen_center, 0.0) and np.allclose(frozen_scale, 1.0)):
    raise ValueError(
        "Candidate 15 frozen bundle contains stale pre-Candidate-15 scaling. "
        "Rerun Steps 3b, 4, 5, 5b, 5c and 5d once, then rerun Step 5e preparation."
    )

def _numeric_array(group, column):
    values = pd.to_numeric(group[column], errors="coerce")
    return values.interpolate(limit_direction="both").fillna(0).to_numpy(float)

def _active_phase(values, positive=False):
    baseline = float(np.median(values[:max(3, len(values) // 10)]))
    signal = values - baseline if positive else np.abs(values - baseline)
    peak = float(np.nanmax(signal)) if len(signal) else 0.0
    return signal > max(0.1 * peak, 1e-9), baseline

def _physical_features(group):
    seconds = pd.to_numeric(group["time_s"], errors="coerce").to_numpy(float)
    seconds = seconds - np.nanmin(seconds)
    duration = max(float(np.nanmax(seconds)), 1e-6)
    intervals = np.diff(seconds)
    intervals = intervals[np.isfinite(intervals) & (intervals > 0)]
    median_interval = float(np.median(intervals)) if len(intervals) else 0.05
    result = {}

    for column, prefix in [
        ("einspritzdruck_ist_bar", "injection_pressure"),
        ("druckmesssystem_3_ist_bar", "cavity_pressure"),
    ]:
        values = _numeric_array(group, column)
        mask, _ = _active_phase(values, positive=True)
        indices = np.flatnonzero(mask)
        if len(indices):
            peak_index = indices[np.argmax(values[indices])]
            start = indices[0]
            elapsed = max(seconds[peak_index] - seconds[start], median_interval)
            result[prefix + "_active_peak"] = float(values[peak_index])
            result[prefix + "_time_to_peak_ratio"] = float((seconds[peak_index] - seconds[start]) / duration)
            result[prefix + "_rise_slope_true_time"] = float((values[peak_index] - values[start]) / elapsed)
            active_duration = max(seconds[indices[-1]] - seconds[indices[0]], median_interval)
            result[prefix + "_active_area_per_second"] = float(
                np.trapz(np.maximum(values[indices], 0), seconds[indices]) / active_duration
            )
        else:
            result.update({prefix + "_active_peak": 0.0, prefix + "_time_to_peak_ratio": 0.0,
                           prefix + "_rise_slope_true_time": 0.0,
                           prefix + "_active_area_per_second": 0.0})

    force = _numeric_array(group, "werkzeugkraft_ist_kn")
    force_mask, _ = _active_phase(force)
    force_indices = np.flatnonzero(force_mask)
    if len(force_indices):
        peak_index = force_indices[np.argmax(np.abs(force[force_indices]))]
        elapsed = max(seconds[peak_index] - seconds[force_indices[0]], median_interval)
        result["clamp_force_active_peak"] = float(np.max(np.abs(force[force_indices])))
        result["clamp_force_rise_slope_true_time"] = float(
            (abs(force[peak_index]) - abs(force[force_indices[0]])) / elapsed
        )
        result["clamp_force_active_cv"] = float(
            np.std(force[force_indices]) / max(abs(np.mean(force[force_indices])), 1e-6)
        )
    else:
        result.update({"clamp_force_active_peak": 0.0, "clamp_force_rise_slope_true_time": 0.0,
                       "clamp_force_active_cv": 0.0})

    ejector = _numeric_array(group, "auswerferweg_ist_mm")
    ejector_mask, ejector_baseline = _active_phase(ejector)
    ejector_indices = np.flatnonzero(ejector_mask)
    if len(ejector_indices):
        stroke = ejector[ejector_indices] - ejector_baseline
        result["ejector_stroke_peak"] = float(np.max(np.abs(stroke)))
        result["ejector_onset_ratio"] = float(seconds[ejector_indices[0]] / duration)
        result["ejector_rise_slope_true_time"] = (
            float(np.max(np.abs(np.diff(stroke) / np.maximum(np.diff(seconds[ejector_indices]), 1e-6))))
            if len(ejector_indices) > 1 else 0.0
        )
        result["ejector_plateau_cv"] = float(np.std(stroke) / max(abs(np.mean(stroke)), 1e-6))
    else:
        result.update({"ejector_stroke_peak": 0.0, "ejector_onset_ratio": 0.0,
                       "ejector_rise_slope_true_time": 0.0,
                       "ejector_plateau_cv": 0.0})

    for column, prefix in [
        ("werkzeugweg_ist_mm", "mold_position"),
        ("schneckenvolumen_ist_cm3", "screw_position"),
    ]:
        values = _numeric_array(group, column)
        result[prefix + "_end_position"] = float(np.median(values[-max(3, len(values) // 20):]))
        result[prefix + "_stroke_range"] = float(np.ptp(values))

    for column, prefix in [
        ("werkzeuggeschwindigkeit_ist_mm_per_s", "mold_speed"),
        ("einspritzstrom_ist_cm3_per_s", "injection_flow"),
    ]:
        values = _numeric_array(group, column)
        mask, _ = _active_phase(values)
        result[prefix + "_active_abs_peak"] = float(np.max(np.abs(values[mask]))) if mask.any() else 0.0
        result[prefix + "_active_rms"] = float(np.sqrt(np.mean(values[mask] ** 2))) if mask.any() else 0.0

    for column, prefix in [
        ("influx_zykluszeit_istwert_s", "cycle_time"),
        ("influx_dosierzeit_s", "dosing_time"),
        ("influx_werkzeugsicherungszeit_s", "mold_safety_time"),
    ]:
        result[prefix + "_cycle_median"] = float(np.median(_numeric_array(group, column)))

    cycle_time = max(result["cycle_time_cycle_median"], 1e-6)
    result["mold_safety_time_ratio"] = float(result["mold_safety_time_cycle_median"] / cycle_time)
    for column, prefix in [
        ("influx_oeltemperatur_degc", "oil_temperature"),
    ]:
        values = _numeric_array(group, column)
        result[prefix + "_cycle_median"] = float(np.median(values))
        result[prefix + "_cycle_iqr"] = float(np.percentile(values, 75) - np.percentile(values, 25))
        result[prefix + "_cycle_range"] = float(np.ptp(values))

    pressure = _numeric_array(group, "einspritzdruck_ist_bar")
    flow = np.maximum(_numeric_array(group, "einspritzstrom_ist_cm3_per_s"), 0)
    result["injection_pressure_flow_work_proxy"] = float(
        np.trapz(np.maximum(pressure, 0) * flow, seconds) / cycle_time
    )
    return pd.Series(result)

required_raw = [
    "einspritzdruck_ist_bar", "druckmesssystem_3_ist_bar", "werkzeugkraft_ist_kn",
    "auswerferweg_ist_mm", "werkzeugweg_ist_mm", "schneckenvolumen_ist_cm3",
    "werkzeuggeschwindigkeit_ist_mm_per_s", "einspritzstrom_ist_cm3_per_s", "time_s",
    "influx_zykluszeit_istwert_s", "influx_dosierzeit_s",
    "influx_werkzeugsicherungszeit_s", "influx_oeltemperatur_degc",
]
missing_raw = [column for column in required_raw if column not in increment.columns]
if missing_raw:
    raise ValueError("Prospective raw data misses Candidate 15 signals: " + ", ".join(missing_raw))

prospective = (
    increment[["id"] + required_raw]
    .sort_values(["id", "time_s"])
    .groupby("id", sort=True)
    .apply(_physical_features)
    .reset_index()
)
context_cols = list(prep["context_predictor_cols"])
context = increment[["id"] + context_cols].groupby("id", as_index=False).first()
prospective = prospective.merge(context, on="id", how="left", validate="one_to_one")

context_values = prospective[context_cols].apply(pd.to_numeric, errors="coerce").fillna(prep["context_medians"])
context_scaled = prep["context_scaler"].transform(context_values)
raw_features = prospective[feature_cols].apply(pd.to_numeric, errors="coerce").fillna(prep["feature_medians"]).to_numpy(float)
residuals = np.column_stack([
    raw_features[:, index] - (model.predict(context_scaled) if model is not None else median)
    for index, (model, median) in enumerate(prep["feature_models"])
])
normalized = np.clip(prep["residual_scaler"].transform(residuals), -prep["clip_limit"], prep["clip_limit"])

metadata = increment.groupby("id", as_index=False).agg(
    Time=("time", "min"), Timestamp=("timestamp", "first")
)
prospective_cycle_features_model_input = metadata.merge(
    pd.DataFrame(normalized, columns=feature_cols).assign(id=prospective["id"].to_numpy()),
    on="id", how="inner", validate="one_to_one",
)
for column in context_cols:
    prospective_cycle_features_model_input[column] = prospective[column].to_numpy()

# Support is defined by the complete train-time recipe vector, not by a single
# temperature value. Scores remain available for unsupported recipes, but they
# are explicitly routed to review rather than silently declared normal.
support_table = prep.get("training_context_support")
rounded_context = prospective_cycle_features_model_input[context_cols].round(3)
if support_table is not None:
    support_table = support_table.copy()
    support_table[context_cols] = support_table[context_cols].round(3)
    prospective_cycle_features_model_input = prospective_cycle_features_model_input.merge(
        support_table, on=context_cols, how="left", validate="many_to_one"
    )
    prospective_cycle_features_model_input["regime_support_count"] = (
        prospective_cycle_features_model_input["support_count"].fillna(0).astype(int)
    )
    prospective_cycle_features_model_input.drop(columns="support_count", inplace=True)
    train_min = pd.Series(prep["training_context_min"], index=context_cols, dtype=float)
    train_max = pd.Series(prep["training_context_max"], index=context_cols, dtype=float)
    outside_range = rounded_context.lt(train_min, axis=1) | rounded_context.gt(train_max, axis=1)
    exact_support = prospective_cycle_features_model_input["regime_support_count"].gt(0)
    prospective_cycle_features_model_input["regime_status"] = np.select(
        [exact_support, outside_range.any(axis=1)],
        ["exact_training_recipe", "outside_training_range"],
        default="unseen_recipe_combination",
    )
    prospective_cycle_features_model_input["regime_novelty_high"] = ~exact_support
    prospective_cycle_features_model_input["regime_health_evaluable"] = exact_support
    prospective_cycle_features_model_input["health_score_confidence"] = np.where(
        exact_support, "standard", "unsupported_recipe_review"
    )
else:
    # Older preserved Candidate 15 snapshots predate support metadata. This
    # affects only the confidence label, never the frozen transform or score.
    prospective_cycle_features_model_input["regime_support_count"] = pd.NA
    prospective_cycle_features_model_input["regime_status"] = "support_metadata_unavailable"
    prospective_cycle_features_model_input["regime_novelty_high"] = pd.NA
    prospective_cycle_features_model_input["regime_health_evaluable"] = True
    prospective_cycle_features_model_input["health_score_confidence"] = "score_only"

prospective_dir = output_root / "prospective_input"
prospective_dir.mkdir(parents=True, exist_ok=True)
prospective_path = prospective_dir / "prospective_cycle_features_model_input.csv"
prospective_cycle_features_model_input.to_csv(prospective_path, index=False, encoding="utf-8-sig")
print(f"Candidate 15 prospective transform: {len(prospective_cycle_features_model_input)} cycle(s), {len(feature_cols)} frozen features.")
print("No prospective fitting or calibration was performed.")
