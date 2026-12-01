"""Versioned, label-independent curve features shared by training and inference."""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_VERSION = "quality_curve_summary_v1"
CURVES = (
    "einspritzdruck_ist_bar", "schneckenvolumen_ist_cm3",
    "einspritzstrom_ist_cm3_per_s", "werkzeugkraft_ist_kn",
    "druckmesssystem_3_ist_bar", "temperaturmesssystem_5_ist_degc",
)


def curve_features(curves: pd.DataFrame, melt_temperature: float) -> dict[str, float]:
    """No fitted statistics, supervised feature selection, or historical imputation.

    Quarter-cycle summaries preserve coarse shape without fragile phase detection.
    Input rows must be ordered at the acquisition cadence (50 ms).
    """
    if len(curves) < 40 or not np.isfinite(melt_temperature):
        raise ValueError("At least 40 samples and a finite melt temperature are required")
    result = {"T_melt": float(melt_temperature), "sample_count": float(len(curves))}
    for name in CURVES:
        values = pd.to_numeric(curves[name], errors="raise").to_numpy(float)
        if not np.isfinite(values).all():
            raise ValueError(f"Incomplete quality curve: {name}")
        for segment, samples in enumerate([values, *np.array_split(values, 4)]):
            q05, median, q95 = np.quantile(samples, [.05, .5, .95])
            for stat, value in {"median": median, "span": q95 - q05,
                                "mean": samples.mean(), "std": samples.std(),
                                "change": samples[-1] - samples[0]}.items():
                result[f"{name}_{segment}_{stat}"] = float(value)
    return result


def predict_supervision(artifact: dict, curves: pd.DataFrame, melt_temperature: float) -> dict:
    if artifact.get("feature_version") != FEATURE_VERSION:
        raise ValueError("Unsupported quality feature contract")
    features = curve_features(curves, melt_temperature)
    matrix = pd.DataFrame([features], columns=artifact["feature_columns"])
    probability = float(artifact["model"].predict_proba(matrix)[0, list(artifact["model"].classes_).index(1)])
    if not np.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("Invalid quality probability")
    threshold = float(artifact["decision_threshold"])
    lower, upper = artifact["feature_bounds"]
    outside = float(np.mean((matrix.iloc[0].to_numpy() < np.asarray(lower)) |
                            (matrix.iloc[0].to_numpy() > np.asarray(upper))))
    review = abs(probability - threshold) <= .10 or outside > .10
    return {"model_version": artifact["model_version"], "bad_probability": probability,
            "predicted_quality": int(probability >= threshold), "decision_threshold": threshold,
            "review_required": bool(review), "outside_training_range_fraction": outside,
            "status": "REVIEW_REQUIRED" if review else "SHADOW_PREDICTION",
            "deployment_status": artifact["deployment_status"],
            "probability_note": "Model estimate; prospective calibration has not been established."}
