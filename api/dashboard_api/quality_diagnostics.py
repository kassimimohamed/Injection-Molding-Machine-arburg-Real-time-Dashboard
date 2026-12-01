"""Evidence-based comparison of a bad cycle with good cycles of the same recipe."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
HISTORICAL_ROWS = ROOT / "product_quality_model" / "artifacts" / "step_00_data" / "historical_quality_model_rows.parquet"
QUALITY_LINKS = ROOT / "product_quality_model" / "artifacts" / "step_02_training" / "cycle_quality_recipe_links.parquet"
QUALITY_LABELS = ROOT / "product_quality_model" / "data" / "quality_labels_cycle_level.tsv"

CURVES = {
    "einspritzdruck_ist_bar": ("Einspritzdruck", "bar"),
    "schneckenvolumen_ist_cm3": ("Schneckenvolumen", "cm³"),
    "einspritzstrom_ist_cm3_per_s": ("Einspritzstrom", "cm³/s"),
    "werkzeugkraft_ist_kn": ("Werkzeugkraft", "kN"),
    "druckmesssystem_3_ist_bar": ("Werkzeuginnendruck", "bar"),
    "temperaturmesssystem_5_ist_degc": ("Temperaturmesssystem 5", "°C"),
}


def recipe_key(values) -> tuple[float, ...] | None:
    try:
        converted = tuple(round(float(value), 3) for value in values)
    except (TypeError, ValueError):
        return None
    return converted if all(np.isfinite(converted)) else None


@lru_cache(maxsize=1)
def historical_reference_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = pd.read_parquet(HISTORICAL_ROWS)
    links = pd.read_parquet(QUALITY_LINKS)
    labels = pd.read_csv(QUALITY_LABELS, sep="\t", decimal=",")
    labels = labels.rename(columns={
        "id": "quality_label_source_id",
        "t_holdingpressure": "holding_time",
        "Reskühlzeit_t_cooling": "cooling_time",
        "p_holdingpressure": "holding_pressure",
        "V_injection": "injection_flow",
        "T_cooling": "cooling_temperature",
    })
    recipes = links.merge(labels, on="quality_label_source_id", how="left", suffixes=("", "_source"))
    recipes["recipe_key"] = recipes.apply(lambda row: recipe_key((
        row.get("T_melt"), row.get("holding_time"), row.get("cooling_time"),
        row.get("holding_pressure"), row.get("injection_flow"), row.get("cooling_temperature"),
    )), axis=1)
    return rows, recipes


def historical_cycle(machine_cycle: int) -> tuple[pd.DataFrame | None, tuple[float, ...] | None]:
    rows, recipes = historical_reference_data()
    match = recipes.loc[recipes["machine_cycle"] == machine_cycle]
    curves = rows.loc[rows["id"] == machine_cycle, ["time_s", *CURVES]].copy()
    return (curves if not curves.empty else None, match.iloc[0]["recipe_key"] if not match.empty else None)


def good_reference_curves(
    key: tuple[float, ...], scope: str = "exact_recipe"
) -> tuple[pd.DataFrame, int]:
    rows, recipes = historical_reference_data()
    good = recipes["quality_label"] == 0
    if scope == "exact_recipe":
        selected = recipes["recipe_key"] == key
    elif scope == "same_melt_temperature":
        selected = recipes["recipe_key"].map(
            lambda candidate: candidate is not None and candidate[0] == key[0]
        )
    elif scope == "all_good_cycles":
        selected = pd.Series(True, index=recipes.index)
    else:
        raise ValueError(f"Unsupported reference scope: {scope}")
    ids = recipes.loc[good & selected, "machine_cycle"].unique()
    return rows.loc[rows["id"].isin(ids), ["id", "time_s", *CURVES]].copy(), len(ids)


def compare_curves(target: pd.DataFrame, references: pd.DataFrame) -> list[dict]:
    comparisons: list[dict] = []
    metrics = {
        "Spitzenwert": lambda values: float(np.nanmax(values)),
        "Median": lambda values: float(np.nanmedian(values)),
        "Signalspanne (Q95–Q05)": lambda values: float(np.nanpercentile(values, 95) - np.nanpercentile(values, 5)),
    }
    for field, (label, unit) in CURVES.items():
        target_values = pd.to_numeric(target[field], errors="coerce").dropna().to_numpy()
        if not len(target_values):
            continue
        grouped = references.groupby("id")[field]
        for metric_name, function in metrics.items():
            actual = function(target_values)
            reference_values = grouped.apply(lambda series: function(pd.to_numeric(series, errors="coerce").dropna().to_numpy())).to_numpy()
            reference_values = reference_values[np.isfinite(reference_values)]
            if not len(reference_values):
                continue
            median = float(np.median(reference_values))
            low, high = (float(value) for value in np.percentile(reference_values, [10, 90]))
            scale = float(np.percentile(reference_values, 75) - np.percentile(reference_values, 25))
            if scale <= 1e-9:
                scale = max(abs(median) * 0.05, abs(actual) * 0.05, 1e-3)
            standardized = (actual - median) / scale
            comparisons.append({
                "parameter": label,
                "behavior": metric_name,
                "unit": unit,
                "actual_value": actual,
                "reference_median": median,
                "reference_low": low,
                "reference_high": high,
                "deviation_direction": "höher" if standardized > 0 else "niedriger",
                "standardized_deviation": abs(float(standardized)),
                "recommended_adjustment": (
                    f"{label} prüfen und den Prozessverlauf vorsichtig in Richtung des Medians "
                    "der guten Vergleichszyklen untersuchen."
                ),
            })
    return sorted(comparisons, key=lambda item: item["standardized_deviation"], reverse=True)[:5]


def curve_profiles(target: pd.DataFrame, references: pd.DataFrame, points: int = 120) -> list[dict]:
    """Verlauf des Zyklus gegen Median und 10-90-%-Band der guten Referenzen, je Signal auf gemeinsamem Zeitraster."""
    target_time = pd.to_numeric(target["time_s"], errors="coerce")
    end = float(np.nanmax(target_time)) if target_time.notna().any() else 0.0
    if end <= 0:
        return []
    grid = np.linspace(0.0, end, points)
    profiles = []
    for field, (label, unit) in CURVES.items():
        if field not in target or field not in references:
            continue
        actual = np.interp(grid, target_time, pd.to_numeric(target[field], errors="coerce").ffill().fillna(0).to_numpy())
        stacked = []
        for _, group in references.groupby("id"):
            time = pd.to_numeric(group["time_s"], errors="coerce").to_numpy()
            values = pd.to_numeric(group[field], errors="coerce").ffill().fillna(0).to_numpy()
            if len(time) > 1:
                stacked.append(np.interp(grid, time, values, right=np.nan))
        if not stacked:
            continue
        stacked = np.vstack(stacked)
        low, median, high = np.nanpercentile(stacked, [10, 50, 90], axis=0)
        profiles.append({"field": field, "label": label, "unit": unit, "points": [
            {"t": round(float(t), 2), "cycle": round(float(a), 3), "median": round(float(m), 3),
             "band": [round(float(l), 3), round(float(h), 3)]}
            for t, a, m, l, h in zip(grid, actual, median, low, high) if np.isfinite(m)]})
    return profiles
