"""Daten laden, Zyklustabelle bilden, Rezepturen nummerieren und Aufzeichnungsqualität prüfen.

Eingang ist die Rohdatentabelle mit einer Zeile je Abtastwert (siehe data/README.md). Ausgeschlossen werden nur
Aufzeichnungen mit objektiven Erfassungsfehlern (fehlendes Signal, doppelte Abtastwerte, nicht endliche Werte,
abgeschnittene Aufzeichnung); die bekannten Anomalien (Düse verstopft) werden markiert, nicht entfernt.
"""
import numpy as np
import pandas as pd

from .config import project_path

# Spaltennamen der Einstellwerte in der Merkmalsberechnung (Heizzone wird beim Laden umbenannt).
SETPOINT_COLUMNS = ["heizzone_5_setpoint_degc", "influx_nachdruckhoehe_1_bar", "influx_nachdruckzeit_s",
                    "influx_restkuehlzeit_s", "influx_einspritzstrom_2_cm3_per_s"]


def load_raw(cfg, cycle_keys=None):
    """Liest die Rohdaten (optional nur ausgewählte Zyklen)."""
    filters = [("cycle_key", "in", list(cycle_keys))] if cycle_keys is not None else None
    return pd.read_parquet(project_path(cfg["paths"]["raw_data"]), filters=filters)


def prepare_samples(raw, cfg):
    """Spaltennamen wie in der Merkmalsberechnung und Schmelzetemperatur auf die gültigen Stufen runden."""
    data = raw.rename(columns={"id": "cycle_id", "heizzone_5_setpoint_cycle": "heizzone_5_setpoint_degc"})
    levels = np.array(cfg["data"]["melt_temperature_levels"])
    values = pd.to_numeric(data["heizzone_5_setpoint_degc"], errors="coerce").to_numpy(dtype=float)
    data["heizzone_5_setpoint_degc"] = levels[np.abs(values[:, None] - levels[None, :]).argmin(axis=1)]
    return data


def cycle_setpoints(samples):
    """Einstellwerte je Zyklus (Median der Abtastwerte; innerhalb eines Zyklus konstant)."""
    return samples.groupby("cycle_key")[SETPOINT_COLUMNS].median()


def recipe_ids(raw, cfg):
    """Rezeptur-ID je Zyklus: sortiert durchnummerierte Tupel der fünf Einstellwert-Mediane (beginnend bei 1)."""
    medians = raw.groupby("cycle_key", sort=False)[cfg["data"]["recipe_setpoints"]].median()
    tuples = pd.MultiIndex.from_frame(medians)
    return pd.Series(pd.factorize(tuples, sort=True)[0] + 1, index=medians.index, name="recipe_id")


def quality_review(raw, cfg):
    """Kennzahlen der Aufzeichnungsqualität je Zyklus und Entscheidung USABLE / EXCLUDE_DATA_QUALITY."""
    signals = cfg["data"]["high_frequency_signals"]
    numeric = signals + cfg["data"]["process_signals"]
    grouped = raw.groupby("cycle_key", sort=False)
    review = pd.DataFrame(index=grouped.size().index)
    review["observed_duration_s"] = grouped["time_s"].agg(lambda v: v.max() - v.min())
    review["duplicate_sample_indices"] = raw.duplicated(["cycle_key", "sample_index"], keep=False).groupby(raw["cycle_key"]).sum()
    review["duplicate_time_s"] = raw.duplicated(["cycle_key", "time_s"], keep=False).groupby(raw["cycle_key"]).sum()
    presence = grouped[signals].agg(lambda v: v.notna().all())
    review["missing_signal_count"] = (~presence).sum(axis=1)
    review["flat_signal_count"] = (presence & (grouped[signals].nunique(dropna=True) <= 1)).sum(axis=1)
    infinite = pd.Series(np.isinf(raw[numeric].to_numpy(dtype=float)).sum(axis=1), index=raw.index)
    missing = raw[numeric].isna().sum(axis=1)
    review["non_finite_value_count"] = infinite.groupby(raw["cycle_key"]).sum() + missing.groupby(raw["cycle_key"]).sum()
    review["reported_cycle_time_s"] = grouped["influx_zykluszeit_istwert_s"].median()
    # Abgeschnitten nur, wenn kürzer als 90 % der kleineren Größe aus Zykluszeit und Paketgrenze (25 s).
    expected = review["reported_cycle_time_s"].clip(upper=cfg["data"]["recording_limit_s"])
    review["truncated_before_reported_cycle_end"] = (
        review["reported_cycle_time_s"].gt(0)
        & review["observed_duration_s"].add(0.10).lt(cfg["data"]["minimum_cycle_coverage_fraction"] * expected))
    critical = (review["missing_signal_count"].gt(0) | review["duplicate_sample_indices"].gt(0)
                | review["duplicate_time_s"].gt(0) | review["non_finite_value_count"].gt(0)
                | review["truncated_before_reported_cycle_end"])
    review["cycle_eligibility"] = critical.map({True: "EXCLUDE_DATA_QUALITY", False: "USABLE"})
    review["eligibility_reason"] = review.apply(_eligibility_reason, axis=1)
    return review


def _eligibility_reason(row):
    """Lesbare Begründung der Qualitätsentscheidung (gleiche Reihenfolge wie im ursprünglichen Notebook)."""
    reasons = []
    if row["missing_signal_count"] > 0:
        reasons.append("required signal missing")
    if row["duplicate_sample_indices"] > 0:
        reasons.append("duplicate sample index")
    if row["duplicate_time_s"] > 0:
        reasons.append("duplicate relative-time value")
    if row["non_finite_value_count"] > 0:
        reasons.append("non-finite process value")
    if row["truncated_before_reported_cycle_end"]:
        reasons.append("recording ends before the machine cycle ends")
    if not reasons and row["flat_signal_count"] > 0:
        reasons.append("usable: flat signal retained as physical behavior")
    return "; ".join(reasons) if reasons else "complete recording"


def cycle_table(raw, cfg):
    """Eine Zeile je Zyklus: Kennung, Zeit, Periode, Rezeptur, Label und Qualitätsentscheidung."""
    grouped = raw.groupby("cycle_key", sort=False)
    table = pd.DataFrame({
        "cycle_id": grouped["id"].first(),
        "cycle_start": grouped["timestamp"].min(),
        "cycle_end": grouped["timestamp"].max(),
        "source_group": grouped["source_group"].first(),
        "known_anomaly": grouped["known_anomaly"].first().astype(bool),
        "actual_quality_label": grouped["actual_quality_label"].first(),
    })
    table["recipe_id"] = recipe_ids(raw, cfg)
    review = quality_review(raw, cfg)
    table = table.join(review[["cycle_eligibility", "eligibility_reason"]])
    table["exclusion_source"] = np.where(table["cycle_eligibility"].eq("EXCLUDE_DATA_QUALITY"), "Regel", "")
    # Dokumentierte T3-Ausschlüsse, die die Regel auf dem heutigen Datenstand nicht mehr erkennt.
    for key, reason in cfg["data"].get("documented_t3_exclusions", {}).items():
        if key in table.index and table.at[key, "cycle_eligibility"] == "USABLE":
            table.loc[key, ["cycle_eligibility", "eligibility_reason", "exclusion_source"]] = [
                "EXCLUDE_DATA_QUALITY", reason, "T3-Liste (config.yaml)"]
    table.index.name = "cycle_key"
    return table.reset_index()
