from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
STEP_01_DIR = ROOT / "final_model_candidate15" / "artifacts" / "step_01_extraction"
INPUT_PATH = STEP_01_DIR / "completed_cycles_raw.parquet"
OUTPUT_DIR = ROOT / "final_model_candidate15" / "artifacts" / "step_02_preparation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CYCLE_FIELD = "Zyklenzaehler_Maschine"
TEMPERATURE_FIELD = "temperaturmesssystem_5_ist_degc"
HEATER_ACTUAL_FIELD = "influx_temperaturen_heizzone_5_degc"

PHYSICAL_INPUTS = [
    "einspritzdruck_ist_bar",
    "schneckenvolumen_ist_cm3",
    "auswerferweg_ist_mm",
    "einspritzstrom_ist_cm3_per_s",
    "werkzeuggeschwindigkeit_ist_mm_per_s",
    "werkzeugkraft_ist_kn",
    "werkzeugweg_ist_mm",
    "druckmesssystem_3_ist_bar",
    "influx_zykluszeit_istwert_s",
    "influx_dosierzeit_s",
    "influx_werkzeugsicherungszeit_s",
    "influx_oeltemperatur_degc",
]
CONTEXT_INPUTS = [
    "influx_einspritzstrom_2_cm3_per_s",
    "influx_nachdruckhoehe_1_bar",
    "influx_nachdruckhoehe_2_bar",
    "influx_nachdruckzeit_s",
    "influx_restkuehlzeit_s",
]
REQUIRED_RAW_FIELDS = PHYSICAL_INPUTS + CONTEXT_INPUTS + [HEATER_ACTUAL_FIELD, CYCLE_FIELD]

TEMPERATURE_MIN_DEGC = 0.0
TEMPERATURE_MAX_DEGC = 100.0
MIN_FIELD_COVERAGE_PERCENT = 90.0
MIN_SAMPLES = 50
MIN_DURATION_S = 5.0
MAX_DURATION_S = 300.0
MAX_MEDIAN_INTERVAL_S = 0.25   # was 0.15 - real data medians ~0.17s, gave headroom
MAX_P95_INTERVAL_S = 0.75      # was 0.25 - real data p95 ~0.5s, gave headroom for occasional gaps
ALLOWED_HEATER_SETPOINTS = np.asarray([210.0, 230.0, 260.0])
MAX_HEATER_DISTANCE_DEGC = 15.0
MODEL_SAMPLE_INTERVAL = "50ms"
# Allow one additional 50 ms sample for independent machine-cycle and
# Messgrafik timestamp rounding at the recording boundary.
CYCLE_COVERAGE_TOLERANCE_S = 0.30
MESSGRAFIK_INPUTS = [
    "einspritzdruck_ist_bar",
    "schneckenvolumen_ist_cm3",
    "auswerferweg_ist_mm",
    "einspritzstrom_ist_cm3_per_s",
    "werkzeuggeschwindigkeit_ist_mm_per_s",
    "werkzeugkraft_ist_kn",
    "werkzeugweg_ist_mm",
    "druckmesssystem_3_ist_bar",
    "auswerfergeschwindigkeit_ist_mm_per_s",
    TEMPERATURE_FIELD,
]
CHART_OPTIONAL_FIELDS = [
    "auswerfergeschwindigkeit_ist_mm_per_s",
    "influx_betriebsart_maschine",
]


def optional_float(name: str) -> float:
    value = os.getenv(name)
    return float(value) if value not in (None, "") else np.nan


def normalize_cycle_window(cycle: pd.DataFrame) -> pd.DataFrame:
    """Align one cycle to its machine-timestamped Messgrafik interval."""

    cycle = cycle.copy()

    cycle["time"] = (
        pd.to_datetime(
            cycle["_time"],
            utc=True,
        )
        .dt.tz_convert("Europe/Berlin")
        .dt.tz_localize(None)
    )

    cycle = cycle.sort_values(
        "time",
        kind="stable",
    )

    if "cycle_start_timestamp" not in cycle.columns:
        raise ValueError(
            "Step 2 requires cycle_start_timestamp from Step 1."
        )

    start = pd.to_datetime(
        cycle["cycle_start_timestamp"].iloc[0],
        utc=True,
    )

    start = (
        start
        .tz_convert("Europe/Berlin")
        .tz_localize(None)
    )

    stop = pd.to_datetime(
        cycle["cycle_end_timestamp"].iloc[0],
        utc=True,
    )
    stop = stop.tz_convert("Europe/Berlin").tz_localize(None)

    target_time = pd.date_range(
        start=start,
        end=stop,
        freq=MODEL_SAMPLE_INTERVAL,
    )

    normalized = pd.DataFrame(
        {
            "time": target_time,
        }
    )

    fields = list(
        dict.fromkeys(
            REQUIRED_RAW_FIELDS
            + [TEMPERATURE_FIELD]
            + CHART_OPTIONAL_FIELDS
        )
    )

    for field in fields:

        if field not in cycle.columns:
            normalized[field] = np.nan
            continue

        values = pd.to_numeric(
            cycle[field],
            errors="coerce",
        )

        if field == TEMPERATURE_FIELD:
            values = values.where(
                values.between(
                    TEMPERATURE_MIN_DEGC,
                    TEMPERATURE_MAX_DEGC,
                    inclusive="both",
                )
            )

        series = pd.Series(
            values.to_numpy(),
            index=cycle["time"],
        )

        # Leere Werte zuerst entfernen: Skalar- und Kurvenzeilen können denselben Zeitstempel haben;
        # sonst verdrängt die leere Zeile den gültigen Wert.
        series = series.dropna()
        series = (
            series
            .loc[
                ~series.index.duplicated(
                    keep="last"
                )
            ]
            .sort_index()
        )

        if series.empty:
            normalized[field] = np.nan
            continue

        if field in MESSGRAFIK_INPUTS:
            expanded = series.reindex(series.index.union(target_time)).sort_index()
            normalized[field] = (
                expanded.interpolate(method="time", limit_area="inside")
                .reindex(target_time)
                .to_numpy()
            )
        else:
            # Reproduce the prospective TXT+Influx preparation contract:
            # each model timestamp receives the latest preceding scalar value.
            scalar_samples = pd.DataFrame(
                {"time": series.index, field: series.to_numpy()}
            ).sort_values("time")
            normalized[field] = pd.merge_asof(
                normalized[["time"]],
                scalar_samples,
                on="time",
                direction="backward",
            )[field].to_numpy()

    normalized["_time"] = pd.to_datetime(
        normalized["time"],
        utc=True,
    )

    return normalized


def prepare_cycle(
    cycle: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, object]]:

    cycle = cycle.copy()

    machine_cycle = int(
        pd.to_numeric(
            cycle[CYCLE_FIELD],
            errors="raise",
        ).iloc[0]
    )

    if "cycle_start_timestamp" not in cycle.columns:
        raise ValueError(
            "Step 2 requires cycle_start_timestamp from Step 1."
        )

    if "cycle_end_timestamp" not in cycle.columns:
        raise ValueError(
            "Step 2 requires cycle_end_timestamp from Step 1."
        )

    cycle_start = pd.to_datetime(
        cycle["cycle_start_timestamp"].iloc[0],
        utc=True,
    )

    cycle_end = pd.to_datetime(
        cycle["cycle_end_timestamp"].iloc[0],
        utc=True,
    )

    if pd.isna(cycle_start) or pd.isna(cycle_end) or cycle_end <= cycle_start:
        audit = {
            "machine_cycle": machine_cycle,
            "cycle_start_timestamp": cycle_start,
            "cycle_end_timestamp": cycle_end,
            "status": "REJECTED",
            "reason": "missing_or_invalid_messgrafik_interval",
            "rows": 0,
            "source_sample_count": 0,
            "duration_s": np.nan,
            "reported_cycle_time_s": np.nan,
            "minimum_required_samples": np.nan,
            "median_interval_s": np.nan,
            "p95_interval_s": np.nan,
            "minimum_required_field_coverage_percent": 0.0,
            "temperature_valid_coverage_percent": np.nan,
            "temperature_imputed_percent": np.nan,
            "temperature_cycle_median_degc": np.nan,
            "heater_zone_5_actual_median_degc": np.nan,
            "heater_zone_5_setpoint_degc": np.nan,
            "cooling_setpoint_degc": np.nan,
            "recipe_source": "unavailable",
        }
        return pd.DataFrame(), audit

    required_messgrafik_fields = [
        field
        for field in PHYSICAL_INPUTS
        if field in MESSGRAFIK_INPUTS and field in cycle.columns
    ]
    source_sample_counts = {
        field: int(
            pd.to_datetime(
                cycle.loc[
                    pd.to_numeric(cycle[field], errors="coerce").notna(),
                    "_time",
                ],
                utc=True,
                errors="coerce",
            )
            .dropna()
            .nunique()
        )
        for field in required_messgrafik_fields
    }
    source_sample_count = (
        min(source_sample_counts.values())
        if source_sample_counts
        else 0
    )
    reported_cycle_times = pd.to_numeric(
        cycle["influx_zykluszeit_istwert_s"],
        errors="coerce",
    )
    reported_cycle_times = reported_cycle_times[
        np.isfinite(reported_cycle_times) & (reported_cycle_times > 0.0)
    ]
    reported_cycle_time = (
        float(reported_cycle_times.max())
        if not reported_cycle_times.empty
        else np.nan
    )

    feature_window_end = cycle_end
    if np.isfinite(reported_cycle_time):
        feature_window_end = min(
            cycle_end,
            cycle_start + pd.Timedelta(seconds=reported_cycle_time),
        )
    cycle["cycle_end_timestamp"] = feature_window_end

    cycle = normalize_cycle_window(
        cycle
    ).reset_index(drop=True)

    cycle["time_s"] = (
        cycle["time"]
        - cycle["time"].iloc[0]
    ).dt.total_seconds()

    cycle["id"] = machine_cycle

    # Authoritative model timestamp is the first Messgrafik sample.
    cycle["timestamp"] = cycle_start

    cycle["cycle_start_timestamp"] = cycle_start
    cycle["cycle_end_timestamp"] = cycle_end

    for field in REQUIRED_RAW_FIELDS:
        cycle[field] = pd.to_numeric(
            cycle[field],
            errors="coerce",
        )

    if TEMPERATURE_FIELD in cycle.columns:

        raw_temperature = pd.to_numeric(
            cycle[TEMPERATURE_FIELD],
            errors="coerce",
        )

        valid_temperature = raw_temperature.between(
            TEMPERATURE_MIN_DEGC,
            TEMPERATURE_MAX_DEGC,
            inclusive="both",
        )

        temperature_coverage = float(
            valid_temperature.mean() * 100.0
        )

        temperature_median = float(
            raw_temperature
            .where(valid_temperature)
            .median()
        )

        cycle[TEMPERATURE_FIELD] = (
            raw_temperature.where(
                valid_temperature
            )
        )

        if np.isfinite(temperature_median):
            cycle[TEMPERATURE_FIELD] = (
                cycle[TEMPERATURE_FIELD]
                .fillna(temperature_median)
            )

    else:
        temperature_coverage = np.nan
        temperature_median = np.nan

    heater_actual_median = float(
        cycle[HEATER_ACTUAL_FIELD].median()
    )

    heater_override = optional_float(
        "CURRENT_HEIZZONE_5_SETPOINT_DEGC"
    )

    if np.isfinite(heater_override):

        heater_setpoint = heater_override
        recipe_source = "operator_or_node_red"

    elif np.isfinite(heater_actual_median):

        nearest = float(
            ALLOWED_HEATER_SETPOINTS[
                np.argmin(
                    np.abs(
                        ALLOWED_HEATER_SETPOINTS
                        - heater_actual_median
                    )
                )
            ]
        )

        heater_setpoint = (
            nearest
            if abs(
                heater_actual_median
                - nearest
            ) <= MAX_HEATER_DISTANCE_DEGC
            else np.nan
        )

        recipe_source = (
            "nearest_setpoint_from_zone5_actual"
        )

    else:

        heater_setpoint = np.nan
        recipe_source = "unavailable"

    cooling_setpoint = optional_float(
        "CURRENT_T_COOLING_SETPOINT_DEGC"
    )

    if not np.isfinite(cooling_setpoint):
        cooling_setpoint = 30.0

    cycle["heizzone_5_setpoint_cycle"] = (
        heater_setpoint
    )

    cycle["t_cooling_setpoint_degc"] = (
        cooling_setpoint
    )

    deltas = (
        cycle["time"]
        .diff()
        .dt.total_seconds()
        .dropna()
    )

    duration = float(
        (
            cycle_end - cycle_start
        ).total_seconds()
    )

    minimum_required_samples = MIN_SAMPLES

    coverage = (
        cycle[
            PHYSICAL_INPUTS
            + CONTEXT_INPUTS
        ]
        .notna()
        .mean()
        .mul(100.0)
    )

    minimum_coverage = float(
        coverage.min()
    )

    median_interval = (
        float(deltas.median())
        if not deltas.empty
        else np.nan
    )

    p95_interval = (
        float(deltas.quantile(0.95))
        if not deltas.empty
        else np.nan
    )

    reasons: list[str] = []

    if not np.isfinite(reported_cycle_time):
        reasons.append("missing_or_invalid_reported_cycle_time")

    if len(cycle) < MIN_SAMPLES:
        reasons.append(
            "too_few_samples"
        )

    if minimum_coverage < MIN_FIELD_COVERAGE_PERCENT:
        low_coverage_fields = coverage[
            coverage < MIN_FIELD_COVERAGE_PERCENT
        ]

        reasons.append(
            "low_required_field_coverage: "
            + ", ".join(
                f"{field}={percent:.1f}%"
                for field, percent in low_coverage_fields.items()
            )
        )

    if (
        not np.isfinite(median_interval)
        or median_interval > MAX_MEDIAN_INTERVAL_S
    ):
        reasons.append(
            "irregular_median_interval"
        )

    if (
        not np.isfinite(p95_interval)
        or p95_interval > MAX_P95_INTERVAL_S
    ):
        reasons.append(
            "large_sampling_gaps"
        )

    audit = {
        "machine_cycle": machine_cycle,

        "cycle_start_timestamp":
            cycle_start,

        "cycle_end_timestamp":
            cycle_end,

        "status":
            "READY"
            if not reasons
            else "REJECTED",

        "reason":
            ", ".join(reasons),

        "rows":
            len(cycle),

        "source_sample_count":
            source_sample_count,

        "duration_s":
            duration,

        "reported_cycle_time_s":
            reported_cycle_time,

        "feature_window_duration_s":
            float((feature_window_end - cycle_start).total_seconds()),

        "minimum_required_samples":
            minimum_required_samples,

        "median_interval_s":
            median_interval,

        "p95_interval_s":
            p95_interval,

        "minimum_required_field_coverage_percent":
            minimum_coverage,

        "temperature_valid_coverage_percent":
            temperature_coverage,

        "temperature_imputed_percent":
            (
                100.0 - temperature_coverage
                if np.isfinite(
                    temperature_coverage
                )
                else np.nan
            ),

        "temperature_cycle_median_degc":
            temperature_median,

        "heater_zone_5_actual_median_degc":
            heater_actual_median,

        "heater_zone_5_setpoint_degc":
            heater_setpoint,

        "cooling_setpoint_degc":
            cooling_setpoint,

        "recipe_source":
            recipe_source,
    }

    return cycle, audit


def main() -> None:
    if not INPUT_PATH.is_file():
        raise FileNotFoundError(f"Run Step 1 first. Missing input: {INPUT_PATH}")

    raw = pd.read_parquet(INPUT_PATH)
    missing = [field for field in REQUIRED_RAW_FIELDS if field not in raw.columns]
    if missing:
        raise ValueError("Step 2 missing required InfluxDB fields: " + ", ".join(missing))

    prepared_cycles = []
    audits = []
    for _, cycle in raw.groupby(CYCLE_FIELD, sort=True):
        prepared, audit = prepare_cycle(cycle)
        audits.append(audit)
        if audit["status"] == "READY":
            prepared_cycles.append(prepared)

    audit_frame = pd.DataFrame(audits)
    audit_path = OUTPUT_DIR / "cycle_preparation_audit.csv"
    output_path = OUTPUT_DIR / "prepared_completed_cycles.parquet"
    audit_frame.to_csv(audit_path, index=False, encoding="utf-8-sig")
    if prepared_cycles:
        pd.concat(prepared_cycles, ignore_index=True).to_parquet(output_path, index=False)
    else:
        pd.DataFrame().to_parquet(output_path, index=False)

    ready = audit_frame["status"].eq("READY").sum()
    print("STEP 2 - CYCLE VALIDATION AND PREPARATION")
    print(f"Cycles checked : {len(audit_frame)}")
    print(f"Cycles ready   : {ready}")
    print(f"Cycles rejected: {len(audit_frame) - ready}")
    for row in audit_frame.itertuples(index=False):
        detail = "ready" if row.status == "READY" else row.reason
        print(
            f"Cycle {row.machine_cycle}: {row.status} ({detail}); "
            f"optional temperature valid={row.temperature_valid_coverage_percent:.1f}%, "
            f"imputed={row.temperature_imputed_percent:.1f}%"
        )
    print(f"Output         : {output_path}")

    if not prepared_cycles:
        print(
        "No cycle was ready for Candidate 15 inference. "
        "Pipeline continues; inspect cycle preparation status."
    )


if __name__ == "__main__":
    main()
