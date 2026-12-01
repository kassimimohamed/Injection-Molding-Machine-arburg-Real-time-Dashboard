"""Persist final Candidate 15 deployment outputs in PostgreSQL."""

from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
FINAL_ROOT = ROOT / "final_model_candidate15"

STEP1_RAW_PATH = (
    FINAL_ROOT
    / "artifacts"
    / "step_01_extraction"
    / "completed_cycles_raw.parquet"
)

STEP2_DIR = (
    FINAL_ROOT
    / "artifacts"
    / "step_02_preparation"
)

RAW_PATH = STEP2_DIR / "prepared_completed_cycles.parquet"
PREPARATION_AUDIT_PATH = STEP2_DIR / "cycle_preparation_audit.csv"

STEP3_DIR = (
    FINAL_ROOT
    / "artifacts"
    / "step_03_features"
)

RAW_FEATURE_PATH = (
    STEP3_DIR
    / "candidate15_raw_cycle_features.parquet"
)

MODEL_INPUT_PATH = (
    STEP3_DIR
    / "candidate15_model_input.parquet"
)

SCORES_PATH = (
    FINAL_ROOT
    / "artifacts"
    / "step_04_scoring"
    / "candidate15_cycle_scores.parquet"
)

MODEL_PATH = (
    FINAL_ROOT
    / "frozen_artifacts"
    / "best_anomaly_model.joblib"
)

OUT = (
    FINAL_ROOT
    / "artifacts"
    / "step_05_postgresql"
)

OUT.mkdir(parents=True, exist_ok=True)


MACHINE_ID = os.getenv(
    "PDM_MACHINE_ID",
    "arburg_01",
)

MACHINE_NAME = os.getenv(
    "PDM_MACHINE_NAME",
    "Arburg",
)

MODEL_VERSION = "candidate15_final_29features_lof_ensemble"

CYCLE_FIELD = "Zyklenzaehler_Maschine"


def env_value(name):
    value = os.getenv(name)

    if value:
        return value

    path = ROOT / ".env"

    if path.is_file():
        for line in path.read_text(
            encoding="utf-8-sig"
        ).splitlines():

            if (
                line.strip()
                and not line.lstrip().startswith("#")
                and "=" in line
            ):
                key, candidate = line.split("=", 1)

                if key.strip() == name:
                    return (
                        candidate
                        .strip()
                        .strip('"')
                        .strip("'")
                    )

    return None


def json_record(series):
    clean = {}

    for key, value in series.items():
        if pd.isna(value):
            clean[key] = None

        elif isinstance(value, pd.Timestamp):
            clean[key] = value.isoformat()

        elif hasattr(value, "item"):
            clean[key] = value.item()

        else:
            clean[key] = value

    return json.dumps(
        clean,
        ensure_ascii=True,
        allow_nan=False,
    )


def berlin_time_to_utc(value):
    timestamp = pd.Timestamp(value)

    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize(
            "Europe/Berlin",
            ambiguous="raise",
            nonexistent="raise",
        )

    return timestamp.tz_convert("UTC")


def optional_float(value):
    if value is None:
        return None

    try:
        number = float(value)
    except (TypeError, ValueError):
        return None

    if not np.isfinite(number):
        return None

    return number


def optional_int(value):
    if value is None:
        return None

    try:
        number = float(value)
    except (TypeError, ValueError):
        return None

    if not np.isfinite(number):
        return None

    return int(number)


def audit_value(row, *names, default=None):
    """
    Read a value from the Step-2 audit without assuming that
    every audit version contains every diagnostic column.
    """

    for name in names:
        if name not in row.index:
            continue

        value = row[name]

        if pd.isna(value):
            continue

        return value

    return default


def cycle_start_from_step1(step1_raw, cycle_id):
    """
    Obtain the real cycle start timestamp from Step 1.

    This is important for rejected cycles because they do not
    appear in the prepared Step-2 parquet.
    """

    if CYCLE_FIELD not in step1_raw.columns:
        raise ValueError(
            f"Step 1 data does not contain {CYCLE_FIELD}."
        )

    counter = pd.to_numeric(
        step1_raw[CYCLE_FIELD],
        errors="coerce",
    )

    group = step1_raw.loc[
        counter.eq(cycle_id)
    ].copy()

    if group.empty:
        raise ValueError(
            f"Step 1 contains no rows for cycle {cycle_id}."
        )

    if "cycle_start_timestamp" in group.columns:
        starts = pd.to_datetime(
            group["cycle_start_timestamp"],
            errors="coerce",
        ).dropna()

        if not starts.empty:
            return berlin_time_to_utc(
                starts.min()
            )

    if "_time" in group.columns:
        starts = pd.to_datetime(
            group["_time"],
            errors="coerce",
        ).dropna()

        if not starts.empty:
            return berlin_time_to_utc(
                starts.min()
            )

    if "time" in group.columns:
        starts = pd.to_datetime(
            group["time"],
            errors="coerce",
        ).dropna()

        if not starts.empty:
            return berlin_time_to_utc(
                starts.min()
            )

    raise ValueError(
        f"No valid cycle start timestamp is available "
        f"for cycle {cycle_id}."
    )


DDL = """
CREATE TABLE IF NOT EXISTS pdm_machines (
    machine_id text PRIMARY KEY,
    machine_name text NOT NULL,
    machine_type text NOT NULL,
    enabled boolean NOT NULL DEFAULT true
);

CREATE TABLE IF NOT EXISTS pdm_cycle_results (
    cycle_uid text PRIMARY KEY,
    machine_id text NOT NULL,
    machine_name text NOT NULL,
    machine_type text NOT NULL DEFAULT 'injection_molding',
    machine_cycle bigint NOT NULL,
    cycle_start timestamptz NOT NULL,
    heater_zone_5_setpoint_degc double precision,
    cooling_setpoint_degc double precision,
    data_quality_status text NOT NULL,
    data_quality_reason text,
    anomaly_score double precision,
    anomaly_threshold double precision,
    detector_status text NOT NULL,
    operational_status text NOT NULL,
    model_version text NOT NULL,
    node_mapping_version text NOT NULL DEFAULT 'current',
    features jsonb NOT NULL DEFAULT '{}'::jsonb,
    processed_at timestamptz NOT NULL,
    updated_at timestamptz NOT NULL DEFAULT now()
);

ALTER TABLE pdm_cycle_results
ADD COLUMN IF NOT EXISTS anomaly_margin_iqr double precision;

ALTER TABLE pdm_cycle_results
ADD COLUMN IF NOT EXISTS anomaly_probability double precision;

ALTER TABLE pdm_cycle_results
ADD COLUMN IF NOT EXISTS confidence_class text;

ALTER TABLE pdm_cycle_results
ADD COLUMN IF NOT EXISTS requires_review boolean;

ALTER TABLE pdm_cycle_results
ADD COLUMN IF NOT EXISTS shadow_model text;

ALTER TABLE pdm_cycle_results
ADD COLUMN IF NOT EXISTS shadow_score double precision;

ALTER TABLE pdm_cycle_results
ADD COLUMN IF NOT EXISTS shadow_threshold double precision;

ALTER TABLE pdm_cycle_results
ADD COLUMN IF NOT EXISTS shadow_margin_iqr double precision;

ALTER TABLE pdm_cycle_results
ADD COLUMN IF NOT EXISTS shadow_status text;

ALTER TABLE pdm_cycle_results
ADD COLUMN IF NOT EXISTS shadow_anomaly_probability double precision;

ALTER TABLE pdm_cycle_results
ADD COLUMN IF NOT EXISTS regime_status text;

ALTER TABLE pdm_cycle_results
ADD COLUMN IF NOT EXISTS sample_count integer;

ALTER TABLE pdm_cycle_results
ADD COLUMN IF NOT EXISTS cycle_duration_s double precision;

ALTER TABLE pdm_cycle_results
ADD COLUMN IF NOT EXISTS median_sampling_interval_s double precision;

ALTER TABLE pdm_cycle_results
ADD COLUMN IF NOT EXISTS p95_sampling_interval_s double precision;

ALTER TABLE pdm_cycle_results
ADD COLUMN IF NOT EXISTS minimum_field_coverage_percent double precision;

ALTER TABLE pdm_cycle_results
ADD COLUMN IF NOT EXISTS recipe_context_ready boolean;

ALTER TABLE pdm_cycle_results
ADD COLUMN IF NOT EXISTS ready_for_anomaly_scoring boolean;

ALTER TABLE pdm_cycle_results
ADD COLUMN IF NOT EXISTS quality_probability double precision;

ALTER TABLE pdm_cycle_results
ADD COLUMN IF NOT EXISTS predicted_quality smallint;

ALTER TABLE pdm_cycle_results
ADD COLUMN IF NOT EXISTS quality_status text DEFAULT 'NOT_EVALUATED';

ALTER TABLE pdm_cycle_results
ADD COLUMN IF NOT EXISTS quality_model_version text;

ALTER TABLE pdm_cycle_results
ADD COLUMN IF NOT EXISTS actual_quality_label smallint;

ALTER TABLE pdm_cycle_results
ADD COLUMN IF NOT EXISTS actual_quality_source text;

CREATE TABLE IF NOT EXISTS pdm_cycle_features (
    cycle_uid text PRIMARY KEY
        REFERENCES pdm_cycle_results(cycle_uid)
        ON DELETE CASCADE,
    machine_id text NOT NULL,
    machine_cycle bigint NOT NULL,
    raw_features jsonb NOT NULL,
    normalized_features jsonb NOT NULL,
    feature_count integer NOT NULL,
    model_version text NOT NULL,
    updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS pdm_cycle_raw_samples (
    cycle_uid text NOT NULL
        REFERENCES pdm_cycle_results(cycle_uid)
        ON DELETE CASCADE,
    sample_time timestamptz NOT NULL,
    sample_index integer NOT NULL,
    sensor_values jsonb NOT NULL,
    PRIMARY KEY (cycle_uid, sample_index)
);

CREATE INDEX IF NOT EXISTS
ix_pdm_cycle_results_machine_time
ON pdm_cycle_results(machine_id, cycle_start DESC);

CREATE INDEX IF NOT EXISTS
ix_pdm_raw_samples_time
ON pdm_cycle_raw_samples(sample_time);
"""


def main():

    # ---------------------------------------------------------
    # 1. Inputs that must always exist
    # ---------------------------------------------------------

    required_base_paths = [
        PREPARATION_AUDIT_PATH,
        STEP1_RAW_PATH,
        MODEL_PATH,
    ]

    missing_base_paths = [
        str(path)
        for path in required_base_paths
        if not path.is_file()
    ]

    if missing_base_paths:
        raise FileNotFoundError(
            "Step 5 required input missing: "
            + ", ".join(missing_base_paths)
        )

    database_url = env_value("DATABASE_URL")

    if not database_url:
        raise ValueError(
            "DATABASE_URL is not configured "
            "in the environment or .env file."
        )

    try:
        import psycopg

    except ImportError as error:
        raise ImportError(
            "Install PostgreSQL driver once: "
            "pip install 'psycopg[binary]'"
        ) from error

    # ---------------------------------------------------------
    # 2. Step-2 audit is authoritative
    # ---------------------------------------------------------

    audit = pd.read_csv(
        PREPARATION_AUDIT_PATH,
        encoding="utf-8-sig",
    )

    if audit.empty:
        raise ValueError(
            "Step 2 preparation audit contains no cycles."
        )

    if "machine_cycle" not in audit.columns:
        raise ValueError(
            "Step 2 preparation audit does not contain "
            "'machine_cycle'."
        )

    if "status" not in audit.columns:
        raise ValueError(
            "Step 2 preparation audit does not contain "
            "'status'."
        )

    audit["machine_cycle"] = pd.to_numeric(
        audit["machine_cycle"],
        errors="coerce",
    )

    audit = audit.loc[
        audit["machine_cycle"].notna()
    ].copy()

    audit["machine_cycle"] = (
        audit["machine_cycle"].astype(int)
    )

    # FastAPI normally processes one explicitly requested cycle.
    # This additionally protects against accidentally consuming
    # an old audit batch.
    target_cycle = os.getenv(
        "PDM_TARGET_MACHINE_CYCLE"
    )

    if target_cycle:
        target_cycle = int(target_cycle)

        audit = audit.loc[
            audit["machine_cycle"].eq(target_cycle)
        ].copy()

        if audit.empty:
            raise ValueError(
                f"Step 2 audit does not contain requested "
                f"cycle {target_cycle}."
            )

    # ---------------------------------------------------------
    # 3. Load Step-1 raw extraction
    # ---------------------------------------------------------

    step1_raw = pd.read_parquet(
        STEP1_RAW_PATH
    )

    # ---------------------------------------------------------
    # 4. Determine whether scoring artifacts are required
    # ---------------------------------------------------------

    ready_audit = audit.loc[
        audit["status"].astype(str).str.upper().eq("READY")
    ].copy()

    rejected_audit = audit.loc[
        ~audit["status"].astype(str).str.upper().eq("READY")
    ].copy()

    has_ready_cycles = not ready_audit.empty

    raw = pd.DataFrame()
    raw_features = pd.DataFrame()
    normalized = pd.DataFrame()
    scores = pd.DataFrame()
    feature_cols = []

    if has_ready_cycles:

        required_ready_paths = [
            RAW_PATH,
            RAW_FEATURE_PATH,
            MODEL_INPUT_PATH,
            SCORES_PATH,
        ]

        missing_ready_paths = [
            str(path)
            for path in required_ready_paths
            if not path.is_file()
        ]

        if missing_ready_paths:
            raise FileNotFoundError(
                "READY cycle requires Step 3/4 output, "
                "but input is missing: "
                + ", ".join(missing_ready_paths)
            )

        raw = pd.read_parquet(
            RAW_PATH
        )

        raw_features = (
            pd.read_parquet(
                RAW_FEATURE_PATH
            )
            .set_index("id")
        )

        normalized = (
            pd.read_parquet(
                MODEL_INPUT_PATH
            )
            .set_index("id")
        )

        scores = pd.read_parquet(
            SCORES_PATH
        )

        feature_cols = list(
            joblib.load(
                MODEL_PATH
            )["feature_columns"]
        )

        ready_ids = set(
            ready_audit["machine_cycle"]
            .astype(int)
            .tolist()
        )

        normalized_ids = set(
            pd.to_numeric(
                normalized.index,
                errors="coerce",
            )
            .dropna()
            .astype(int)
        )

        score_ids = set(
            pd.to_numeric(
                scores["id"],
                errors="coerce",
            )
            .dropna()
            .astype(int)
        )

        missing_normalized = (
            ready_ids - normalized_ids
        )

        missing_scores = (
            ready_ids - score_ids
        )

        if missing_normalized:
            raise ValueError(
                "READY cycle missing from Step 3 output: "
                + ", ".join(
                    str(value)
                    for value
                    in sorted(missing_normalized)
                )
            )

        if missing_scores:
            raise ValueError(
                "READY cycle missing from Step 4 output: "
                + ", ".join(
                    str(value)
                    for value
                    in sorted(missing_scores)
                )
            )

        # Only consume cycles authorized by the current Step-2 audit.
        raw = raw.loc[
            pd.to_numeric(
                raw["id"],
                errors="coerce",
            ).isin(ready_ids)
        ].copy()

        scores = scores.loc[
            pd.to_numeric(
                scores["id"],
                errors="coerce",
            ).isin(ready_ids)
        ].copy()

        raw["time"] = pd.to_datetime(
            raw["time"],
            errors="coerce",
        )

    # ---------------------------------------------------------
    # 5. Build PostgreSQL rows
    # ---------------------------------------------------------

    cycle_rows = []
    quality_rows = []
    feature_rows = []
    sample_rows = []

    rejected_cycle_uids = []

    # =========================================================
    # READY CYCLES
    # =========================================================

    for audit_row in ready_audit.to_dict(
        orient="records"
    ):

        cycle_id = int(
            audit_row["machine_cycle"]
        )

        score_rows = scores.loc[
            pd.to_numeric(
                scores["id"],
                errors="coerce",
            ).eq(cycle_id)
        ]

        if len(score_rows) != 1:
            raise ValueError(
                f"Expected exactly one Step-4 score "
                f"for READY cycle {cycle_id}; "
                f"found {len(score_rows)}."
            )

        score = next(
            score_rows.itertuples(
                index=False
            )
        )

        group = raw.loc[
            pd.to_numeric(
                raw["id"],
                errors="coerce",
            ).eq(cycle_id)
        ].sort_values(
            "time"
        ).reset_index(
            drop=True
        )

        if group.empty:
            raise ValueError(
                f"READY cycle {cycle_id} contains no "
                "prepared Step-2 samples."
            )

        cycle_start_value = (
            getattr(
                score,
                "Time",
                None,
            )
            or getattr(
                score,
                "Timestamp",
                None,
            )
        )

        if cycle_start_value is None:
            cycle_start = cycle_start_from_step1(
                step1_raw,
                cycle_id,
            )

        else:
            cycle_start = berlin_time_to_utc(
                cycle_start_value
            )

        cycle_uid = (
            f"{MACHINE_ID}:"
            f"{cycle_id}:"
            f"{MODEL_VERSION}"
        )

        heater = pd.to_numeric(
            group.get(
                "heizzone_5_setpoint_cycle"
            ),
            errors="coerce",
        ).median()

        cooling = pd.to_numeric(
            group.get(
                "t_cooling_setpoint_degc"
            ),
            errors="coerce",
        ).median()

        operational_status = (
            "REVIEW"
            if bool(score.requires_review)
            else str(score.operational_status)
        )

        sample_times = (
            group["time"]
            .dropna()
            .sort_values()
        )

        intervals = (
            sample_times
            .diff()
            .dt.total_seconds()
            .dropna()
        )

        observed_duration = (
            (
                sample_times.max()
                - sample_times.min()
            ).total_seconds()
            if len(sample_times) > 1
            else 0.0
        )

        # This duration defines the stored Messgrafik sample interval used by
        # the cycle-curve endpoint. The scalar machine cycle time remains an
        # input signal and must not crop the structured chart window.
        duration = float(observed_duration)

        required_signals = [
            column
            for column in [
                "einspritzdruck_ist_bar",
                "druckmesssystem_3_ist_bar",
                "werkzeugkraft_ist_kn",
                "auswerferweg_ist_mm",
                "werkzeugweg_ist_mm",
                "schneckenvolumen_ist_cm3",
                "werkzeuggeschwindigkeit_ist_mm_per_s",
                "einspritzstrom_ist_cm3_per_s",
                "influx_zykluszeit_istwert_s",
                "influx_dosierzeit_s",
                "influx_werkzeugsicherungszeit_s",
                "influx_oeltemperatur_degc",
            ]
            if column in group.columns
        ]

        minimum_coverage = min(
            (
                group[column]
                .notna()
                .mean()
                * 100
                for column
                in required_signals
            ),
            default=0.0,
        )

        cycle_rows.append(
            (
                cycle_uid,
                MACHINE_ID,
                MACHINE_NAME,
                cycle_id,
                cycle_start.to_pydatetime(),
                (
                    None
                    if pd.isna(heater)
                    else float(heater)
                ),
                (
                    None
                    if pd.isna(cooling)
                    else float(cooling)
                ),
                "READY",
                None,
                float(score.lof_score),
                float(score.lof_threshold),
                float(score.lof_margin_iqr),
                float(
                    score.lof_anomaly_probability
                ),
                str(
                    score.lof_confidence_class
                ),
                bool(score.requires_review),
                (
                    "ANOMALY"
                    if bool(score.lof_flag)
                    else "NORMAL"
                ),
                operational_status,
                "Ensemble",
                float(score.ensemble_score),
                float(
                    score.ensemble_threshold
                ),
                float(
                    score.ensemble_margin_iqr
                ),
                (
                    "ANOMALY"
                    if bool(score.ensemble_flag)
                    else "NORMAL"
                ),
                float(
                    score.ensemble_anomaly_probability
                ),
                str(
                    getattr(
                        score,
                        "regime_status",
                        "unknown",
                    )
                ),
                MODEL_VERSION,
                "current",
                "{}",
                pd.Timestamp.now(
                    tz="UTC"
                ).to_pydatetime(),
            )
        )

        quality_rows.append(
            (
                len(group),
                float(duration),
                (
                    float(
                        intervals.median()
                    )
                    if len(intervals)
                    else None
                ),
                (
                    float(
                        intervals.quantile(.95)
                    )
                    if len(intervals)
                    else None
                ),
                float(minimum_coverage),
                True,
                True,
                cycle_uid,
            )
        )

        raw_row = raw_features.loc[
            cycle_id,
            feature_cols,
        ]

        normalized_row = normalized.loc[
            cycle_id,
            feature_cols,
        ]

        feature_rows.append(
            (
                cycle_uid,
                MACHINE_ID,
                cycle_id,
                json_record(raw_row),
                json_record(normalized_row),
                len(feature_cols),
                MODEL_VERSION,
            )
        )

        excluded = {
            "id",
            "timestamp",
            "time",
            "time_s",
            "_time",
            "_measurement",
        }

        sensor_cols = [
            column
            for column in group.columns
            if column not in excluded
        ]

        for sample_index, sample in (
            group.iterrows()
        ):
            sample_time_utc = (
                berlin_time_to_utc(
                    sample["time"]
                )
            )

            sample_rows.append(
                (
                    cycle_uid,
                    sample_time_utc.to_pydatetime(),
                    int(sample_index),
                    json_record(
                        sample[sensor_cols]
                    ),
                )
            )

    # =========================================================
    # REJECTED / NOT READY CYCLES
    # =========================================================

    for audit_row in rejected_audit.to_dict(
        orient="records"
    ):

        audit_series = pd.Series(
            audit_row
        )

        cycle_id = int(
            audit_row["machine_cycle"]
        )

        cycle_uid = (
            f"{MACHINE_ID}:"
            f"{cycle_id}:"
            f"{MODEL_VERSION}"
        )

        rejected_cycle_uids.append(
            cycle_uid
        )

        cycle_start = (
            cycle_start_from_step1(
                step1_raw,
                cycle_id,
            )
        )

        status = str(
            audit_row.get(
                "status",
                "REJECTED",
            )
        ).upper()

        reason = audit_row.get(
            "reason"
        )

        if pd.isna(reason):
            reason = None
        elif reason is not None:
            reason = str(reason)

        heater = optional_float(
            audit_value(
                audit_series,
                "heater_zone_5_setpoint_degc",
                "heizzone_5_setpoint_cycle",
                "heater_setpoint_degc",
            )
        )

        cooling = optional_float(
            audit_value(
                audit_series,
                "cooling_setpoint_degc",
                "t_cooling_setpoint_degc",
            )
        )

        sample_count = optional_int(
            audit_value(
                audit_series,
                "sample_count",
                "samples",
            )
        )

        duration = optional_float(
            audit_value(
                audit_series,
                "cycle_duration_s",
                "duration_s",
            )
        )

        median_interval = optional_float(
            audit_value(
                audit_series,
                "median_sampling_interval_s",
                "median_interval_s",
            )
        )

        p95_interval = optional_float(
            audit_value(
                audit_series,
                "p95_sampling_interval_s",
                "p95_interval_s",
            )
        )

        minimum_coverage = optional_float(
            audit_value(
                audit_series,
                "minimum_field_coverage_percent",
                "minimum_coverage_percent",
                "min_required_coverage_percent",
            )
        )

        recipe_context_ready_value = (
            audit_value(
                audit_series,
                "recipe_context_ready",
                default=False,
            )
        )

        recipe_context_ready = (
            bool(recipe_context_ready_value)
            if not pd.isna(
                recipe_context_ready_value
            )
            else False
        )

        cycle_rows.append(
            (
                cycle_uid,
                MACHINE_ID,
                MACHINE_NAME,
                cycle_id,
                cycle_start.to_pydatetime(),
                heater,
                cooling,

                # Data quality
                status,
                reason,

                # LOF was NOT executed
                None,
                None,
                None,
                None,
                None,

                # Rejected data requires attention,
                # but this is NOT an anomaly decision.
                True,

                # detector_status
                "NOT_EVALUATED",

                # operational_status
                "NOT_EVALUATED",

                # Shadow model
                "Ensemble",
                None,
                None,
                None,
                "NOT_EVALUATED",
                None,

                # Regime
                str(
                    audit_value(
                        audit_series,
                        "regime_status",
                        default="not_available",
                    )
                ),

                MODEL_VERSION,
                "current",
                "{}",
                pd.Timestamp.now(
                    tz="UTC"
                ).to_pydatetime(),
            )
        )

        quality_rows.append(
            (
                sample_count,
                duration,
                median_interval,
                p95_interval,
                minimum_coverage,
                recipe_context_ready,
                False,
                cycle_uid,
            )
        )

    # ---------------------------------------------------------
    # 6. Store everything
    # ---------------------------------------------------------

    with psycopg.connect(
        database_url,
        connect_timeout=5,
    ) as connection:

        with connection.cursor() as cursor:

            cursor.execute(DDL)

            cursor.execute(
                """
                INSERT INTO pdm_machines(
                    machine_id,
                    machine_name,
                    machine_type
                )
                VALUES (
                    %s,
                    %s,
                    'injection_molding'
                )
                ON CONFLICT(machine_id)
                DO UPDATE SET
                    machine_name =
                        EXCLUDED.machine_name
                """,
                (
                    MACHINE_ID,
                    MACHINE_NAME,
                ),
            )

            # Remove alternate UIDs for the same machine cycle
            # and model version.
            cleanup_rows = [
                (
                    MACHINE_ID,
                    int(row["machine_cycle"]),
                    MODEL_VERSION,
                    (
                        f"{MACHINE_ID}:"
                        f"{int(row['machine_cycle'])}:"
                        f"{MODEL_VERSION}"
                    ),
                )
                for row
                in audit.to_dict(
                    orient="records"
                )
            ]

            if cleanup_rows:
                cursor.executemany(
                    """
                    DELETE FROM pdm_cycle_results
                    WHERE machine_id=%s
                      AND machine_cycle=%s
                      AND model_version=%s
                      AND cycle_uid<>%s
                    """,
                    cleanup_rows,
                )

            if cycle_rows:
                cursor.executemany(
                    """
                    INSERT INTO pdm_cycle_results(
                        cycle_uid,
                        machine_id,
                        machine_name,
                        machine_cycle,
                        cycle_start,
                        heater_zone_5_setpoint_degc,
                        cooling_setpoint_degc,
                        data_quality_status,
                        data_quality_reason,
                        anomaly_score,
                        anomaly_threshold,
                        anomaly_margin_iqr,
                        anomaly_probability,
                        confidence_class,
                        requires_review,
                        detector_status,
                        operational_status,
                        shadow_model,
                        shadow_score,
                        shadow_threshold,
                        shadow_margin_iqr,
                        shadow_status,
                        shadow_anomaly_probability,
                        regime_status,
                        model_version,
                        node_mapping_version,
                        features,
                        processed_at
                    )
                    VALUES (
                        %s,%s,%s,%s,%s,%s,%s,%s,%s,
                        %s,%s,%s,%s,%s,%s,%s,%s,%s,
                        %s,%s,%s,%s,%s,%s,%s,%s,
                        %s::jsonb,%s
                    )
                    ON CONFLICT(cycle_uid)
                    DO UPDATE SET

                        machine_name =
                            EXCLUDED.machine_name,

                        cycle_start =
                            EXCLUDED.cycle_start,

                        heater_zone_5_setpoint_degc =
                            EXCLUDED.heater_zone_5_setpoint_degc,

                        cooling_setpoint_degc =
                            EXCLUDED.cooling_setpoint_degc,

                        data_quality_status =
                            EXCLUDED.data_quality_status,

                        data_quality_reason =
                            EXCLUDED.data_quality_reason,

                        anomaly_score =
                            EXCLUDED.anomaly_score,

                        anomaly_threshold =
                            EXCLUDED.anomaly_threshold,

                        anomaly_margin_iqr =
                            EXCLUDED.anomaly_margin_iqr,

                        anomaly_probability =
                            EXCLUDED.anomaly_probability,

                        confidence_class =
                            EXCLUDED.confidence_class,

                        requires_review =
                            EXCLUDED.requires_review,

                        detector_status =
                            EXCLUDED.detector_status,

                        operational_status =
                            EXCLUDED.operational_status,

                        shadow_model =
                            EXCLUDED.shadow_model,

                        shadow_score =
                            EXCLUDED.shadow_score,

                        shadow_threshold =
                            EXCLUDED.shadow_threshold,

                        shadow_margin_iqr =
                            EXCLUDED.shadow_margin_iqr,

                        shadow_status =
                            EXCLUDED.shadow_status,

                        shadow_anomaly_probability =
                            EXCLUDED.shadow_anomaly_probability,

                        regime_status =
                            EXCLUDED.regime_status,

                        model_version =
                            EXCLUDED.model_version,

                        node_mapping_version =
                            EXCLUDED.node_mapping_version,

                        features =
                            EXCLUDED.features,

                        processed_at =
                            EXCLUDED.processed_at,

                        updated_at = now()
                    """,
                    cycle_rows,
                )

            # Rejected cycles must not retain stale model
            # features from a previous processing attempt.
            if rejected_cycle_uids:
                cursor.executemany(
                    """
                    DELETE FROM pdm_cycle_features
                    WHERE cycle_uid=%s
                    """,
                    [
                        (cycle_uid,)
                        for cycle_uid
                        in rejected_cycle_uids
                    ],
                )

                cursor.executemany(
                    """
                    DELETE FROM pdm_cycle_raw_samples
                    WHERE cycle_uid=%s
                    """,
                    [
                        (cycle_uid,)
                        for cycle_uid
                        in rejected_cycle_uids
                    ],
                )

            if feature_rows:
                cursor.executemany(
                    """
                    INSERT INTO pdm_cycle_features(
                        cycle_uid,
                        machine_id,
                        machine_cycle,
                        raw_features,
                        normalized_features,
                        feature_count,
                        model_version
                    )
                    VALUES (
                        %s,%s,%s,%s::jsonb,
                        %s::jsonb,%s,%s
                    )
                    ON CONFLICT(cycle_uid)
                    DO UPDATE SET

                        raw_features =
                            EXCLUDED.raw_features,

                        normalized_features =
                            EXCLUDED.normalized_features,

                        feature_count =
                            EXCLUDED.feature_count,

                        model_version =
                            EXCLUDED.model_version,

                        updated_at = now()
                    """,
                    feature_rows,
                )

            if quality_rows:
                cursor.executemany(
                    """
                    UPDATE pdm_cycle_results
                    SET
                        sample_count=%s,
                        cycle_duration_s=%s,
                        median_sampling_interval_s=%s,
                        p95_sampling_interval_s=%s,
                        minimum_field_coverage_percent=%s,
                        recipe_context_ready=%s,
                        ready_for_anomaly_scoring=%s
                    WHERE cycle_uid=%s
                    """,
                    quality_rows,
                )

            # Raw time series remain authoritative in InfluxDB. PostgreSQL stores
            # only cycle-level results and features; sample_rows are intentionally
            # not persisted.

        connection.commit()

    # ---------------------------------------------------------
    # 7. Audit
    # ---------------------------------------------------------

    audit_output = pd.DataFrame(
        {
            "cycles_upserted": [
                len(cycle_rows)
            ],
            "ready_cycles_upserted": [
                len(ready_audit)
            ],
            "rejected_cycles_upserted": [
                len(rejected_audit)
            ],
            "feature_rows_upserted": [
                len(feature_rows)
            ],
            "raw_samples_upserted": [
                0
            ],
            "machine_id": [
                MACHINE_ID
            ],
        }
    )

    audit_output.to_csv(
        OUT / "postgresql_storage_audit.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print(
        "STEP 5 - POSTGRESQL STORAGE"
    )

    print(
        f"Cycle results upserted   : "
        f"{len(cycle_rows)}"
    )

    print(
        f"READY cycles             : "
        f"{len(ready_audit)}"
    )

    print(
        f"REJECTED cycles          : "
        f"{len(rejected_audit)}"
    )

    print(
        f"Feature rows upserted    : "
        f"{len(feature_rows)}"
    )

    print(
        f"Raw samples upserted     : "
        f"{len(sample_rows)}"
    )

    print(
        f"Machine                  : "
        f"{MACHINE_ID}"
    )


if __name__ == "__main__":
    main()
