"""Score product quality for the current cycle with the frozen quality model (Demo: demo/models)."""

from __future__ import annotations

import os
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import psycopg
from scipy.signal import find_peaks
from sklearn.exceptions import InconsistentVersionWarning
from tsfresh import extract_features
from tsfresh.feature_extraction.settings import from_columns


ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "final_model_candidate15" / "frozen_artifacts" / "product_quality_model.joblib"
DATABASE_URL = os.getenv("DATABASE_URL", "")
MACHINE_ID = os.getenv("PDM_MACHINE_ID", "arburg_01")
TARGET_CYCLE = os.getenv("PDM_TARGET_MACHINE_CYCLE")
MODEL_VERSION = "arburg_quality_locked_test_v4_label1bad"
PREPARED_PATH = ROOT / "final_model_candidate15" / "artifacts" / "step_02_preparation" / "prepared_completed_cycles.parquet"

CURVE_MAPPING = {
    "einspritzdruck_ist_bar": "Einspritzdruck, Ist",
    "schneckenvolumen_ist_cm3": "Schneckenvolumen, Ist",
    "einspritzstrom_ist_cm3_per_s": "Einspritzstrom, Ist",
    "werkzeugkraft_ist_kn": "Werkzeugkraft, Ist",
    "druckmesssystem_3_ist_bar": "Druckmesssystem 3, Ist",
    "temperaturmesssystem_5_ist_degc": "Temperaturmesssystem 5, Ist",
}


def load_cycle(machine_cycle: int) -> tuple[str, float, pd.DataFrame]:
    query = """SELECT cycle_uid,heater_zone_5_setpoint_degc,data_quality_status
               FROM pdm_cycle_results WHERE machine_id=%s AND machine_cycle=%s
                 AND node_mapping_version='current' AND data_scope IS NULL
               ORDER BY processed_at DESC LIMIT 1"""
    with psycopg.connect(DATABASE_URL, connect_timeout=5) as connection:
        with connection.cursor() as cursor:
            cursor.execute(query, (MACHINE_ID, machine_cycle))
            row = cursor.fetchone()
    if row is None:
        raise ValueError("Cycle result is unavailable.")
    cycle_uid, melt_temperature, status = row
    if status != "READY" or melt_temperature is None:
        raise ValueError("Cycle is not eligible for product-quality scoring.")
    prepared = pd.read_parquet(PREPARED_PATH)
    cycle_column = "Zyklenzaehler_Maschine" if "Zyklenzaehler_Maschine" in prepared else "id"
    prepared = prepared.loc[pd.to_numeric(prepared[cycle_column], errors="coerce").round().eq(machine_cycle)].copy()
    if prepared.empty:
        raise ValueError("Prepared cycle samples are unavailable.")
    frame = pd.DataFrame({"sample_index": np.arange(len(prepared))})
    for source, target in CURVE_MAPPING.items():
        frame[target] = pd.to_numeric(prepared[source], errors="coerce").to_numpy()
    frame = frame.drop_duplicates("sample_index", keep="last")
    frame = frame.sort_values("sample_index").reset_index(drop=True)
    missing = [field for field in CURVE_MAPPING.values() if frame[field].isna().any()]
    if missing:
        raise ValueError(f"Required quality curves are incomplete: {missing}")
    return str(cycle_uid), float(melt_temperature), frame


def split_phases(curves: pd.DataFrame) -> pd.DataFrame:
    flow = curves["Einspritzstrom, Ist"].to_numpy(dtype=float)
    mask = curves["sample_index"].to_numpy(dtype=float) * 0.05 > 0.4
    gradient = np.gradient(flow[mask])
    changes = np.where(np.abs(gradient) > np.max(np.abs(gradient)) * 0.18)[0]
    first_end = int(changes[0]) if len(changes) else 0
    peaks, properties = find_peaks(-gradient[first_end:], height=0.03)
    peaks += first_end
    if len(peaks) < 2:
        raise ValueError("Quality-model cycle phases could not be detected.")
    top_two = np.sort(peaks[np.argsort(properties["peak_heights"])[-2:]])
    last_value = np.max(gradient[int(top_two.max()):])
    last_index = np.where(np.isclose(gradient, last_value))[0][0]
    removed = int((~mask).sum())
    boundaries = [first_end + removed, int(top_two[0]) + removed,
                  int(top_two[1]) + removed - 1, int(last_index) + removed + 1]
    values = curves.drop(columns="sample_index")
    parts = [
        values.iloc[: boundaries[0] + 1].add_suffix("_inj"),
        values.iloc[boundaries[0] + 1: boundaries[1] + 1].add_suffix("_hold"),
        values.iloc[boundaries[1] + 1: boundaries[2] + 1].add_suffix("_dosage"),
        values.iloc[boundaries[2] + 1: boundaries[3] + 1].add_suffix("_decomp"),
    ]
    result = pd.concat([part.reset_index(drop=True) for part in parts], axis=1)
    result["id"] = 1
    result["time_stamp"] = result.index + 1
    return result


def build_input(artifact: dict, curves: pd.DataFrame, melt_temperature: float) -> pd.DataFrame:
    final_columns = list(artifact["x_train_columns"])
    settings = from_columns([name for name in final_columns if name != "T_melt"])
    phases = split_phases(curves)
    long_frame = phases.melt(
        id_vars=["id", "time_stamp"], var_name="kind", value_name="value"
    ).dropna(subset=["value"])
    extracted = extract_features(
        long_frame, column_id="id", column_sort="time_stamp", column_kind="kind",
        column_value="value", kind_to_fc_parameters=settings, n_jobs=0,
        disable_progressbar=True,
    )
    raw = {"T_melt": melt_temperature, **extracted.iloc[0].to_dict()}
    source_columns = list(artifact["feature_columns"])
    transformed = []
    for name in final_columns:
        fallback = float(artifact["col_to_median"][name])
        value = float(raw.get(name, fallback))
        if not np.isfinite(value):
            value = fallback
        index = source_columns.index(name)
        transformed.append(value * artifact["scaler"].scale_[index] + artifact["scaler"].min_[index])
    return pd.DataFrame([transformed], columns=final_columns)


def eligible_backfill_cycles() -> list[int]:
    query = """
        SELECT DISTINCT r.machine_cycle
        FROM pdm_cycle_results r
        WHERE r.machine_id = %s
          AND r.data_quality_status = 'READY'
          AND r.node_mapping_version = 'current'
          AND r.data_scope IS NULL
          AND (
              r.predicted_quality IS NULL
              OR r.quality_model_version IS DISTINCT FROM %s
          )
          AND EXISTS (
              SELECT 1 FROM pdm_cycle_raw_samples s WHERE s.cycle_uid = r.cycle_uid
          )
        ORDER BY r.machine_cycle
    """
    with psycopg.connect(DATABASE_URL, connect_timeout=5) as connection:
        with connection.cursor() as cursor:
            cursor.execute(query, (MACHINE_ID, MODEL_VERSION))
            return [int(row[0]) for row in cursor.fetchall()]


def score_cycle(artifact: dict, machine_cycle: int) -> tuple[int, float]:
    cycle_uid, melt_temperature, curves = load_cycle(machine_cycle)
    model_input = build_input(artifact, curves, melt_temperature)
    prediction = int(artifact["model"].predict(model_input)[0])
    probabilities = dict(zip(artifact["model"].classes_, artifact["model"].predict_proba(model_input)[0]))
    bad_probability = float(probabilities[1])
    with psycopg.connect(DATABASE_URL, connect_timeout=5) as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """UPDATE pdm_cycle_results
                   SET quality_probability=%s, predicted_quality=%s,
                       quality_status='MODEL_EVALUATED', quality_model_version=%s
                   WHERE cycle_uid=%s""",
                (bad_probability, prediction, MODEL_VERSION, cycle_uid),
            )
    return prediction, bad_probability


def main() -> None:
    if not DATABASE_URL:
        raise ValueError("DATABASE_URL is not configured.")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InconsistentVersionWarning)
        artifact = joblib.load(MODEL_PATH)
    if os.getenv("PDM_QUALITY_BACKFILL", "0") == "1":
        cycles = eligible_backfill_cycles()
        succeeded = 0
        failed = 0
        for machine_cycle in cycles:
            try:
                score_cycle(artifact, machine_cycle)
                succeeded += 1
            except Exception as error:
                failed += 1
                print(f"Quality backfill skipped : cycle={machine_cycle} reason={error}")
        print(f"Quality backfill         : {succeeded} scored, {failed} skipped")
        return

    if TARGET_CYCLE is None:
        raise ValueError("PDM_TARGET_MACHINE_CYCLE is not configured.")
    prediction, bad_probability = score_cycle(artifact, int(TARGET_CYCLE))
    print(f"Product quality          : {'BAD' if prediction == 1 else 'GOOD'}")
    print(f"Bad probability          : {bad_probability:.6f}")
    print("Validation               : EXTERNAL_VALIDATION_REQUIRED")


if __name__ == "__main__":
    main()
