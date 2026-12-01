"""Produktqualität: Validierungsbericht und Vergleichsbewertung (Schattenmodell) je Zyklus."""
from __future__ import annotations

import hashlib
import json
import logging
import os
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import psycopg
from fastapi import APIRouter, HTTPException

from dashboard_api.quality_features import CURVES, predict_supervision

ROOT = Path(__file__).resolve().parents[1]
QUALITY = ROOT / "quality_model"
router = APIRouter()
LOG = logging.getLogger(__name__)

def read_report(path: Path) -> dict:
    if not path.is_file():
        return {"status": "UNAVAILABLE", "gates": [], "limitations": ["Validation report has not been generated."]}
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
        if report.get("schema_version") != 1:
            raise ValueError("Unsupported validation report schema")
        return report
    except (ValueError, OSError):
        LOG.exception("Cannot read model validation evidence")
        return {"status": "UNAVAILABLE", "gates": [], "limitations": ["Validation evidence is unreadable."]}


@router.get("/api/v1/quality/validation")
def quality_validation():
    return read_report(QUALITY / "validation_report.json")


@lru_cache(maxsize=2)
def _load_shadow(path: str, modified_ns: int, expected_hash: str):
    artifact_path = Path(path)
    if hashlib.sha256(artifact_path.read_bytes()).hexdigest() != expected_hash:
        raise ValueError("Quality artifact does not match its validation report")
    return joblib.load(artifact_path)


def shadow_artifact():
    path = QUALITY / "quality_supervision_shadow.joblib"
    report = quality_validation()
    if not path.is_file() or not report.get("artifact_sha256"):
        raise ValueError("Quality supervision artifact unavailable")
    return _load_shadow(str(path), path.stat().st_mtime_ns, report["artifact_sha256"])


@router.get("/api/v1/machines/{machine_id}/cycles/{machine_cycle}/quality-supervision")
def quality_supervision(machine_id: str, machine_cycle: int):
    """Never replace confirmed quality labels or existing production predictions."""
    try:
        artifact = shadow_artifact()
    except (ValueError, OSError):
        return {"status": "UNAVAILABLE", "reason": "Validated shadow artifact is unavailable."}
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise HTTPException(503, "Production database unavailable")
    with psycopg.connect(database_url, connect_timeout=5) as connection, connection.cursor() as cursor:
        cursor.execute("""SELECT cycle_uid, heater_zone_5_setpoint_degc, data_quality_status,
                                 data_scope, node_mapping_version
                          FROM pdm_cycle_results WHERE machine_id=%s AND machine_cycle=%s
                          ORDER BY processed_at DESC LIMIT 1""", (machine_id, machine_cycle))
        row = cursor.fetchone()
        if row is None:
            raise HTTPException(404, "Cycle not found")
        cycle_uid, melt, quality_status, scope, mapping = row
        if quality_status != "READY" or melt is None or scope is not None or mapping != "current":
            return {"status": "NOT_ELIGIBLE", "reason": "Requires a complete current production cycle."}
        cursor.execute("""SELECT sample_time, sensor_values FROM pdm_cycle_raw_samples
                          WHERE cycle_uid=%s ORDER BY sample_time""", (cycle_uid,))
        samples = cursor.fetchall()
    try:
        if len(samples) < 40:
            raise ValueError("Insufficient complete cycle samples")
        curves = pd.DataFrame([{name: (values or {}).get(name) for name in CURVES}
                               for _, values in samples], index=pd.to_datetime([time for time, _ in samples], utc=True))
        curves = curves.apply(pd.to_numeric, errors="raise")
        if not np.isfinite(curves.to_numpy()).all() or curves.index.duplicated().any():
            raise ValueError("Incomplete or duplicate cycle samples")
        gaps = np.diff(curves.index.asi8) / 1e9
        if (gaps > .15).any():
            raise ValueError("Acquisition gaps exceed 150 ms")
        curves = curves.resample("50ms", origin="start").mean().interpolate(method="time", limit=2)
        result = predict_supervision(artifact, curves, float(melt))
        return {"machine_cycle": machine_cycle, **result}
    except (ValueError, KeyError, TypeError) as error:
        return {"status": "NOT_ELIGIBLE", "reason": str(error)}
