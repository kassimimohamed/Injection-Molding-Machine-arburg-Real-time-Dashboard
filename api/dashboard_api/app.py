"""FastAPI orchestration service for completed Arburg machine cycles."""

from __future__ import annotations

import contextlib
import contextvars
from typing import Literal
import csv
import hashlib
import io
import logging
import os
import re
import runpy
import threading
import time
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import psycopg
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from influxdb_client import InfluxDBClient
from dashboard_api.rag_service import (
    answer_general_machine_question,
    _expand_retrieval_intent,
)
from rag_machine_docs.build_grounded_context import warm_query_embedder
from dashboard_api.kpi_calculations import (
    calculate_summary_metrics,
    overlap_hours,
    production_window_state_hours,
)
from dashboard_api.maintenance import router as maintenance_router
from dashboard_api.data_export import router as data_export_router
from dashboard_api.energy import router as energy_router
from dashboard_api.quality_validation import router as quality_validation_router
from dashboard_api.quality_diagnostics import (
    curve_profiles,
    compare_curves,
    good_reference_curves,
    historical_cycle,
    recipe_key,
)
from dashboard_api.auth import ensure_auth_schema, router as auth_router, session_user
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

load_dotenv(ROOT / ".env")

DATABASE_URL = os.getenv("DATABASE_URL")
API_KEY = os.getenv("PDM_API_KEY")
CURRENT_MODEL_VERSION = "candidate15_final_29features_lof_ensemble"
INFLUXDB_URL = os.getenv("INFLUXDB_URL", "http://host.docker.internal:8086")
INFLUXDB_ORG = os.getenv("INFLUXDB_ORG", "pdm")
INFLUXDB_BUCKET = os.getenv(
    "PDM_MODEL_INFLUX_BUCKET",
    os.getenv("INFLUXDB_BUCKET_EXPERT", "arburg_expert"),
)
INFLUXDB_MEASUREMENT = os.getenv("INFLUXDB_MEASUREMENT", "arburg_machine_data")
INFLUXDB_TOKEN = os.getenv("INFLUXDB_TOKEN", "")
INFLUXDB_EVENT_MEASUREMENT = os.getenv(
    "INFLUXDB_EVENT_MEASUREMENT", "arburg_machine_events"
)
ALARM_STALE_AFTER_SECONDS = int(os.getenv("ALARM_STALE_AFTER_SECONDS", "120"))
RECIPE_TIME_REFERENCE_PATH = ROOT / "dashboard_api" / "data" / "recipe_cycle_time_references.csv"
TMELT_REFERENCE_LEVELS = (210.0, 235.0, 260.0)


def _load_recipe_time_references() -> dict[tuple[float, ...], float]:
    references: dict[tuple[float, ...], float] = {}
    with RECIPE_TIME_REFERENCE_PATH.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            key = (
                float(row["t_melt_degc"]),
                float(row["holding_pressure_time_s"]),
                float(row["residual_cooling_time_s"]),
                float(row["holding_pressure_bar"]),
                float(row["injection_flow_cm3_per_s"]),
                float(row["cooling_temperature_degc"]),
            )
            references[key] = float(row["reference_cycle_time_s"])
    return references


RECIPE_TIME_REFERENCES = _load_recipe_time_references()


def _recipe_key(values: tuple) -> tuple[float, ...] | None:
    if any(value is None for value in values):
        return None
    melt, holding_time, cooling_time, pressure, flow, cooling_temp = values
    melt_level = min(TMELT_REFERENCE_LEVELS, key=lambda level: abs(level - float(melt)))
    return tuple(round(float(value), 3) for value in (
        melt_level, holding_time, cooling_time, pressure, flow, cooling_temp,
    ))


def _provisional_recipe_references(cycles: list[tuple]) -> dict[tuple[float, ...], float]:
    references: dict[tuple[float, ...], float] = {}
    for row in cycles:
        _, melt, holding_time, cooling_time, pressure, flow, cooling_temp, actual, _ = row
        key = _recipe_key((melt, holding_time, cooling_time, pressure, flow, cooling_temp))
        if key is None or actual is None or float(actual) <= 0:
            continue
        references[key] = min(references.get(key, float("inf")), float(actual))
    return references


def _recipe_performance(
    cycles: list[tuple],
    provisional_references: dict[tuple[float, ...], float],
) -> dict[str, float | int | None]:
    reference_seconds = 0.0
    actual_seconds = 0.0
    matched = 0
    evaluated = 0
    good = 0
    bad = 0
    frozen_matches = 0
    provisional_matches = 0
    for row in cycles:
        _, melt, holding_time, cooling_time, pressure, flow, cooling_temp, actual, quality = row
        values = (melt, holding_time, cooling_time, pressure, flow, cooling_temp, actual)
        if any(value is None for value in values) or float(actual) <= 0:
            continue
        key = _recipe_key((melt, holding_time, cooling_time, pressure, flow, cooling_temp))
        if key is None:
            continue
        reference = RECIPE_TIME_REFERENCES.get(key)
        if reference is not None:
            frozen_matches += 1
        else:
            reference = provisional_references.get(key)
            provisional_matches += int(reference is not None)
        if reference is None:
            continue
        matched += 1
        reference_seconds += reference
        actual_seconds += float(actual)
        if quality in (0, 1):
            evaluated += 1
            good += int(quality == 0)
            bad += int(quality == 1)

    performance = (
        min(100.0, 100.0 * reference_seconds / actual_seconds)
        if matched and actual_seconds > 0 else None
    )
    quality_percent = 100.0 * good / evaluated if evaluated else None
    return {
        "matched": matched,
        "evaluated": evaluated,
        "good": good,
        "bad": bad,
        "frozen_matches": frozen_matches,
        "provisional_matches": provisional_matches,
        "performance_percent": performance,
        "quality_percent": quality_percent,
    }

RAW_CURVE_FIELDS = [
    "einspritzdruck_ist_bar",
    "schneckenvolumen_ist_cm3",
    "auswerferweg_ist_mm",
    "einspritzstrom_ist_cm3_per_s",
    "werkzeuggeschwindigkeit_ist_mm_per_s",
    "auswerfergeschwindigkeit_ist_mm_per_s",
    "werkzeugkraft_ist_kn",
    "werkzeugweg_ist_mm",
    "druckmesssystem_3_ist_bar",
    "temperaturmesssystem_5_ist_degc",
]


def _merge_non_null_sensor_values(
    samples_by_time: dict,
    sample_time,
    sensor_values: dict[str, float | None],
) -> None:
    """Merge one chart row without erasing values from another chart."""
    merged = samples_by_time.setdefault(sample_time, {})
    for field, value in sensor_values.items():
        if value is not None:
            merged[field] = value


PIPELINE_SCRIPTS = [
    ROOT / "final_model_candidate15" / "steps" / "step_01_extract_completed_cycles.py",
    ROOT / "final_model_candidate15" / "steps" / "step_02_validate_prepare_cycle.py",
    ROOT / "final_model_candidate15" / "steps" / "step_03_build_frozen_features.py",
    ROOT / "final_model_candidate15" / "steps" / "step_04_score_frozen_models.py",
    ROOT / "final_model_candidate15" / "steps" / "step_05_store_postgresql.py",
]

PRODUCT_QUALITY_SCRIPT = (
    ROOT / "final_model_candidate15" / "steps" / "step_06_score_product_quality.py"
)


PIPELINE_LOCK = threading.Lock()
AUTOMATIC_MONITOR_STOP = threading.Event()
LOGGER = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Arburg PdM Cycle Processing API",
    version="0.2.0",
    description=(
        "Processes completed Arburg cycles with the preserved "
        "Candidate 15 anomaly-detection pipeline."
    ),
)

app.include_router(maintenance_router)
app.include_router(data_export_router)
app.include_router(energy_router)
app.include_router(quality_validation_router)
app.include_router(auth_router)


def _required_dashboard_tab(path: str) -> str | None:
    if path.startswith("/api/maintenance") or "/maintenance" in path:
        return "maintenance"
    if path.startswith("/api/v1/energy"):
        return "energy"
    if path.startswith("/api/v1/data-export"):
        return "data"
    if "quality" in path:
        return "quality"
    if "diagnosis" in path or "machine-assistant" in path or path.endswith("/explain") or path.startswith("/api/t2spe"):
        return "diagnosis"
    if path.startswith("/api/v1/dashboard/kpis") or "downtime" in path:
        return "kpis"
    if "notifications" in path:
        return "alerts"
    if path.startswith("/api/"):
        return "health"
    return None


@app.middleware("http")
async def dashboard_authentication(request: Request, call_next):
    path = request.url.path
    public = path in {"/", "/health", "/api/health", "/api/mode", "/api/v1/auth/login", "/openapi.json", "/docs", "/docs/oauth2-redirect"}
    collector_request = path in {"/api/v1/cycles/process", "/api/cycles/process"}
    if collector_request:
        try:
            _authorize(request.headers.get("x-api-key"))     # nur aktiv, wenn PDM_API_KEY gesetzt ist
        except HTTPException as error:
            return JSONResponse({"detail": error.detail}, status_code=error.status_code)
        return await call_next(request)
    # Prüfergebnis von einer Prüfstation (Demo: Simulator) – nur mit gesetztem und gültigem API-Schlüssel, sonst Anmeldung
    if (request.method == "POST" and path.endswith("/quality-label") and API_KEY
            and request.headers.get("x-api-key") == API_KEY):
        return await call_next(request)
    if public:
        return await call_next(request)
    if not path.startswith("/api/"):
        return await call_next(request)
    try:
        user = session_user(request.cookies.get("pdm_session"))
    except Exception:
        LOGGER.exception("Authentication database lookup failed")
        return JSONResponse({"detail": "Authentication service unavailable."}, status_code=503)
    if not user:
        return JSONResponse({"detail": "Authentication required."}, status_code=401)
    request.state.user = user
    _SESSION_AUTHENTICATED.set(True)          # angemeldete Oberfläche braucht keinen API-Schlüssel
    required_tab = _required_dashboard_tab(path)
    if user["role"] != "admin" and required_tab and required_tab not in user["allowed_tabs"]:
        return JSONResponse({"detail": "Access to this dashboard area is not permitted."}, status_code=403)
    machine_id = request.query_params.get("machine_id")
    match = re.search(r"/machines/([^/]+)", path)
    machine_id = machine_id or (match.group(1) if match else None)
    if user["role"] != "admin" and machine_id and machine_id not in user["allowed_machines"]:
        return JSONResponse({"detail": "Access to this machine is not permitted."}, status_code=403)
    return await call_next(request)


def _latest_influx_machine_cycle() -> int | None:
    """Return the current machine counter written to InfluxDB."""
    if not INFLUXDB_TOKEN:
        return None
    flux = f'''from(bucket: "{INFLUXDB_BUCKET}")
      |> range(start: -2d)
      |> filter(fn: (r) => r._measurement == "{INFLUXDB_MEASUREMENT}")
      |> filter(fn: (r) => r._field == "Zyklenzaehler_Maschine")
      |> last()'''
    with InfluxDBClient(
        url=INFLUXDB_URL,
        token=INFLUXDB_TOKEN,
        org=INFLUXDB_ORG,
        timeout=30_000,
    ) as client:
        tables = client.query_api().query(flux)
    values = [
        record.get_value()
        for table in tables
        for record in table.records
        if record.get_value() is not None
    ]
    return int(float(values[-1])) if values else None


def _recent_influx_messgrafik_cycles() -> list[int]:
    """Return cycle IDs that actually have Messgrafik rows in the live window."""
    if not INFLUXDB_TOKEN:
        return []
    flux = f'''from(bucket: "{INFLUXDB_BUCKET}")
      |> range(start: -24h)
      |> filter(fn: (r) => r._measurement == "{INFLUXDB_MEASUREMENT}")
      |> filter(fn: (r) => r._field == "Zyklenzaehler_Maschine")
      |> filter(fn: (r) => exists r.chart)
      |> keep(columns: ["_value"])
      |> distinct(column: "_value")'''
    with InfluxDBClient(
        url=INFLUXDB_URL,
        token=INFLUXDB_TOKEN,
        org=INFLUXDB_ORG,
        timeout=30_000,
    ) as client:
        tables = client.query_api().query(flux)
    return sorted({
        int(float(record.get_value()))
        for table in tables
        for record in table.records
        if record.get_value() is not None
    })

def _count_influx_completed_cycles(
    start: str | None = None,
    end: str | None = None,
) -> int:
    """Count distinct machine cycle counters recorded in InfluxDB."""

    if not INFLUXDB_TOKEN:
        return 0

    range_parts = []

    if start:
        range_parts.append(f'start: time(v: "{start}T00:00:00Z")')
    else:
        range_parts.append("start: -365d")

    if end:
        range_parts.append(f'stop: time(v: "{end}T23:59:59Z")')

    flux_range = ", ".join(range_parts)

    flux = f'''
from(bucket: "{INFLUXDB_BUCKET}")
    |> range({flux_range})
    |> filter(fn: (r) => r._measurement == "{INFLUXDB_MEASUREMENT}")
    |> filter(fn: (r) => r._field == "Zyklenzaehler_Maschine")
    |> keep(columns: ["_value"])
    |> distinct(column: "_value")
    |> count(column: "_value")
'''

    with InfluxDBClient(
        url=INFLUXDB_URL,
        token=INFLUXDB_TOKEN,
        org=INFLUXDB_ORG,
        timeout=30_000,
    ) as client:
        tables = client.query_api().query(flux)

    values = [
        record.get_value()
        for table in tables
        for record in table.records
        if record.get_value() is not None
    ]

    return int(values[-1]) if values else 0

def _get_influx_cycle_operating_time_h(
    start: str | None = None,
    end: str | None = None,
) -> float | None:
    """
    Calculate cycle-related operating time from InfluxDB.

    Operating time is defined as time where:
        influx_betriebsart_maschine != 1

    This function is used for the live/current part of the KPI.
    """

    if not INFLUXDB_TOKEN:
        return None

    range_parts = []

    if start:
        # Accept either:
        # 2026-08-30
        # or a complete ISO timestamp.
        if "T" in start:
            range_parts.append(
                f'start: time(v: "{start}")'
            )
        else:
            range_parts.append(
                f'start: time(v: "{start}T00:00:00Z")'
            )
    else:
        range_parts.append("start: -365d")

    if end:
        if "T" in end:
            range_parts.append(
                f'stop: time(v: "{end}")'
            )
        else:
            range_parts.append(
                f'stop: time(v: "{end}T23:59:59Z")'
            )

    flux_range = ", ".join(range_parts)

    flux = f'''
from(bucket: "{INFLUXDB_BUCKET}")
    |> range({flux_range})
    |> filter(fn: (r) =>
        r._measurement == "{INFLUXDB_MEASUREMENT}"
    )
    |> filter(fn: (r) =>
        r._field == "influx_betriebsart_maschine"
    )
    |> sort(columns: ["_time"])
    |> elapsed(unit: 1ms)
    |> filter(fn: (r) => r._value != 1)
    |> sum(column: "elapsed")
'''

    try:
        with InfluxDBClient(
            url=INFLUXDB_URL,
            token=INFLUXDB_TOKEN,
            org=INFLUXDB_ORG,
            timeout=30_000,
        ) as client:
            tables = client.query_api().query(flux)

    except Exception as error:
        print(
            "Cycle operating time Influx query failed:",
            error,
        )
        return None

    elapsed_milliseconds = [
        record.values.get("elapsed")
        for table in tables
        for record in table.records
        if record.values.get("elapsed") is not None
    ]

    if not elapsed_milliseconds:
        return None

    return float(sum(elapsed_milliseconds)) / 3_600_000.0


def _get_influx_daily_state_hours(
    start: datetime | None,
    end: datetime | None,
) -> dict[str, dict[str, float]]:
    """Return state hours bounded by observed mode-3 production activity."""
    if not INFLUXDB_TOKEN or start is None or end is None:
        return {}

    flux = f'''
from(bucket: "{INFLUXDB_BUCKET}")
    |> range(start: time(v: "{start.isoformat()}"), stop: time(v: "{end.isoformat()}"))
    |> filter(fn: (r) => r._measurement == "{INFLUXDB_MEASUREMENT}")
    |> filter(fn: (r) => r._field == "influx_betriebsart_maschine")
    |> aggregateWindow(every: 5s, fn: last, createEmpty: false)
    |> sort(columns: ["_time"])
    |> keep(columns: ["_time", "_value"])
'''
    try:
        with InfluxDBClient(
            url=INFLUXDB_URL,
            token=INFLUXDB_TOKEN,
            org=INFLUXDB_ORG,
            timeout=30_000,
        ) as client:
            tables = client.query_api().query(flux)
    except Exception as error:
        print("Machine state KPI query failed:", error)
        return {}

    samples_by_day: dict[str, list[tuple[datetime, float]]] = {}
    for table in tables:
        for record in table.records:
            timestamp = record.get_time()
            value = record.get_value()
            if timestamp is None or value is None:
                continue
            day = timestamp.astimezone(timezone.utc).date().isoformat()
            samples_by_day.setdefault(day, []).append((timestamp, float(value)))

    daily: dict[str, dict[str, float]] = {}
    for day, samples in samples_by_day.items():
        idle_h, operating_h = production_window_state_hours(samples)
        daily[day] = {"idle": idle_h, "operating": operating_h}
    return daily

def _latest_stored_machine_cycle(machine_id: str) -> int | None:
    query = """SELECT MAX(machine_cycle) FROM pdm_cycle_results
        WHERE machine_id=%s AND model_version=%s
          AND node_mapping_version='current' AND data_scope IS NULL"""
    with _database_connection() as connection, connection.cursor() as cursor:
        cursor.execute(query, (machine_id, CURRENT_MODEL_VERSION))
        row = cursor.fetchone()
    return int(row[0]) if row and row[0] is not None else None


def _automatic_cycle_monitor() -> None:
    """Process counters below the current one; the current counter remains active."""
    while not AUTOMATIC_MONITOR_STOP.wait(30):
        try:
            current = _latest_influx_machine_cycle()
            if current is None:
                continue
            completed_cycles = [
                cycle
                for cycle in _recent_influx_messgrafik_cycles()
                if cycle < current
            ]
            for completed_cycle in completed_cycles:
                if _cycle_result("arburg_01", completed_cycle) is not None:
                    continue
                if not PIPELINE_LOCK.acquire(blocking=False):
                    break
                try:
                    _run_pipeline("arburg_01", completed_cycle)
                    LOGGER.info("Automatically processed machine cycle %s", completed_cycle)
                except Exception as error:
                    # Missing historical counters are expected; retrying is harmless.
                    LOGGER.warning(
                        "Automatic processing skipped machine cycle %s: %s",
                        completed_cycle,
                        error,
                    )
                finally:
                    PIPELINE_LOCK.release()
        except Exception as error:
            LOGGER.warning("Automatic cycle monitor failed: %s", error)


@app.on_event("startup")
def start_automatic_cycle_monitor() -> None:
    ensure_auth_schema()
    embedding_status = warm_query_embedder()
    logging.getLogger("uvicorn.error").info(
        "RAG embedding warmup: %.3fs cache=%s cached_before=%s download_detected=%s",
        embedding_status["elapsed_seconds"],
        embedding_status["cache_dir"],
        embedding_status["cache_available_before"],
        embedding_status["download_detected"],
    )
    AUTOMATIC_MONITOR_STOP.clear()
    threading.Thread(
        target=_automatic_cycle_monitor,
        name="influx-cycle-monitor",
        daemon=True,
    ).start()


@app.on_event("shutdown")
def stop_automatic_cycle_monitor() -> None:
    AUTOMATIC_MONITOR_STOP.set()


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5173",
        "http://localhost:5173",
        "http://127.0.0.1:8080",
        "http://localhost:8080",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------

class CycleCompletedRequest(BaseModel):
    completed_machine_cycle: int = Field(ge=0)
    completion_evidence: str | None = Field(default=None, max_length=64)

    machine_id: str = Field(
        default="arburg_01",
        min_length=1,
        max_length=64,
    )


class ManualQualityLabelRequest(BaseModel):
    quality_label: int = Field(ge=0, le=1)
    source: Literal["manual_dashboard_entry", "demo_simulation"] = "manual_dashboard_entry"


class ManualQuestionRequest(BaseModel):
    question: str = Field(min_length=5, max_length=500)
    machine_id: str = Field(default="arburg_01", min_length=1, max_length=64)
    top_k: int = Field(default=5, ge=1, le=8)


class DiagnosticChatMessage(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(min_length=1, max_length=12000)




class MachineAssistantRequest(BaseModel):
    machine_id: str = Field(default="arburg_01", min_length=1, max_length=64)
    question: str = Field(min_length=2, max_length=1000)
    history: list[DiagnosticChatMessage] = Field(default_factory=list, max_length=12)
    top_k: int = Field(default=5, ge=1, le=8)


def _bounded_chat_history(
    history: list[DiagnosticChatMessage],
    *,
    max_messages: int = 8,
    max_characters: int = 12000,
    max_characters_per_message: int = 6000,
) -> str:
    """Keep recent conversational context within a fixed prompt budget."""
    retained: list[str] = []
    remaining = max_characters
    for item in reversed(history[-max_messages:]):
        prefix = f"{item.role}: "
        available = min(max_characters_per_message, remaining - len(prefix))
        if available <= 0:
            break
        retained.append(prefix + item.content[:available])
        remaining -= len(retained[-1]) + 1
    return "\n".join(reversed(retained))


def _intent_needs_cycle_context(message: str, resolved_intent: dict) -> bool:
    """Include Candidate15 evidence only for explicitly cycle/model-related intent."""
    standalone = str(resolved_intent.get("standalone_intent", ""))
    text = f"{message} {standalone}".lower()
    markers = (
        "cycle", "zyklus", "anomal", "candidate15", "candidate 15",
        "model result", "model results", "modellergebnis", "anomaly score",
        "anomaliescore", "latest anomaly", "current cycle", "this cycle",
        "selected cycle", "model driver", "model contribution",
    )
    return any(marker in text for marker in markers)


def _message_is_context_dependent(message: str) -> bool:
    """Identify short follow-ups that need the immediately preceding exchange."""
    text = " ".join(message.lower().split()).rstrip("?.!")
    exact_followups = (
        "what should i check", "what should i check first", "what next",
        "what should i do next", "was soll ich zuerst prüfen",
        "was soll ich zuerst pruefen", "was jetzt", "und jetzt",
    )
    reference_markers = (
        "is that", "is this", "what about it", "that parameter",
        "this parameter", "this pressure", "dieser parameter",
        "diese komponente", "dieser druck", "ist das normal",
    )
    return text in exact_followups or any(marker in text for marker in reference_markers)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_SESSION_AUTHENTICATED: contextvars.ContextVar[bool] = contextvars.ContextVar("pdm_session_authenticated", default=False)


def _authorize(value: str | None) -> None:
    """Validate optional API key (not required for requests with a valid dashboard login)."""

    if API_KEY and value != API_KEY and not _SESSION_AUTHENTICATED.get():
        raise HTTPException(
            status_code=401,
            detail="Invalid API key.",
        )


def _database_connection():
    """Create PostgreSQL connection."""

    if not DATABASE_URL:
        raise HTTPException(
            status_code=503,
            detail="DATABASE_URL is not configured.",
        )

    return psycopg.connect(
        DATABASE_URL,
        connect_timeout=5,
    )


_CURRENT_EVENT_TYPES = {"machine_messages", "standstill_alarm"}
_EVENT_TEXT_PATTERN = re.compile(r"Text:(.*)\)$")


def _event_payload_entries(value) -> list[tuple[str | None, str]]:
    """Extract message code/text pairs from one stored OPC UA JSON payload."""
    try:
        value = json.loads(value) if isinstance(value, str) else value
    except json.JSONDecodeError:
        return [(None, str(value))] if value else []

    if value in (None, "", [], {}):
        return []
    if isinstance(value, dict):
        code = value.get("code") or value.get("id")
        message = value.get("text") or value.get("message") or value.get("value")
        return [(str(code) if code is not None else None, str(message))] if message else []
    if isinstance(value, (list, tuple)):
        text_index = next(
            (index for index, item in enumerate(value) if "Text:" in str(item)),
            None,
        )
        if text_index is not None:
            raw_text = str(value[text_index])
            match = _EVENT_TEXT_PATTERN.search(raw_text)
            message = match.group(1).strip() if match else raw_text
            code = str(value[0]).strip() if value and value[0] is not None else None
            return [(code, message)]
        entries: list[tuple[str | None, str]] = []
        for item in value:
            entries.extend(_event_payload_entries(item))
        return entries
    return [(None, str(value))]


def _event_severity(event_type: str, message: str) -> str:
    text = message.casefold()
    if event_type == "standstill_alarm" or any(
        marker in text for marker in ("not-aus", "stoerung", "störung", "fehler", "alarm")
    ):
        return "critical"
    if event_type in {"machine_messages", "machine_messages_chronological", "alarm_protocol_last", "machine_message_line"}:
        return "warning"
    return "info"


def _event_category(event_type: str) -> str:
    if "maintenance" in event_type:
        return "Wartung"
    if event_type == "standstill_alarm":
        return "Stillstand"
    return "Maschinenmeldung"


def _machine_notifications(history_limit: int) -> dict:
    if not INFLUXDB_TOKEN:
        raise HTTPException(status_code=503, detail="INFLUXDB_TOKEN is not configured.")

    flux = f'''from(bucket: "{INFLUXDB_BUCKET}")
      |> range(start: -90d)
      |> filter(fn: (r) => r._measurement == "{INFLUXDB_EVENT_MEASUREMENT}")
      |> filter(fn: (r) => r._field == "payload_json")
      |> group()
      |> sort(columns: ["_time"], desc: true)
      |> limit(n: {max(history_limit * 8, 200)})'''
    heartbeat_flux = f'''from(bucket: "{INFLUXDB_BUCKET}")
      |> range(start: -1h)
      |> filter(fn: (r) => r._measurement == "{INFLUXDB_MEASUREMENT}")
      |> group()
      |> sort(columns: ["_time"], desc: true)
      |> limit(n: 1)'''
    try:
        with InfluxDBClient(
            url=INFLUXDB_URL,
            token=INFLUXDB_TOKEN,
            org=INFLUXDB_ORG,
            timeout=30_000,
        ) as client:
            tables = client.query_api().query(flux)
            heartbeat_tables = client.query_api().query(heartbeat_flux)
    except Exception as error:
        LOGGER.exception("InfluxDB machine-event query failed")
        raise HTTPException(status_code=503, detail="Machine events are unavailable.") from error

    records = [record for table in tables for record in table.records]
    newest_by_type = {}
    for record in records:
        event_type = str(record.values.get("event_type") or "unknown")
        newest_by_type.setdefault(event_type, record)

    now = datetime.now(timezone.utc)
    latest_current = [newest_by_type[key] for key in _CURRENT_EVENT_TYPES if key in newest_by_type]
    last_update = max((record.get_time() for record in latest_current), default=None)
    heartbeat_times = [
        record.get_time()
        for table in heartbeat_tables
        for record in table.records
        if record.get_time() is not None
    ]
    heartbeat = max(heartbeat_times, default=None)
    source_stale = (
        heartbeat is None
        or (now - heartbeat.astimezone(timezone.utc)).total_seconds() > ALARM_STALE_AFTER_SECONDS
    )

    def build_item(record, code: str | None, message: str, active: bool) -> dict:
        event_type = str(record.values.get("event_type") or "unknown")
        timestamp = record.get_time().astimezone(timezone.utc).isoformat()
        identity = f"{event_type}|{code}|{message}|{timestamp}"
        return {
            "id": hashlib.sha1(identity.encode("utf-8")).hexdigest()[:16],
            "code": code,
            "message": message,
            "severity": _event_severity(event_type, message),
            "category": _event_category(event_type),
            "event_type": event_type,
            "timestamp": timestamp,
            "node_id": record.values.get("node_id"),
            "active": active,
        }

    active_items = []
    if not source_stale:
        seen_active = set()
        for record in latest_current:
            event_type = str(record.values.get("event_type") or "unknown")
            for code, message in _event_payload_entries(record.get_value()):
                key = (code, message)
                if key not in seen_active:
                    seen_active.add(key)
                    active_items.append(build_item(record, code, message, True))

    history = []
    seen_history = set()
    for record in records:
        for code, message in _event_payload_entries(record.get_value()):
            event_type = str(record.values.get("event_type") or "unknown")
            key = (event_type, code, message, record.get_time())
            if key in seen_history:
                continue
            seen_history.add(key)
            history.append(build_item(record, code, message, False))
            if len(history) >= history_limit:
                break
        if len(history) >= history_limit:
            break

    counts = {
        severity: sum(item["severity"] == severity for item in active_items)
        for severity in ("critical", "warning", "info")
    }
    return {
        "active": active_items,
        "history": history,
        "counts": {"total": len(active_items), **counts},
        "source_stale": source_stale,
        "last_update": last_update.isoformat() if last_update else None,
        "refreshed_at": now.isoformat(),
    }


def _run_pipeline(
    machine_id: str,
    machine_cycle: int,
    allow_active_target: bool = False,
) -> str:
    """
    Execute Steps 2 -> 3 -> 4 for one completed machine cycle.
    """

    output = io.StringIO()

    old_cwd = Path.cwd()

    old_target = os.environ.get(
        "PDM_TARGET_MACHINE_CYCLE"
    )

    old_machine = os.environ.get(
        "PDM_MACHINE_ID"
    )
    old_allow_active = os.environ.get("PDM_ALLOW_ACTIVE_TARGET")

    try:

        os.chdir(ROOT)

        os.environ[
            "PDM_TARGET_MACHINE_CYCLE"
        ] = str(machine_cycle)

        os.environ[
            "PDM_MACHINE_ID"
        ] = machine_id
        os.environ["PDM_ALLOW_ACTIVE_TARGET"] = "1" if allow_active_target else "0"

        with (
            contextlib.redirect_stdout(output),
            contextlib.redirect_stderr(output),
        ):

            for script in PIPELINE_SCRIPTS:

                runpy.run_path(
                    str(script),
                    run_name="__main__",
                )

            try:
                runpy.run_path(
                    str(PRODUCT_QUALITY_SCRIPT),
                    run_name="__main__",
                )
            except Exception as error:
                LOGGER.warning(
                    "Product-quality scoring unavailable for cycle %s: %s",
                    machine_cycle,
                    error,
                )
                print(f"Product quality          : NOT_EVALUATED ({error})")


    finally:

        if old_target is None:
            os.environ.pop(
                "PDM_TARGET_MACHINE_CYCLE",
                None,
            )
        else:
            os.environ[
                "PDM_TARGET_MACHINE_CYCLE"
            ] = old_target

        if old_machine is None:
            os.environ.pop(
                "PDM_MACHINE_ID",
                None,
            )
        else:
            os.environ[
                "PDM_MACHINE_ID"
            ] = old_machine

        if old_allow_active is None:
            os.environ.pop("PDM_ALLOW_ACTIVE_TARGET", None)
        else:
            os.environ["PDM_ALLOW_ACTIVE_TARGET"] = old_allow_active

        os.chdir(old_cwd)

    return output.getvalue()


def _cycle_result(
    machine_id: str,
    machine_cycle: int,
):
    """
    Return latest stored result for a specific machine cycle.
    """

    query = """
        SELECT
            machine_id,
            machine_name,
            machine_type,

            machine_cycle,
            cycle_start,

            heater_zone_5_setpoint_degc,
            cooling_setpoint_degc,

            data_quality_status,
            data_quality_reason,

            sample_count,
            cycle_duration_s,
            median_sampling_interval_s,
            p95_sampling_interval_s,
            minimum_field_coverage_percent,

            recipe_context_ready,
            ready_for_anomaly_scoring,

            anomaly_score,
            anomaly_threshold,
            anomaly_margin_iqr,
            anomaly_probability,
            confidence_class,
            requires_review,
            detector_status,
            shadow_model,
            shadow_score,
            shadow_threshold,
            shadow_margin_iqr,
            shadow_status,
            shadow_anomaly_probability,
            regime_status,

            operational_status,

            quality_probability,
            predicted_quality,
            actual_quality_label,
            actual_quality_source,
            quality_status,
            quality_model_version,

            model_version,
            node_mapping_version,

            processed_at

        FROM pdm_cycle_results

        WHERE
            machine_id = %s
            AND machine_cycle = %s
            AND model_version = %s
            AND node_mapping_version = 'current'
            AND data_scope IS NULL

        ORDER BY cycle_start DESC

        LIMIT 1
    """

    with _database_connection() as connection:

        with connection.cursor() as cursor:

            cursor.execute(
                query,
                (
                    machine_id,
                    machine_cycle,
                    CURRENT_MODEL_VERSION,
                ),
            )

            row = cursor.fetchone()

            columns = (
                [
                    column.name
                    for column in cursor.description
                ]
                if cursor.description
                else []
            )

    return (
        dict(zip(columns, row))
        if row
        else None
    )


# ---------------------------------------------------------------------------
# Root
# ---------------------------------------------------------------------------

@app.get("/")
def root():

    return {
        "service":
            "Arburg PdM processing API",

        "purpose":
            "Connect Node-RED, Candidate 15, PostgreSQL and React dashboard.",

        "health":
            "/health",

        "documentation":
            "/docs",

        "machines":
            "/api/v1/machines",

        "dashboard_overview":
            "/api/v1/dashboard/overview",

        "latest_cycles":
            "/api/v1/cycles/latest",

        "latest_machine_health":
            "/api/v1/machines/arburg_01/health/latest",

        "machine_health_history":
            "/api/v1/machines/arburg_01/health/history",

        "cycle_features":
            "/api/v1/machines/arburg_01/cycles/{machine_cycle}/features",

        "cycle_sensor_samples":
            "/api/v1/machines/arburg_01/cycles/{machine_cycle}/samples",

        "process_cycle":
            "POST /api/v1/cycles/process",

        "dashboard":
            "http://127.0.0.1:8080",
    }


# ---------------------------------------------------------------------------
# Health endpoint
# ---------------------------------------------------------------------------

@app.get("/health")
def health():

    database = "unavailable"

    try:

        with _database_connection() as connection:

            result = connection.execute(
                "SELECT 1"
            ).fetchone()

            database = (
                "ok"
                if result and result[0] == 1
                else "error"
            )

    except Exception:
        database = "error"

    return {
        "service": "ok",

        "database": database,

        "pipeline_busy":
            PIPELINE_LOCK.locked(),

        "model":
            CURRENT_MODEL_VERSION,

        "input_mapping":
            "strict_contract_19_fields",
    }


# ---------------------------------------------------------------------------
# Machine fleet
# ---------------------------------------------------------------------------

@app.get("/api/v1/machines")
def machines():

    query = """
        SELECT
            machine_id,
            machine_name,
            machine_type,
            enabled

        FROM pdm_machines

        WHERE enabled

        ORDER BY machine_name
    """

    with _database_connection() as connection:

        with connection.cursor() as cursor:

            cursor.execute(query)

            columns = [
                column.name
                for column in cursor.description
            ]

            rows = [
                dict(zip(columns, row))
                for row in cursor.fetchall()
            ]

    return {
        "machines": rows
    }


@app.get("/api/v1/machines/{machine_id}/notifications")
def machine_notifications(
    machine_id: str,
    history_limit: int = Query(default=100, ge=1, le=500),
):
    """Return fresh active machine messages and the documented event history."""
    if machine_id != "arburg_01":
        return {
            "machine_id": machine_id,
            "active": [],
            "history": [],
            "counts": {"total": 0, "critical": 0, "warning": 0, "info": 0},
            "source_stale": True,
            "last_update": None,
            "refreshed_at": datetime.now(timezone.utc).isoformat(),
        }
    return {"machine_id": machine_id, **_machine_notifications(history_limit)}


@app.get("/api/v1/downtime/reasons")
def get_downtime_reasons():
    with _database_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT
                    id,
                    code,
                    label
                FROM pdm_downtime_reasons
                WHERE active = TRUE
                ORDER BY label
                """
            )

            rows = cursor.fetchall()

    return {
        "reasons": [
            {
                "id": row[0],
                "code": row[1],
                "label": row[2],
            }
            for row in rows
        ]
    }


@app.post("/api/v1/downtime/events")
def create_downtime_event(payload: dict):
    machine_id = payload.get("machine_id")
    start_time = payload.get("start_time")
    end_time = payload.get("end_time")
    reason_id = payload.get("reason_id")
    comment = payload.get("comment")

    if not machine_id:
        raise HTTPException(
            status_code=400,
            detail="machine_id is required",
        )

    if not start_time:
        raise HTTPException(
            status_code=400,
            detail="start_time is required",
        )

    if not end_time:
        raise HTTPException(
            status_code=400,
            detail="end_time is required",
        )

    if not reason_id:
        raise HTTPException(
            status_code=400,
            detail="reason_id is required",
        )

    with _database_connection() as connection:
        with connection.cursor() as cursor:

            cursor.execute(
                """
                SELECT 1
                FROM pdm_machines
                WHERE machine_id = %s
                  AND enabled
                """,
                (machine_id,),
            )

            if cursor.fetchone() is None:
                raise HTTPException(
                    status_code=404,
                    detail="Machine not found.",
                )

            cursor.execute(
                """
                SELECT 1
                FROM pdm_downtime_reasons
                WHERE id = %s
                  AND active = TRUE
                """,
                (reason_id,),
            )

            if cursor.fetchone() is None:
                raise HTTPException(
                    status_code=400,
                    detail="Invalid downtime reason.",
                )

            cursor.execute(
                """
                INSERT INTO pdm_downtime_events (
                    machine_id,
                    start_time,
                    end_time,
                    reason_id,
                    comment
                )
                VALUES (
                    %s,
                    %s::timestamptz,
                    %s::timestamptz,
                    %s,
                    %s
                )
                RETURNING id
                """,
                (
                    machine_id,
                    start_time,
                    end_time,
                    reason_id,
                    comment,
                ),
            )

            event_id = cursor.fetchone()[0]

        connection.commit()

    return {
        "status": "created",
        "event_id": event_id,
    }

# ---------------------------------------------------------------------------
# Downtime
# ---------------------------------------------------------------------------

@app.get("/api/v1/downtime/events")
def get_downtime_events(
    machine_id: str,
    start: str | None = None,
    end: str | None = None,
):
    conditions = [
        "e.machine_id = %s"
    ]

    params = [
        machine_id
    ]

    if start:
        conditions.append(
            "e.end_time >= %s::timestamptz"
        )
        params.append(start)

    if end:
        conditions.append(
            "e.start_time < (%s::date + interval '1 day')"
        )
        params.append(end)

    where_clause = " AND ".join(conditions)

    query = f"""
        SELECT
            e.id,
            e.start_time,
            e.end_time,
            EXTRACT(
                EPOCH FROM (
                    e.end_time - e.start_time
                )
            ) / 3600.0 AS duration_h,
            r.id,
            r.code,
            r.label,
            e.comment
        FROM pdm_downtime_events e
        JOIN pdm_downtime_reasons r
          ON r.id = e.reason_id
        WHERE {where_clause}
        ORDER BY e.start_time DESC
    """

    with _database_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                query,
                params,
            )

            rows = cursor.fetchall()

    return {
        "events": [
            {
                "id": row[0],
                "start_time": row[1],
                "end_time": row[2],
                "duration_h": float(row[3]),
                "reason_id": row[4],
                "reason_code": row[5],
                "reason_label": row[6],
                "comment": row[7],
            }
            for row in rows
        ]
    }
# ---------------------------------------------------------------------------
# Dashboard overview
# ---------------------------------------------------------------------------

@app.get("/api/v1/dashboard/overview")
def dashboard_overview(
    machine_id: str = Query(
        default="arburg_01",
        min_length=1,
        max_length=64,
    ),
    limit: int = Query(
        default=2000,
        ge=1,
        le=5000,
    ),
):

    machine_query = """
        SELECT
            machine_id,
            machine_name,
            machine_type

        FROM pdm_machines

        WHERE
            machine_id = %s
            AND enabled
    """


    cycles_query = """
        WITH validated_cutoff AS (
            SELECT MAX(cycle_start) AS last_validated_at
            FROM pdm_cycle_results
            WHERE machine_id = %s
              AND model_version = %s
              AND node_mapping_version = 'historical_artifact'
              AND data_scope IN ('development', 'prospective')
        )
        SELECT
            machine_cycle,
            cycle_start,

            heater_zone_5_setpoint_degc,
            cooling_setpoint_degc,

            data_quality_status,
            data_quality_reason,

            sample_count,
            cycle_duration_s,
            median_sampling_interval_s,
            p95_sampling_interval_s,
            minimum_field_coverage_percent,

            recipe_context_ready,
            ready_for_anomaly_scoring,

            anomaly_score,
            anomaly_threshold,
            anomaly_margin_iqr,
            anomaly_probability,
            confidence_class,
            requires_review,
            detector_status,
            shadow_model,
            shadow_score,
            shadow_threshold,
            shadow_margin_iqr,
            shadow_status,
            shadow_anomaly_probability,
            regime_status,

            operational_status,

            quality_probability,
            predicted_quality,
            actual_quality_label,
            actual_quality_source,
            quality_status,
            quality_model_version,


            model_version,
            node_mapping_version

        FROM pdm_cycle_results, validated_cutoff

        WHERE machine_id = %s AND model_version = %s
          AND (
              (
                  node_mapping_version = 'historical_artifact'
                  AND data_scope IN ('development', 'prospective')
              )
              OR
              (
                  node_mapping_version = 'current'
                  AND data_scope IS NULL
                  AND cycle_start > COALESCE(
                      validated_cutoff.last_validated_at,
                      '-infinity'::timestamptz
                  )
              )
          )

        ORDER BY cycle_start DESC

        LIMIT %s
    """

    with _database_connection() as connection:

        with connection.cursor() as cursor:

            # ---------------------------------------------------------------
            # Machine metadata
            # ---------------------------------------------------------------

            cursor.execute(
                machine_query,
                (machine_id,),
            )

            machine_row = cursor.fetchone()

            if machine_row is None:

                raise HTTPException(
                    status_code=404,
                    detail="Machine not found.",
                )

            machine_columns = [
                column.name
                for column in cursor.description
            ]

            machine = dict(
                zip(
                    machine_columns,
                    machine_row,
                )
            )


            # ---------------------------------------------------------------
            # Cycle results
            # ---------------------------------------------------------------

            cursor.execute(
                cycles_query,
                (
                    machine_id,
                    CURRENT_MODEL_VERSION,
                    machine_id,
                    CURRENT_MODEL_VERSION,
                    limit,
                ),
            )

            cycle_columns = [
                column.name
                for column in cursor.description
            ]

            cycles = [
                dict(
                    zip(
                        cycle_columns,
                        row,
                    )
                )
                for row in cursor.fetchall()
            ]

    # PostgreSQL returned newest -> oldest.
    # React chart should receive oldest -> newest.

    cycles.reverse()


    latest = (
        cycles[-1]
        if cycles
        else None
    )


    # -----------------------------------------------------------------------
    # Summary counters
    # -----------------------------------------------------------------------

    anomaly_count = sum(
        row["detector_status"] == "ANOMALY"
        for row in cycles
    )


    normal_count = sum(
        row["detector_status"] == "NORMAL"
        for row in cycles
    )


    not_evaluated_count = sum(
        row["detector_status"] == "NOT_EVALUATED"
        for row in cycles
    )


    ready_count = sum(
        row["data_quality_status"] == "READY"
        for row in cycles
    )


    rejected_count = sum(
        row["data_quality_status"] == "REJECTED"
        for row in cycles
    )


    ready_for_scoring_count = sum(
        bool(row["ready_for_anomaly_scoring"])
        for row in cycles
    )


    return {

        "machine": machine,

        "health_data_source": "automatic_live_pipeline",

        "live_input_mapping_status": "current",

        "latest": latest,

        "live_latest": latest,

        "summary": {

            "cycles_in_view":
                len(cycles),

            "anomaly_count":
                anomaly_count,

            "normal_count":
                normal_count,

            "not_evaluated_count":
                not_evaluated_count,

            "data_quality_ready_count":
                ready_count,

            "data_quality_rejected_count":
                rejected_count,

            "ready_for_anomaly_scoring_count":
                ready_for_scoring_count,

            "quality_model_status":
                (
                    latest["quality_status"]
                    if latest
                    else "NOT_EVALUATED"
                ),
        },

        "cycles": cycles,
    }

@app.get("/api/v1/dashboard/kpis")
def dashboard_kpis(
    machine_id: str,
    start: str | None = Query(default=None),
    end: str | None = Query(default=None),
):
    """
    Production KPI overview.

    Population:
    1. validated historical Candidate 15 cycles
    2. current live-pipeline cycles after the validated historical cutoff

    Cycle operating time:
    - historical contribution:
        stored cycle_duration_s
    - live contribution:
        InfluxDB time with influx_betriebsart_maschine != 1
    """

    # ------------------------------------------------------------------
    # Optional selected period
    # ------------------------------------------------------------------

    def period_bound(value: str | None, *, end_bound: bool) -> datetime | None:
        if not value:
            return None
        if "T" not in value:
            parsed = datetime.fromisoformat(value).replace(tzinfo=timezone.utc)
            return parsed + timedelta(days=1) if end_bound else parsed
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed

    selected_start = period_bound(start, end_bound=False)
    selected_end = period_bound(end, end_bound=True)
    if selected_start and selected_end and selected_end <= selected_start:
        raise HTTPException(status_code=422, detail="KPI period end must be after start.")

    date_conditions = []
    date_params: list[object] = []

    if selected_start:
        date_conditions.append(
            "cycle_start >= %s"
        )
        date_params.append(selected_start)

    if selected_end:
        date_conditions.append(
            "cycle_start < %s"
        )
        date_params.append(selected_end)

    date_predicate = ""

    if date_conditions:
        date_predicate = (
            " AND "
            + " AND ".join(date_conditions)
        )

    # ------------------------------------------------------------------
    # Same historical + live population as Machine Health
    # ------------------------------------------------------------------

    common_cte = """
        WITH validated_cutoff AS (
            SELECT MAX(cycle_start) AS last_validated_at

            FROM pdm_cycle_results

            WHERE
                machine_id = %s
                AND model_version = %s
                AND node_mapping_version = 'historical_artifact'
                AND data_scope IN ('development', 'prospective')
        )
    """

    common_where = f"""
        machine_id = %s
        AND model_version = %s

        AND (
            (
                node_mapping_version = 'historical_artifact'
                AND data_scope IN ('development', 'prospective')
            )

            OR

            (
                node_mapping_version = 'current'
                AND data_scope IS NULL
                AND cycle_start > COALESCE(
                    validated_cutoff.last_validated_at,
                    '-infinity'::timestamptz
                )
            )
        )

        {date_predicate}
    """

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    summary_query = (
        common_cte
        + f"""
        SELECT

            COUNT(*)::int,

            COUNT(*) FILTER (
                WHERE data_quality_status = 'READY'
            )::int,

            COUNT(*) FILTER (
                WHERE data_quality_status = 'REJECTED'
            )::int,

            COUNT(*) FILTER (
                WHERE detector_status = 'NORMAL'
            )::int,

            COUNT(*) FILTER (
                WHERE detector_status = 'ANOMALY'
            )::int,

            AVG(reported.reported_cycle_time_s),

            PERCENTILE_CONT(0.5)
                WITHIN GROUP (
                    ORDER BY reported.reported_cycle_time_s
                ),

            MIN(cycle_start),

            MAX(cycle_start),

            /*
             * Historical operating-time contribution.
             *
             * Exact historical Betriebsart traces are not
             * available, therefore stored cycle duration is
             * used for historical validated cycles only.
             */
            SUM(cycle_duration_s) / 3600.0,

            /*
             * Last historical validated cycle.
             * Live Influx calculation starts after this point.
             */
            MAX(cycle_start) FILTER (
                WHERE
                    node_mapping_version = 'historical_artifact'
                    AND data_scope IN (
                        'development',
                        'prospective'
                    )
            ),

            COUNT(*) FILTER (
                WHERE predicted_quality IN (0, 1)
            )::int,

            COUNT(*) FILTER (
                WHERE predicted_quality = 0
            )::int,

            COUNT(*) FILTER (
                WHERE predicted_quality = 1
            )::int

        FROM pdm_cycle_results
        CROSS JOIN validated_cutoff
        LEFT JOIN LATERAL (
            SELECT PERCENTILE_CONT(0.5) WITHIN GROUP (
                ORDER BY (samples.sensor_values->>'influx_zykluszeit_istwert_s')::double precision
            ) AS reported_cycle_time_s
            FROM pdm_cycle_raw_samples samples
            WHERE samples.cycle_uid = pdm_cycle_results.cycle_uid
              AND jsonb_typeof(samples.sensor_values->'influx_zykluszeit_istwert_s') = 'number'
              AND (samples.sensor_values->>'influx_zykluszeit_istwert_s')::double precision > 0
        ) reported ON TRUE

        WHERE {common_where}
        """
    )

    # ------------------------------------------------------------------
    # Daily trend
    # ------------------------------------------------------------------

    trend_query = (
        common_cte
        + f"""
        SELECT

            date_trunc(
                'day',
                cycle_start AT TIME ZONE 'UTC'
            )::date AS day,

            COUNT(*)::int,

            AVG(reported.reported_cycle_time_s),

            100.0 * COUNT(*) FILTER (WHERE detector_status = 'ANOMALY')
                / NULLIF(COUNT(*) FILTER (WHERE detector_status IN ('NORMAL', 'ANOMALY')), 0),

            AVG(
                (data_quality_status = 'READY')::int
            ) * 100.0,

            SUM(cycle_duration_s) / 3600.0,

            COUNT(*) FILTER (
                WHERE predicted_quality IN (0, 1)
            )::int,

            COUNT(*) FILTER (
                WHERE predicted_quality = 0
            )::int,

            COUNT(*) FILTER (
                WHERE predicted_quality = 1
            )::int

        FROM pdm_cycle_results
        CROSS JOIN validated_cutoff
        LEFT JOIN LATERAL (
            SELECT PERCENTILE_CONT(0.5) WITHIN GROUP (
                ORDER BY (samples.sensor_values->>'influx_zykluszeit_istwert_s')::double precision
            ) AS reported_cycle_time_s
            FROM pdm_cycle_raw_samples samples
            WHERE samples.cycle_uid = pdm_cycle_results.cycle_uid
              AND jsonb_typeof(samples.sensor_values->'influx_zykluszeit_istwert_s') = 'number'
              AND (samples.sensor_values->>'influx_zykluszeit_istwert_s')::double precision > 0
        ) reported ON TRUE

        WHERE {common_where}

        GROUP BY 1

        ORDER BY 1
        """
    )

    recipe_query = (
        common_cte
        + f"""
        SELECT
            cycle_start,
            heater_zone_5_setpoint_degc,
            recipe.holding_pressure_time_s,
            recipe.residual_cooling_time_s,
            recipe.holding_pressure_bar,
            recipe.injection_flow_cm3_per_s,
            cooling_setpoint_degc,
            recipe.actual_cycle_time_s,
            predicted_quality
        FROM pdm_cycle_results
        CROSS JOIN validated_cutoff
        LEFT JOIN LATERAL (
            SELECT
                MAX((samples.sensor_values->>'influx_nachdruckzeit_s')::double precision)
                    FILTER (WHERE jsonb_typeof(samples.sensor_values->'influx_nachdruckzeit_s') = 'number')
                    AS holding_pressure_time_s,
                MAX((samples.sensor_values->>'influx_restkuehlzeit_s')::double precision)
                    FILTER (WHERE jsonb_typeof(samples.sensor_values->'influx_restkuehlzeit_s') = 'number')
                    AS residual_cooling_time_s,
                MAX((samples.sensor_values->>'influx_nachdruckhoehe_1_bar')::double precision)
                    FILTER (WHERE jsonb_typeof(samples.sensor_values->'influx_nachdruckhoehe_1_bar') = 'number')
                    AS holding_pressure_bar,
                MAX((samples.sensor_values->>'influx_einspritzstrom_2_cm3_per_s')::double precision)
                    FILTER (WHERE jsonb_typeof(samples.sensor_values->'influx_einspritzstrom_2_cm3_per_s') = 'number')
                    AS injection_flow_cm3_per_s,
                MAX((samples.sensor_values->>'influx_zykluszeit_istwert_s')::double precision)
                    FILTER (
                        WHERE jsonb_typeof(samples.sensor_values->'influx_zykluszeit_istwert_s') = 'number'
                          AND (samples.sensor_values->>'influx_zykluszeit_istwert_s')::double precision > 0
                    ) AS actual_cycle_time_s
            FROM pdm_cycle_raw_samples samples
            WHERE samples.cycle_uid = pdm_cycle_results.cycle_uid
        ) recipe ON TRUE
        WHERE {common_where}
        ORDER BY cycle_start
        """
    )

    provisional_reference_query = """
        SELECT
            cycle_start,
            heater_zone_5_setpoint_degc,
            recipe.holding_pressure_time_s,
            recipe.residual_cooling_time_s,
            recipe.holding_pressure_bar,
            recipe.injection_flow_cm3_per_s,
            cooling_setpoint_degc,
            recipe.actual_cycle_time_s,
            predicted_quality
        FROM pdm_cycle_results
        LEFT JOIN LATERAL (
            SELECT
                MAX((samples.sensor_values->>'influx_nachdruckzeit_s')::double precision)
                    FILTER (WHERE jsonb_typeof(samples.sensor_values->'influx_nachdruckzeit_s') = 'number')
                    AS holding_pressure_time_s,
                MAX((samples.sensor_values->>'influx_restkuehlzeit_s')::double precision)
                    FILTER (WHERE jsonb_typeof(samples.sensor_values->'influx_restkuehlzeit_s') = 'number')
                    AS residual_cooling_time_s,
                MAX((samples.sensor_values->>'influx_nachdruckhoehe_1_bar')::double precision)
                    FILTER (WHERE jsonb_typeof(samples.sensor_values->'influx_nachdruckhoehe_1_bar') = 'number')
                    AS holding_pressure_bar,
                MAX((samples.sensor_values->>'influx_einspritzstrom_2_cm3_per_s')::double precision)
                    FILTER (WHERE jsonb_typeof(samples.sensor_values->'influx_einspritzstrom_2_cm3_per_s') = 'number')
                    AS injection_flow_cm3_per_s,
                MAX((samples.sensor_values->>'influx_zykluszeit_istwert_s')::double precision)
                    FILTER (
                        WHERE jsonb_typeof(samples.sensor_values->'influx_zykluszeit_istwert_s') = 'number'
                          AND (samples.sensor_values->>'influx_zykluszeit_istwert_s')::double precision > 0
                    ) AS actual_cycle_time_s
            FROM pdm_cycle_raw_samples samples
            WHERE samples.cycle_uid = pdm_cycle_results.cycle_uid
        ) recipe ON TRUE
        WHERE machine_id = %s
          AND node_mapping_version = 'current'
          AND data_scope IS NULL
          AND data_quality_status = 'READY'
        ORDER BY cycle_start
    """

    params = [
        machine_id,
        CURRENT_MODEL_VERSION,
        machine_id,
        CURRENT_MODEL_VERSION,
        *date_params,
    ]

    # ------------------------------------------------------------------
    # PostgreSQL
    # ------------------------------------------------------------------

    with _database_connection() as connection:
        with connection.cursor() as cursor:

            cursor.execute(
                """
                SELECT 1
                FROM pdm_machines
                WHERE machine_id = %s
                  AND enabled
                """,
                (machine_id,),
            )

            if cursor.fetchone() is None:
                raise HTTPException(
                    status_code=404,
                    detail="Machine not found.",
                )

            cursor.execute(
                summary_query,
                params,
            )

            row = cursor.fetchone()

            cursor.execute(
                trend_query,
                params,
            )

            trend_rows = cursor.fetchall()

            cursor.execute(recipe_query, params)
            recipe_rows = cursor.fetchall()

            cursor.execute(provisional_reference_query, (machine_id,))
            provisional_reference_rows = cursor.fetchall()
            
            downtime_conditions = [
                "machine_id = %s"
            ]

            downtime_params = [
                machine_id
            ]

            if selected_start:
                downtime_conditions.append(
                    "end_time > %s"
                )
                downtime_params.append(selected_start)

            if selected_end:
                downtime_conditions.append(
                    "start_time < %s"
                )
                downtime_params.append(selected_end)

            downtime_where = " AND ".join(
                downtime_conditions
            )

            overlap_start_sql = "%s" if selected_start else "start_time"
            overlap_end_sql = "%s" if selected_end else "end_time"
            overlap_params: list[object] = []
            if selected_end:
                overlap_params.append(selected_end)
            if selected_start:
                overlap_params.append(selected_start)

            downtime_query = f"""
                SELECT
                    COALESCE(
                        SUM(
                            EXTRACT(
                                EPOCH FROM (
                                    LEAST(end_time, {overlap_end_sql})
                                    - GREATEST(start_time, {overlap_start_sql})
                                )
                            )
                        ) / 3600.0,
                        0
                    ),
                    COUNT(*)::int
                FROM pdm_downtime_events
                WHERE {downtime_where}
            """

            cursor.execute(
                downtime_query,
                [*overlap_params, *downtime_params],
            )

            downtime_row = cursor.fetchone()
            downtime_h = float(downtime_row[0] or 0)
            downtime_event_count = int(downtime_row[1] or 0)

            cursor.execute(
                f"""
                SELECT start_time, end_time
                FROM pdm_downtime_events
                WHERE {downtime_where}
                """,
                downtime_params,
            )
            downtime_events = cursor.fetchall()

    (
        total,
        ready,
        rejected,
        normal,
        anomalous,
        avg_duration,
        median_duration,
        first,
        last,
        cycle_operating_time_h,
        _historical_cutoff,
        quality_evaluated,
        quality_good,
        quality_bad,
    ) = row

    total = int(total or 0)

    cycle_operating_time_h = (
        float(cycle_operating_time_h)
        if cycle_operating_time_h is not None
        else None
    )

    # One reduced Influx query provides both state durations and daily evolution.
    daily_state_hours = _get_influx_daily_state_hours(selected_start, selected_end)
    operating_time_h = (
        sum(item["operating"] for item in daily_state_hours.values())
        if daily_state_hours
        else None
    )
    idle_time_h = (
        sum(item["idle"] for item in daily_state_hours.values())
        if daily_state_hours
        else None
    )
    available_time_h = (
        (selected_end - selected_start).total_seconds() / 3600.0
        if selected_start and selected_end
        else None
    )
    calculated = calculate_summary_metrics(
        total_cycles=total,
        ready_cycles=int(ready or 0),
        normal_cycles=int(normal or 0),
        flagged_cycles=int(anomalous or 0),
        operating_time_h=operating_time_h,
        available_time_h=available_time_h,
        downtime_h=downtime_h,
        downtime_events=downtime_event_count,
    )
    utilization_percent = (
        min(100.0, max(0.0, 100.0 * cycle_operating_time_h / available_time_h))
        if cycle_operating_time_h is not None
        and available_time_h is not None
        and available_time_h > 0
        else None
    )
    quality_percent = (
        100.0 * int(quality_good or 0) / int(quality_evaluated)
        if quality_evaluated
        else None
    )
    provisional_references = _provisional_recipe_references(provisional_reference_rows)
    recipe_metrics = _recipe_performance(recipe_rows, provisional_references)
    performance_percent = recipe_metrics["performance_percent"]
    oee_quality_percent = recipe_metrics["quality_percent"]
    oee_percent = (
        calculated["availability_percent"] * performance_percent * oee_quality_percent / 10_000.0
        if calculated["availability_percent"] is not None
        and performance_percent is not None
        and oee_quality_percent is not None
        else None
    )
    recipe_rows_by_day: dict[object, list[tuple]] = {}
    for recipe_row in recipe_rows:
        recipe_rows_by_day.setdefault(recipe_row[0].astimezone(timezone.utc).date(), []).append(recipe_row)

    trend = []
    trend_by_day = {item[0]: item[1:] for item in trend_rows}
    trend_period_start = selected_start or (
        datetime.combine(first.date(), datetime.min.time(), tzinfo=timezone.utc)
        if first else None
    )
    trend_period_end = selected_end or (
        datetime.combine(last.date(), datetime.min.time(), tzinfo=timezone.utc)
        + timedelta(days=1)
        if last else None
    )
    day = trend_period_start.date() if trend_period_start else None
    while day is not None and trend_period_end is not None:
        day_start = datetime.combine(day, datetime.min.time(), tzinfo=timezone.utc)
        if day_start >= trend_period_end:
            break
        day_end = day_start + timedelta(days=1)
        effective_start = max(day_start, trend_period_start)
        effective_end = min(day_end, trend_period_end)
        (
            count,
            day_avg,
            day_anomaly,
            day_ready,
            day_running,
            day_quality_evaluated,
            day_quality_good,
            day_quality_bad,
        ) = trend_by_day.get(day, (0, None, None, None, None, 0, 0, 0))
        day_available_h = max(
            0.0, (effective_end - effective_start).total_seconds() / 3600.0
        )
        day_downtime_h = sum(
            overlap_hours(event_start, event_end, effective_start, effective_end)
            for event_start, event_end in downtime_events
        )
        day_event_count = sum(
            event_start < effective_end and event_end > effective_start
            for event_start, event_end in downtime_events
        )
        state = daily_state_hours.get(day.isoformat(), {})
        day_operating_h = float(state.get("operating", 0.0))
        day_idle_h = float(state.get("idle", 0.0))
        day_metrics = calculate_summary_metrics(
            total_cycles=int(count),
            ready_cycles=0,
            normal_cycles=0,
            flagged_cycles=0,
            operating_time_h=day_operating_h,
            available_time_h=day_available_h,
            downtime_h=day_downtime_h,
            downtime_events=day_event_count,
        )
        day_utilization = (
            min(100.0, max(0.0, 100.0 * float(day_running) / day_available_h))
            if day_running is not None and day_available_h > 0
            else 0.0
        )
        day_quality_percent = (
            100.0 * int(day_quality_good or 0) / int(day_quality_evaluated)
            if day_quality_evaluated
            else None
        )
        day_recipe_metrics = _recipe_performance(
            recipe_rows_by_day.get(day, []), provisional_references
        )
        day_performance = day_recipe_metrics["performance_percent"]
        day_oee_quality = day_recipe_metrics["quality_percent"]
        day_oee = (
            day_metrics["availability_percent"] * day_performance * day_oee_quality / 10_000.0
            if day_metrics["availability_percent"] is not None
            and day_performance is not None
            and day_oee_quality is not None
            else None
        )
        trend.append({
            "date": day.isoformat(),
            "completed_cycles": int(count),
            "average_cycle_time_s": float(day_avg) if day_avg is not None else None,
            "anomaly_rate_percent": float(day_anomaly) if day_anomaly is not None else None,
            "data_quality_ready_percent": float(day_ready) if day_ready is not None else None,
            "running_time_h": float(day_running) if day_running is not None else None,
            "operating_time_h": day_operating_h,
            "idle_time_h": day_idle_h,
            "downtime_h": day_downtime_h,
            "availability_percent": day_metrics["availability_percent"],
            "utilization_percent": day_utilization,
            "mtbf_h": day_metrics["mtbf_h"] or 0.0,
            "mttr_h": day_metrics["mttr_h"] or 0.0,
            "quality_evaluated_cycles": int(day_quality_evaluated or 0),
            "quality_good_cycles": int(day_quality_good or 0),
            "quality_bad_cycles": int(day_quality_bad or 0),
            "quality_percent": day_quality_percent,
            "performance_percent": day_performance,
            "oee_percent": day_oee,
        })
        day += timedelta(days=1)

    # ------------------------------------------------------------------
    # Response
    # ------------------------------------------------------------------

    return {

        "machine_id":
            machine_id,

        "period_start":
            selected_start.isoformat() if selected_start else (first.isoformat() if first else ""),

        "period_end":
            selected_end.isoformat() if selected_end else (last.isoformat() if last else ""),

        "source":
            "historical_artifact_plus_live_pipeline",

        "summary": {

            "total_completed_cycles":
                total,

            "ready_cycles":
                int(ready or 0),

            "rejected_cycles":
                int(rejected or 0),

            "normal_cycles":
                int(normal or 0),

            "anomalous_cycles":
                int(anomalous or 0),

            "average_cycle_time_s":
                (
                    float(avg_duration)
                    if avg_duration is not None
                    else None
                ),

            "median_cycle_time_s":
                (
                    float(median_duration)
                    if median_duration is not None
                    else None
                ),

            "cycles_per_operating_hour": calculated["cycles_per_operating_hour"],

            "anomaly_rate_percent": calculated["anomaly_rate_percent"],

            "data_quality_ready_percent": calculated["data_quality_ready_percent"],

            "cycle_operating_time_h":
                cycle_operating_time_h,

            "operating_time_h":
                operating_time_h,

            "available_time_h":
                available_time_h,

            "downtime_h":
                downtime_h,

            "downtime_event_count":
                downtime_event_count,

            "availability_percent":
                calculated["availability_percent"],

            "utilization_percent":
                utilization_percent,

            "mtbf_h":
                calculated["mtbf_h"],

            "mttr_h":
                calculated["mttr_h"],

            "performance_percent":
                performance_percent,

            "quality_percent":
                quality_percent,

            "quality_evaluated_cycles":
                int(quality_evaluated or 0),

            "quality_good_cycles":
                int(quality_good or 0),

            "quality_bad_cycles":
                int(quality_bad or 0),

            "oee_recipe_matched_cycles":
                int(recipe_metrics["matched"]),

            "oee_frozen_reference_cycles":
                int(recipe_metrics["frozen_matches"]),

            "oee_provisional_reference_cycles":
                int(recipe_metrics["provisional_matches"]),

            "oee_quality_evaluated_cycles":
                int(recipe_metrics["evaluated"]),

            "oee_quality_percent":
                oee_quality_percent,

            "oee_percent":
                oee_percent,

            "idle_time_h": 
                idle_time_h,
        },

        "trend": trend,

        "unavailable_requirements": {
            **(
                {"quality": "No evaluated product-quality cycles exist in the selected period."}
                if quality_percent is None else {}
            ),
            **(
                {"performance": "No selected cycles match the frozen recipe reference-time table."}
                if performance_percent is None else {}
            ),
            **(
                {"oee": "OEE requires availability plus matched recipe-time and evaluated quality data."}
                if oee_percent is None else {}
            ),
        },
    }

# ---------------------------------------------------------------------------
# Idle Time Machine
# ---------------------------------------------------------------------------

def _get_influx_idle_time_h(
    start: str | None = None,
    end: str | None = None,
) -> float | None:
    """
    Idle time from InfluxDB.

    Idle is defined as:
        influx_betriebsart_maschine == 1
    """

    if not INFLUXDB_TOKEN:
        return None

    range_parts = []

    if start:
        if "T" in start:
            range_parts.append(
                f'start: time(v: "{start}")'
            )
        else:
            range_parts.append(
                f'start: time(v: "{start}T00:00:00Z")'
            )
    else:
        range_parts.append("start: -365d")

    if end:
        if "T" in end:
            range_parts.append(
                f'stop: time(v: "{end}")'
            )
        else:
            range_parts.append(
                f'stop: time(v: "{end}T23:59:59Z")'
            )

    flux_range = ", ".join(range_parts)

    flux = f'''
from(bucket: "{INFLUXDB_BUCKET}")
    |> range({flux_range})
    |> filter(fn: (r) =>
        r._measurement == "{INFLUXDB_MEASUREMENT}"
    )
    |> filter(fn: (r) =>
        r._field == "influx_betriebsart_maschine"
    )
    |> sort(columns: ["_time"])
    |> elapsed(unit: 1ms)
    |> filter(fn: (r) => r._value == 1)
    |> sum(column: "elapsed")
'''

    try:
        with InfluxDBClient(
            url=INFLUXDB_URL,
            token=INFLUXDB_TOKEN,
            org=INFLUXDB_ORG,
            timeout=30_000,
        ) as client:
            tables = client.query_api().query(flux)

    except Exception as error:
        print("Idle time Influx query failed:", error)
        return None

    elapsed_milliseconds = [
        record.values.get("elapsed")
        for table in tables
        for record in table.records
        if record.values.get("elapsed") is not None
    ]

    if not elapsed_milliseconds:
        return None

    return float(sum(elapsed_milliseconds)) / 3_600_000.0

# ---------------------------------------------------------------------------
# Process one completed cycle
# ---------------------------------------------------------------------------

@app.post("/api/v1/cycles/process")
def process_completed_cycle(
    request: CycleCompletedRequest,
    x_api_key: str | None = Header(
        default=None
    ),
):

    _authorize(x_api_key)


    if not PIPELINE_LOCK.acquire(
        blocking=True,
        timeout=900,
    ):

        raise HTTPException(
            status_code=503,
            detail=(
                "Cycle processing queue did not become available."
            ),
        )


    try:

        # ---------------------------------------------------------------
        # Already stored?
        # ---------------------------------------------------------------

        existing = _cycle_result(
            request.machine_id,
            request.completed_machine_cycle,
        )


        if existing is not None:

            return {
                "processed": False,

                "already_processed": True,

                "requested_machine_cycle":
                    request.completed_machine_cycle,

                "machine_id":
                    request.machine_id,

                "result":
                    existing,

                "input_mapping_warning":
                    "INPUT_MAPPING_UNVALIDATED",
            }


        # ---------------------------------------------------------------
        # Run pipeline
        # ---------------------------------------------------------------

        try:
            pipeline_log = _run_pipeline(
                request.machine_id,
                request.completed_machine_cycle,
                allow_active_target=(
                    request.completion_evidence
                    == "operating_cycle_completed_structured_curve"
                ),
            )
        except ValueError as error:
            message = str(error)
            status_code = 409 if "still active" in message else 422
            raise HTTPException(status_code=status_code, detail=message) from error


        # ---------------------------------------------------------------
        # Read stored result
        # ---------------------------------------------------------------

        result = _cycle_result(
            request.machine_id,
            request.completed_machine_cycle,
        )


        if result is None:

            raise HTTPException(
                status_code=422,
                detail=(
                    f"Cycle "
                    f"{request.completed_machine_cycle} "
                    "was not stored. It may still be active, "
                    "incomplete, or absent from InfluxDB."
                ),
            )


        return {
            "processed": True,

            "requested_machine_cycle":
                request.completed_machine_cycle,

            "machine_id":
                request.machine_id,

            "result":
                result,

            "input_mapping_warning":
                "INPUT_MAPPING_UNVALIDATED",

            "pipeline_log_tail":
                pipeline_log
                .strip()
                .splitlines()[-8:],
        }


    finally:

        PIPELINE_LOCK.release()


# ---------------------------------------------------------------------------
# Latest cycle records
# ---------------------------------------------------------------------------

@app.get("/api/v1/cycles/latest")
def latest_cycles(
    limit: int = Query(
        default=20,
        ge=1,
        le=500,
    ),
    machine_id: str = Query(
        default="arburg_01",
        min_length=1,
        max_length=64,
    ),
    x_api_key: str | None = Header(
        default=None
    ),
):

    _authorize(x_api_key)


    query = """
        SELECT
            machine_id,

            machine_cycle,
            cycle_start,

            heater_zone_5_setpoint_degc,
            cooling_setpoint_degc,

            data_quality_status,
            data_quality_reason,

            sample_count,
            cycle_duration_s,
            median_sampling_interval_s,
            p95_sampling_interval_s,
            minimum_field_coverage_percent,

            recipe_context_ready,
            ready_for_anomaly_scoring,

            anomaly_score,
            anomaly_threshold,
            anomaly_margin_iqr,
            anomaly_probability,
            confidence_class,
            requires_review,
            detector_status,
            shadow_model,
            shadow_score,
            shadow_threshold,
            shadow_margin_iqr,
            shadow_status,
            shadow_anomaly_probability,
            regime_status,

            operational_status,

            model_version,
            node_mapping_version,

            quality_probability,
            predicted_quality,
            actual_quality_label,
            actual_quality_source,
            quality_status,
            quality_model_version,

            processed_at

        FROM pdm_cycle_results

        WHERE machine_id = %s AND model_version = %s
          AND node_mapping_version = 'current'
          AND data_scope IS NULL

        ORDER BY cycle_start DESC

        LIMIT %s
    """


    with _database_connection() as connection:

        with connection.cursor() as cursor:

            cursor.execute(
                query,
                (
                    machine_id,
                    CURRENT_MODEL_VERSION,
                    limit,
                ),
            )

            columns = [
                column.name
                for column in cursor.description
            ]

            rows = [
                dict(
                    zip(
                        columns,
                        row,
                    )
                )
                for row in cursor.fetchall()
            ]


    return {
        "count": len(rows),
        "cycles": rows,
    }


# ---------------------------------------------------------------------------
# Final Candidate 15 machine-health endpoints
# ---------------------------------------------------------------------------

HEALTH_COLUMNS = """
    cycle_uid, machine_id, machine_cycle, cycle_start,
    heater_zone_5_setpoint_degc, cooling_setpoint_degc,
    anomaly_score, anomaly_threshold, anomaly_margin_iqr,
    anomaly_probability, confidence_class, requires_review,
    detector_status, operational_status,
    shadow_model, shadow_score, shadow_threshold, shadow_margin_iqr, shadow_status,
    shadow_anomaly_probability, regime_status, model_version, processed_at
"""


def _rows_as_dicts(cursor):
    columns = [column.name for column in cursor.description]
    return [dict(zip(columns, row)) for row in cursor.fetchall()]


_LIVE_RECIPE_FIELDS = ("heizzone_5_setpoint_degc", "influx_nachdruckzeit_s", "influx_restkuehlzeit_s",
                       "influx_nachdruckhoehe_1_bar", "influx_einspritzstrom_2_cm3_per_s")


def _live_recipe(setpoints: dict | None, cooling_temperature) -> tuple[float, ...] | None:
    """Rezeptur wie recipe_key: Schmelze, Nachdruckzeit, Restkühlzeit, Nachdruck, Einspritzstrom, Kühlung."""
    if not setpoints:
        return None
    return recipe_key((*(setpoints.get(field) for field in _LIVE_RECIPE_FIELDS), cooling_temperature))


def _live_curve_frame(curves: dict, cycle_id: str | None = None) -> pd.DataFrame:
    frame = pd.DataFrame({"time_s": curves.get("time_s", []),
                          **{field: curves.get(field) for field in RAW_CURVE_FIELDS if curves.get(field) is not None}})
    if cycle_id is not None:
        frame.insert(0, "id", cycle_id)
    return frame


def _live_cycle(machine_cycle: int, cooling_temperature):
    """Kurven und Rezeptur eines bewerteten Zyklus aus der Anomalieerkennung (Tabellen cycles, cycle_curves)."""
    with _database_connection() as connection, connection.cursor() as cursor:
        cursor.execute("SELECT c.setpoints, k.curves FROM cycles c JOIN cycle_curves k USING (cycle_id) WHERE c.cycle_id=%s",
                       (f"live:{machine_cycle}",))
        row = cursor.fetchone()
    if row is None:
        return None, None
    return _live_curve_frame(row[1]), _live_recipe(row[0], cooling_temperature)


def _live_good_references(machine_id: str, machine_cycle: int, target_recipe, limit: int = 30):
    """Gute Referenzzyklen: gemessenes Label 0, Kurven aus cycle_curves; gleiche Rezeptur zuerst."""
    query = """
        SELECT 'live:' || r.machine_cycle, c.setpoints, r.cooling_setpoint_degc
        FROM pdm_cycle_results r JOIN cycles c ON c.cycle_id = 'live:' || r.machine_cycle
        WHERE r.machine_id=%s AND r.machine_cycle<>%s AND r.actual_quality_label=0
        ORDER BY r.processed_at DESC LIMIT 1000
    """
    with _database_connection() as connection, connection.cursor() as cursor:
        cursor.execute(query, (machine_id, machine_cycle))
        candidates = [(cycle_id, _live_recipe(setpoints, cooling)) for cycle_id, setpoints, cooling in cursor.fetchall()]
        scopes = (("exact_recipe", lambda key: key == target_recipe),
                  ("same_melt_temperature", lambda key: key is not None and key[0] == target_recipe[0]),
                  ("all_good_cycles", lambda key: True))
        for scope, accept in scopes:
            ids = [cycle_id for cycle_id, key in candidates if accept(key)][:limit]
            if ids:
                break
        else:
            return pd.DataFrame(), 0, "exact_recipe"
        cursor.execute("SELECT cycle_id, curves FROM cycle_curves WHERE cycle_id = ANY(%s)", (ids,))
        frames = [_live_curve_frame(curves, cycle_id) for cycle_id, curves in cursor.fetchall()]
    frame = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return frame, len(frames), scope


@app.get("/api/v1/machines/{machine_id}/cycles/{machine_cycle}/quality-diagnosis")
def cycle_quality_diagnosis(
    machine_id: str,
    machine_cycle: int,
    x_api_key: str | None = Header(default=None),
):
    """Compare one bad cycle with documented-good cycles of the exact same recipe."""
    _authorize(x_api_key)
    query = """
        SELECT r.cycle_uid, r.cycle_start, r.data_scope,
               COALESCE(r.actual_quality_label, r.predicted_quality) AS quality,
               r.heater_zone_5_setpoint_degc, r.cooling_setpoint_degc,
               recipe.holding_time, recipe.cooling_time,
               recipe.holding_pressure, recipe.injection_flow
        FROM pdm_cycle_results r
        LEFT JOIN LATERAL (
            SELECT
                MAX(COALESCE(
                    CASE WHEN jsonb_typeof(s.sensor_values->'influx_nachdruckzeit_s')='number' THEN (s.sensor_values->>'influx_nachdruckzeit_s')::double precision END,
                    CASE WHEN jsonb_typeof(s.sensor_values->'Nachdruckzeit')='number' THEN (s.sensor_values->>'Nachdruckzeit')::double precision END
                )) AS holding_time,
                MAX(COALESCE(
                    CASE WHEN jsonb_typeof(s.sensor_values->'influx_restkuehlzeit_s')='number' THEN (s.sensor_values->>'influx_restkuehlzeit_s')::double precision END,
                    CASE WHEN jsonb_typeof(s.sensor_values->'Restkuehlzeit')='number' THEN (s.sensor_values->>'Restkuehlzeit')::double precision END
                )) AS cooling_time,
                MAX(COALESCE(
                    CASE WHEN jsonb_typeof(s.sensor_values->'influx_nachdruckhoehe_1_bar')='number' THEN (s.sensor_values->>'influx_nachdruckhoehe_1_bar')::double precision END,
                    CASE WHEN jsonb_typeof(s.sensor_values->'Nachdruckhoehe_1')='number' THEN (s.sensor_values->>'Nachdruckhoehe_1')::double precision END
                )) AS holding_pressure,
                MAX(COALESCE(
                    CASE WHEN jsonb_typeof(s.sensor_values->'influx_einspritzstrom_2_cm3_per_s')='number' THEN (s.sensor_values->>'influx_einspritzstrom_2_cm3_per_s')::double precision END,
                    CASE WHEN jsonb_typeof(s.sensor_values->'Einspritzstrom_2')='number' THEN (s.sensor_values->>'Einspritzstrom_2')::double precision END
                )) AS injection_flow
            FROM pdm_cycle_raw_samples s WHERE s.cycle_uid=r.cycle_uid
        ) recipe ON TRUE
        WHERE r.machine_id=%s AND r.machine_cycle=%s
        ORDER BY r.processed_at DESC LIMIT 1
    """
    with _database_connection() as connection, connection.cursor() as cursor:
        cursor.execute(query, (machine_id, machine_cycle))
        row = cursor.fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Cycle not found.")
        cycle_uid, cycle_start, data_scope, quality, melt, cooling_temp, hold_t, cool_t, hold_p, flow = row
        cursor.execute(
            "SELECT sample_index,sensor_values FROM pdm_cycle_raw_samples WHERE cycle_uid=%s ORDER BY sample_index",
            (cycle_uid,),
        )
        stored_samples = cursor.fetchall()

    target_recipe = recipe_key((melt, hold_t, cool_t, hold_p, flow, cooling_temp))
    target = None
    if stored_samples:
        target = pd.DataFrame([
            {"time_s": float(index) * 0.05, **{field: (values or {}).get(field) for field in RAW_CURVE_FIELDS}}
            for index, values in stored_samples
        ])
    if target is None or target.empty or target_recipe is None:
        live_target, live_recipe = _live_cycle(machine_cycle, cooling_temp)
        target = target if target is not None and not target.empty else live_target
        target_recipe = target_recipe or live_recipe
    if target is None or target.empty or target_recipe is None:
        try:
            historical_target, historical_recipe = historical_cycle(machine_cycle)
        except FileNotFoundError:                      # historische Qualitätsdaten nicht abgelegt (z. B. Demo)
            historical_target, historical_recipe = None, None
        target = target if target is not None and not target.empty else historical_target
        target_recipe = target_recipe or historical_recipe

    base = {
        "machine_id": machine_id,
        "machine_cycle": machine_cycle,
        "cycle_start": cycle_start,
        "quality": quality,
        "recipe": None if target_recipe is None else {
            "t_melt_degc": target_recipe[0], "holding_time_s": target_recipe[1],
            "cooling_time_s": target_recipe[2], "holding_pressure_bar": target_recipe[3],
            "injection_flow_cm3_per_s": target_recipe[4], "cooling_temperature_degc": target_recipe[5],
        },
    }
    if quality != 1:
        return {**base, "status": "NOT_BAD", "reference_count": 0, "deviations": []}
    if target_recipe is None or target is None or target.empty:
        return {**base, "status": "TARGET_DATA_UNAVAILABLE", "reference_count": 0, "deviations": []}
    references, reference_count, reference_scope = _live_good_references(machine_id, machine_cycle, target_recipe)
    reference_source = "stored_cycles_with_measured_quality_0"
    if reference_count == 0:
        reference_source = "historical_cycles_with_measured_quality_0"
        try:
            for reference_scope in ("exact_recipe", "same_melt_temperature", "all_good_cycles"):
                references, reference_count = good_reference_curves(target_recipe, reference_scope)
                if reference_count:
                    break
        except FileNotFoundError:
            reference_count = 0
    if reference_count == 0:
        return {**base, "status": "NO_GOOD_REFERENCE", "reference_count": 0, "deviations": []}
    return {
        **base,
        "status": "COMPARISON_AVAILABLE",
        "reference_count": reference_count,
        "reference_scope": reference_scope,
        "reference_source": reference_source,
        "deviations": compare_curves(target, references),
        "curves": curve_profiles(target, references),
        "interpretation_limit": (
            "Rezepturunterschiede können die Signalabweichungen beeinflussen. "
            "Die Abweichungen sind Vergleichshinweise, keine nachgewiesenen Ursachen."
            if reference_scope != "exact_recipe"
            else "Die Abweichungen sind Vergleichshinweise, keine nachgewiesenen Ursachen."
        ),
    }


@app.post("/api/v1/machines/{machine_id}/cycles/{machine_cycle}/quality-label")
def set_cycle_quality_label(
    machine_id: str,
    machine_cycle: int,
    request: ManualQualityLabelRequest,
    x_api_key: str | None = Header(default=None),
):
    """Store a technician-confirmed label without changing the model prediction."""
    _authorize(x_api_key)
    query = """
        UPDATE pdm_cycle_results
        SET actual_quality_label=%s, actual_quality_source=%s
        WHERE cycle_uid=(
            SELECT cycle_uid FROM pdm_cycle_results
            WHERE machine_id=%s AND machine_cycle=%s
            ORDER BY processed_at DESC LIMIT 1
        )
        RETURNING machine_cycle,actual_quality_label,actual_quality_source
    """
    with _database_connection() as connection, connection.cursor() as cursor:
        cursor.execute(query, (request.quality_label, request.source, machine_id, machine_cycle))
        row = cursor.fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Cycle not found.")
    return {"machine_cycle": row[0], "actual_quality_label": row[1], "actual_quality_source": row[2]}


@app.get("/api/v1/machines/{machine_id}/cycles/{machine_cycle}/samples")
def cycle_sensor_samples(
    machine_id: str,
    machine_cycle: int,
    limit: int = Query(default=2000, ge=1, le=10000),
    x_api_key: str | None = Header(default=None),
):
    _authorize(x_api_key)

    # Prefer the raw samples stored with the scored cycle. This keeps chart
    # selection consistent with PostgreSQL history and with the model input.
    stored_query = """SELECT r.cycle_uid,r.cycle_start
    FROM pdm_cycle_results r
        WHERE r.machine_id=%s AND r.machine_cycle=%s
        ORDER BY
          (r.model_version=%s AND r.node_mapping_version='current'
           AND r.data_scope IS NULL) DESC,
          r.processed_at DESC
        LIMIT 1"""
    sample_query = """SELECT sample_time,sample_index,sensor_values
        FROM pdm_cycle_raw_samples
        WHERE cycle_uid=%s
        ORDER BY sample_time ASC
        LIMIT %s"""
    with _database_connection() as connection, connection.cursor() as cursor:
        cursor.execute(stored_query, (machine_id, machine_cycle, CURRENT_MODEL_VERSION))
        stored_cycle = cursor.fetchone()
        stored_rows = []
        if stored_cycle is not None:
            cursor.execute(sample_query, (stored_cycle[0], limit))
            stored_rows = cursor.fetchall()

    # Display only: prefer the original 25-second Messgrafik packet from
    # InfluxDB. Model evaluation continues to use the stored prepared samples.
    if stored_cycle is not None and INFLUXDB_TOKEN:
        graph_start = (stored_cycle[1] - timedelta(minutes=30)).isoformat()
        graph_stop = (stored_cycle[1] + timedelta(minutes=30)).isoformat()
        graph_fields = ", ".join(f'"{field}"' for field in RAW_CURVE_FIELDS)
        graph_flux = f'''from(bucket: "{INFLUXDB_BUCKET}")
          |> range(start: time(v: "{graph_start}"), stop: time(v: "{graph_stop}"))
          |> filter(fn: (r) => r._measurement == "{INFLUXDB_MEASUREMENT}")
          |> filter(fn: (r) => exists r.chart and exists r.machine_cycle)
          |> filter(fn: (r) => r.machine_cycle == "{machine_cycle}")
          |> filter(fn: (r) => contains(value: r._field, set: [{graph_fields}]))
          |> group()
          |> pivot(rowKey: ["_time"], columnKey: ["_field"], valueColumn: "_value")
          |> sort(columns: ["_time"])
          |> limit(n: 501)'''
        try:
            with InfluxDBClient(
                url=INFLUXDB_URL,
                token=INFLUXDB_TOKEN,
                org=INFLUXDB_ORG,
                timeout=60_000,
            ) as client:
                graph_tables = client.query_api().query(graph_flux)
            graph_samples = []
            for table in graph_tables:
                for index, record in enumerate(table.records):
                    values = record.values
                    graph_samples.append({
                        "sample_time": values["_time"].isoformat(),
                        "sample_index": index,
                        "sensor_values": {
                            field: float(values[field])
                            if isinstance(values.get(field), (int, float)) else None
                            for field in RAW_CURVE_FIELDS
                        },
                    })
            if graph_samples:
                first_time = datetime.fromisoformat(graph_samples[0]["sample_time"])
                last_time = datetime.fromisoformat(graph_samples[-1]["sample_time"])
                return {
                    "machine_id": machine_id,
                    "machine_cycle": machine_cycle,
                    "source": "influxdb",
                    "sampling": "original_messgrafik_25s",
                    "window_duration_s": (last_time - first_time).total_seconds(),
                    "window_anchor": "original_messgrafik_packet",
                    "window_start": graph_samples[0]["sample_time"],
                    "operating_mode_available": False,
                    "count": len(graph_samples),
                    "samples": graph_samples,
                }
        except Exception as error:
            LOGGER.warning("25-second graph query failed for cycle %s: %s", machine_cycle, error)

    if stored_rows:
        first_time = stored_rows[0][0]
        last_time = stored_rows[-1][0]
        samples = [
            {
                "sample_time": sample_time.isoformat(),
                "sample_index": sample_index,
                "sensor_values": sensor_values or {},
            }
            for sample_time, sample_index, sensor_values in stored_rows
        ]
        return {
            "machine_id": machine_id,
            "machine_cycle": machine_cycle,
            "source": "postgresql_raw_samples",
            "sampling": "stored_influx_pipeline_samples",
            "window_duration_s": (last_time - first_time).total_seconds(),
            "window_anchor": "stored_messgrafik_interval",
            "window_start": first_time.isoformat(),
            "operating_mode_available": False,
            "count": len(samples),
            "samples": samples,
        }

    if not INFLUXDB_TOKEN:
        raise HTTPException(status_code=404, detail="No stored raw samples exist for this cycle.")

    start_query = """SELECT cycle_start,cycle_duration_s FROM pdm_cycle_results
        WHERE machine_id=%s AND machine_cycle=%s
        ORDER BY
          (model_version=%s AND node_mapping_version='current'
           AND data_scope IS NULL) DESC,
          processed_at DESC LIMIT 1"""
    with _database_connection() as connection, connection.cursor() as cursor:
        cursor.execute(start_query, (machine_id, machine_cycle, CURRENT_MODEL_VERSION))
        row = cursor.fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Cycle start time not found.")

    cycle_start, cycle_duration_s = row
    if cycle_duration_s is None:
        raise HTTPException(
            status_code=422,
            detail="Cycle duration is unavailable for this cycle.",
        )

    window_start = cycle_start
    window_end = cycle_start + timedelta(seconds=float(cycle_duration_s))
    query_start = (cycle_start - timedelta(seconds=5)).isoformat()
    query_stop = (cycle_start + timedelta(minutes=15)).isoformat()
    operating_mode_fields = ["Betriebsart_Maschine", "influx_betriebsart_maschine"]
    selected_fields = ["Zyklenzaehler_Maschine", *operating_mode_fields, *RAW_CURVE_FIELDS]
    flux_fields = ", ".join(f'"{field}"' for field in selected_fields)
    flux = f'''from(bucket: "{INFLUXDB_BUCKET}")
      |> range(start: time(v: "{query_start}"), stop: time(v: "{query_stop}"))
      |> filter(fn: (r) => r._measurement == "{INFLUXDB_MEASUREMENT}")
      |> filter(fn: (r) => contains(value: r._field, set: [{flux_fields}]))
      |> pivot(rowKey: ["_time"], columnKey: ["_field"], valueColumn: "_value")
      |> filter(fn: (r) => exists r.Zyklenzaehler_Maschine and int(v: r.Zyklenzaehler_Maschine) == {machine_cycle})
      |> sort(columns: ["_time"])
      |> limit(n: {limit})'''

    try:
        with InfluxDBClient(
            url=INFLUXDB_URL,
            token=INFLUXDB_TOKEN,
            org=INFLUXDB_ORG,
            timeout=60_000,
        ) as client:
            tables = client.query_api().query(flux)
    except Exception as error:
        raise HTTPException(status_code=503, detail=f"InfluxDB curve query failed: {error}") from error

    samples_by_time = {}
    for table in tables:
        for record in table.records:
            values = record.values
            sample_time = values.get("_time")
            if sample_time is None:
                continue
            sensor_values = {}
            for field in [*operating_mode_fields, *RAW_CURVE_FIELDS]:
                value = values.get(field)
                sensor_values[field] = float(value) if isinstance(value, (int, float)) else None
            _merge_non_null_sensor_values(
                samples_by_time,
                sample_time,
                sensor_values,
            )

    ordered_times = sorted(samples_by_time)
    if not ordered_times:
        raise HTTPException(status_code=404, detail="No matching InfluxDB samples found for this cycle.")

    mode_available = any(
        samples_by_time[sample_time].get(field) is not None
        for sample_time in ordered_times
        for field in operating_mode_fields
    )
    window_anchor = "stored_messgrafik_interval"
    window_times = [
        sample_time for sample_time in ordered_times
        if window_start <= sample_time <= window_end
    ]
    samples = [
        {
            "sample_time": sample_time.isoformat(),
            "sample_index": index,
            "sensor_values": samples_by_time[sample_time],
        }
        for index, sample_time in enumerate(window_times)
    ]
    return {
        "machine_id": machine_id,
        "machine_cycle": machine_cycle,
        "source": "influxdb",
        "sampling": "original_timestamps",
        "window_duration_s": (window_end - window_start).total_seconds(),
        "window_anchor": window_anchor,
        "window_start": window_start.isoformat(),
        "operating_mode_available": mode_available,
        "count": len(samples),
        "samples": samples,
    }


@app.post("/api/v1/machine-assistant/chat")
def machine_assistant_chat(
    request: MachineAssistantRequest,
    x_api_key: str | None = Header(default=None),
):
    """Answer general machine questions without cycle or Candidate15 context."""
    _authorize(x_api_key)
    prior = _bounded_chat_history(request.history)
    retrieval_history = _bounded_chat_history(
        request.history,
        max_messages=4,
        max_characters=3000,
        max_characters_per_message=750,
    )
    retrieval_query = (
        f"Recent conversation:\n{retrieval_history}\n\n"
        f"Current question:\n{request.question.strip()}"
        if retrieval_history
        else request.question.strip()
    )
    request_started = time.perf_counter()
    planner_started = time.perf_counter()
    resolved_intent = _expand_retrieval_intent(retrieval_query, plan_retrieval=True)
    planner_seconds = time.perf_counter() - planner_started
    answer_history = prior if _message_is_context_dependent(request.question) else "not required"
    grounded_question = f"""
General machine technical assistance for installation: {request.machine_id}

Previous conversation:
{answer_history or 'none'}

Current user question:
{request.question}

Resolved standalone intent:
{resolved_intent.get('standalone_intent', request.question)}

Requested answer type:
{resolved_intent.get('requested_answer_type', 'technical answer')}

Required evidence categories:
{', '.join(resolved_intent.get('required_evidence_categories', [])) or 'not specified'}

Reasoning goal:
{resolved_intent.get('reasoning_goal', 'Answer the technician request from documented evidence.')}

Known facts:
{', '.join(resolved_intent.get('known_facts', [])) or 'none explicitly supplied'}

Important unknowns:
{', '.join(resolved_intent.get('unknown_facts', [])) or 'none identified'}

Required relationships:
{', '.join(resolved_intent.get('required_relationships', [])) or 'none identified'}

Comparison variables:
{', '.join(resolved_intent.get('comparison_variables', [])) or 'none identified'}

Required response language:
{resolved_intent.get('response_language', 'the language of the current user question')}

Answer the general technical question using the indexed ARBURG documentation.
Keep documented ARBURG information, engineering interpretation, and general
engineering context clearly separated. Machine-specific safety instructions,
limits, maintenance intervals, parameter or alarm meanings, lubricants, and
procedures require direct citations from the supplied documentation.
Synthesize the evidence into a practical answer rather than describing search
results. For documented numeric values or intervals, compare the user's value
only when units and counter bases match. Keep machine, pump and automatic
operating hours, cycles, and calendar intervals distinct. When another counter
or date is required, state exactly which one must be checked. A missing exact
phrase is not by itself a documentation gap: answer every supported part and
identify only the specific unsupported part.
Never interpret an unspecified phrase such as "operating hours" as pump hours
or automatic-operation hours. If the counter type is ambiguous, present the
documented tasks conditionally by their exact counter basis and ask the
technician to check the corresponding counter.
""".strip()
    try:
        synthesis_started = time.perf_counter()
        result = answer_general_machine_question(
            grounded_question,
            retrieval_query,
            resolved_intent,
            top_k=request.top_k,
        )
        answer_seconds = time.perf_counter() - synthesis_started
    except ConnectionError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    diagnostics = result.get("retrieval_diagnostics") or {}
    result["retrieval_diagnostics"] = diagnostics
    retrieval_seconds = float(diagnostics.get("multi_query_retrieval_seconds", 0.0))
    diagnostics["planner_seconds"] = planner_seconds
    diagnostics["retrieval_seconds"] = retrieval_seconds
    diagnostics["synthesis_seconds"] = max(0.0, answer_seconds - retrieval_seconds)
    diagnostics["total_seconds"] = time.perf_counter() - request_started
    return {
        "machine_id": request.machine_id,
        "question": request.question,
        **result,
    }
