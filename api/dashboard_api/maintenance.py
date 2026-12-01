"""Preventive-maintenance planning, workflow, counters, and exports."""

from __future__ import annotations

import csv
import io
import json
import os
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import psycopg
from dateutil.relativedelta import relativedelta
from fastapi import APIRouter, Header, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse
from influxdb_client import InfluxDBClient
from openpyxl import Workbook
from pydantic import BaseModel
from dotenv import load_dotenv

router = APIRouter(prefix="/api/maintenance", tags=["preventive-maintenance"])
ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

WORKFLOW = (
    "NOT_STARTED", "PREPARATION", "PLANNED", "SCHEDULED", "RELEASED",
    "IN_PROGRESS", "ON_HOLD", "COMPLETED", "CLOSED", "CANCELLED",
)
VALID_TRANSITIONS = {
    "NOT_STARTED": {"PREPARATION", "PLANNED", "SCHEDULED", "RELEASED", "IN_PROGRESS", "COMPLETED", "CANCELLED"},
    "PREPARATION": {"NOT_STARTED", "PLANNED", "SCHEDULED", "RELEASED", "IN_PROGRESS", "COMPLETED", "ON_HOLD", "CANCELLED"},
    "PLANNED": {"PREPARATION", "SCHEDULED", "RELEASED", "IN_PROGRESS", "COMPLETED", "ON_HOLD", "CANCELLED"},
    "SCHEDULED": {"PREPARATION", "PLANNED", "RELEASED", "IN_PROGRESS", "COMPLETED", "ON_HOLD", "CANCELLED"},
    "RELEASED": {"PLANNED", "SCHEDULED", "IN_PROGRESS", "COMPLETED", "ON_HOLD", "CANCELLED"},
    "IN_PROGRESS": {"ON_HOLD", "COMPLETED", "CANCELLED"},
    "ON_HOLD": {"PREPARATION", "PLANNED", "SCHEDULED", "RELEASED", "IN_PROGRESS", "COMPLETED", "CANCELLED"},
    "COMPLETED": {"CLOSED"},
    "CLOSED": set(),
    "CANCELLED": set(),
}
COUNTER_FIELDS = {
    "pump_operating_hours": "betriebsstunden_pumpe",
    "automatic_operating_hours": "betriebsstunden_automatik",
    "semi_automatic_operating_hours": "betriebsstunden_halbautomatik",
    "robot_operating_hours": "betriebsstunden_robotersystem",
    "cycles": "maschinenzyklen",
}
STALE_SECONDS = int(os.getenv("MAINTENANCE_COUNTER_STALE_SECONDS", "86400"))
DUE_SOON_HOURS = float(os.getenv("MAINTENANCE_DUE_SOON_HOURS", "500"))
DOCUMENT_ROOT = (Path(__file__).resolve().parent / "maintenance_documents").resolve()
INSTRUCTION_MANIFEST = DOCUMENT_ROOT / "machine_01" / "manifest.json"
INSTRUCTION_SOURCE = "ARBURG machine-specific maintenance schedule"

MACHINE_TASKS = [
    (29, "Fill central lubrication oil container", "Clamping unit", 1000, "automatic_operating_hours", None),
    (93, "Lubricate mould-height adjustment", "Clamping unit", 20000, "automatic_operating_hours", None),
    (92, "Lubricate mould-height adjustment", "Clamping unit", 5000, "automatic_operating_hours", None),
    (36, "Move mould-height adjustment", "Clamping unit", 1000, "automatic_operating_hours", None),
    (111, "Replace end-position dampers", "Clamping unit", None, "condition_based", "S1390"),
    (38, "Inspect central lubrication system", "Clamping unit", 10000, "automatic_operating_hours", None),
    (1, "Inspect control-cabinet cooler", "Electrical system", 10000, "automatic_operating_hours", None),
    (4, "Clean/decalcify hydraulic oil cooler", "Hydraulics", 10000, "automatic_operating_hours", None),
    (5, "Hydraulic-oil laboratory analysis", "Hydraulics", 10000, "automatic_operating_hours", None),
    (54, "Hydraulic-oil particle measurement ISO 4406", "Hydraulics", 5000, "automatic_operating_hours", None),
    (6, "Replace hydraulic-oil filter insert", "Hydraulics", 5000, "automatic_operating_hours", "S921"),
    (11, "Replace hydraulic hoses", "Hydraulics", 72, "calendar_months", None),
    (9, "Replace drive-coupling toothed ring", "Drive", 20000, "automatic_operating_hours", None),
    (3, "Inspect hydraulic system for leakages", "Hydraulics", 5000, "automatic_operating_hours", None),
    (48, "Change injection-unit gear oil", "Injection unit", 20000, "automatic_operating_hours", None),
    (49, "Clean/lubricate injection-unit tie-bars", "Injection unit", 1000, "automatic_operating_hours", None),
    (46, "Lubricate injection-unit gear housing", "Injection unit", 5000, "automatic_operating_hours", None),
    (44, "Lubricate running surfaces / rollers / guides", "Injection unit", 1000, "automatic_operating_hours", None),
    (45, "Replace injection-unit filter insert", "Injection unit", 10000, "automatic_operating_hours", None),
    (55, "Inspect cylinder module", "Injection unit", 1000, "automatic_operating_hours", None),
    (15, "Change hydraulic oil", "Hydraulics", 20000, "automatic_operating_hours", None),
    (56, "Change temperature-control medium", "Temperature control", 20000, "automatic_operating_hours", None),
    (18, "Decalcify secondary temperature-control circuit", "Temperature control", 10000, "automatic_operating_hours", None),
    (19, "Drain pneumatic condensation", "Pneumatics", 5000, "automatic_operating_hours", None),
    (14, "Check/readjust machine alignment", "Machine base", 10000, "automatic_operating_hours", None),
    (17, "Replace machine-base air-filter element", "Machine base", 5000, "automatic_operating_hours", None),
    (40, "Clean/lubricate safety-device guides", "Safety devices", 1000, "automatic_operating_hours", None),
    (41, "Inspect safety devices", "Safety devices", 5000, "automatic_operating_hours", None),
]

SCHEMA = """
CREATE TABLE IF NOT EXISTS maintenance_task_definitions (
 id BIGSERIAL PRIMARY KEY, machine_id TEXT NOT NULL, arburg_job_number TEXT,
 task_name TEXT NOT NULL, component_subsystem TEXT NOT NULL, description TEXT,
 source_classification TEXT NOT NULL, interval_value DOUBLE PRECISION,
 interval_unit TEXT, counter_basis TEXT NOT NULL, condition_code TEXT, effect TEXT,
 document_name TEXT, document_page TEXT, supporting_excerpt TEXT, active BOOLEAN NOT NULL DEFAULT TRUE,
 created_at TIMESTAMPTZ NOT NULL DEFAULT now(), updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
 UNIQUE(machine_id, source_classification, arburg_job_number, task_name, counter_basis, interval_value)
);
CREATE TABLE IF NOT EXISTS maintenance_task_state (
 task_id BIGINT PRIMARY KEY REFERENCES maintenance_task_definitions(id) ON DELETE CASCADE,
 workflow_status TEXT NOT NULL DEFAULT 'NOT_STARTED', last_completed_at TIMESTAMPTZ,
 last_completed_counter DOUBLE PRECISION, next_due_counter DOUBLE PRECISION, next_due_date DATE,
 assigned_to TEXT, planned_date DATE, updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS maintenance_work_history (
 id BIGSERIAL PRIMARY KEY, task_id BIGINT NOT NULL REFERENCES maintenance_task_definitions(id) ON DELETE CASCADE,
 timestamp TIMESTAMPTZ NOT NULL DEFAULT now(), action_type TEXT NOT NULL,
 old_status TEXT, new_status TEXT, comment TEXT, counter_value DOUBLE PRECISION,
 counter_basis TEXT, user_name TEXT NOT NULL
);
ALTER TABLE maintenance_task_definitions ADD COLUMN IF NOT EXISTS operational BOOLEAN NOT NULL DEFAULT TRUE;
ALTER TABLE maintenance_task_definitions ADD COLUMN IF NOT EXISTS superseded_by_task_id BIGINT REFERENCES maintenance_task_definitions(id);
ALTER TABLE maintenance_task_definitions ADD COLUMN IF NOT EXISTS mapping_status TEXT NOT NULL DEFAULT 'RESOLVED';
ALTER TABLE maintenance_task_definitions ADD COLUMN IF NOT EXISTS instruction_document TEXT;
ALTER TABLE maintenance_task_definitions ADD COLUMN IF NOT EXISTS instruction_source TEXT;
ALTER TABLE maintenance_task_definitions ADD COLUMN IF NOT EXISTS instruction_source_pages JSONB;
"""

# Reviewed equivalence mapping. These are source records for a numbered job,
# not additional maintenance occurrences. Exact names are used only after a
# human semantic review of action, component, interval and source context.
SUPERSEDED_NAMES = {
    1: {"Elektrik: Schaltschrankkühler auf Dichtheit prüfen", "auf Dichtheit prüfen", "inspect control cabinet cooler for any leakages", "Electrics: inspect control cabinet cooler for any leakages", "Kühleroberfläche reinigen (absaugen)"},
    3: {"Prüfung der Hydraulik-Schlauchleitungen auf ihren arbeitssicheren Zustand", "Prüfen der Schläuche und der (gesamten) Hydraulikanlage", "Check machine base and hydraulic hoses for leaks"},
    4: {"Clean and descale the oil cooler", "Hydraulik: Ölkühler reinigen, entkalken", "clean and decalcify oil cooler", "Hydraulics: clean and decalcify oil cooler", "Wasserdurchströmter Teil des Hydraulikölkühlers reinigen und entkalken"},
    5: {"Hydraulik: Hydrauliköl: Laborprüfung (chemische Analyse)", "Hydrauliköl im Labor auf vorgeschriebene chemische Eigenschaften und auf Verwendbarkeit prüfen lassen", "hydraulic oil: laboratory test (chemical analysis)", "Hydraulics: hydraulic oil: laboratory test (chemical analysis)", "Perform regular lubricant analyses (trend analysis) for indicators including viscosity, acid content, oxidation, water content, contamination, and purity grades.", "Lassen Sie das Hydraulik-Fluid Ihrer Spritzgießmaschine 1-mal jährlich im Labor überprüfen (analysieren)."},
    6: {"Replace the filter element", "Hydraulik: Filtereinsatz im Ölfilter austauschen", "Filtereinsatz für Hydrauliköl austauschen"},
    9: {"Replace toothed ring in the drive coupling", "Replace the ring gear of the drive coupling", "Replace the gear ring of the drive coupling"},
    11: {"Replace hydraulic hose lines", "Replace hydraulic hose assemblies", "Tausch der gesamten Hydraulik-Schlauchleitungen.", "Replace all hydraulic hose assemblies", "Inspect machine base and hydraulic hoses (older than 6 years)"},
    14: {"Maschinenaufstellung kontrollieren. Gegebenenfalls Ausrichtung komplett nachjustieren."},
    15: {"Wechseln Sie alle 20000 Betriebsstunden das Hydrauliköl.", "Tauschen Sie bei jedem Ölwechsel auch die Ölfilter (siehe 9.8.3) und den Luftfiltereinsatz im Luftfilter aus.", "Hydrauliköl wechseln", "Ölbehälter reinigen"},
    17: {"Filtereinsatz des Luftfilters im Ölbehälter austauschen"},
    18: {"Clean and descale the secondary circuit of the heat exchanger on the temperature control unit"},
    19: {"Check condensate of the pneumatic system and drain if necessary"},
    29: {"Schließeinheit: Ölbehälter Zentralschmierung füllen", "Clamping unit: fill oil container of central lubrication system", "Ölniveau der Zentralschmierung prüfen. Bei zu niedrigem Ölniveau Öl nachfüllen."},
    36: {"Schließeinheit: Formhöhenverstellung fahren", "Clamping unit: move mould height adjustment system", "Formhöhenverstellung in beide Richtungen fahren (min. 70 mm vor und zurück)"},
    38: {"Sichtprüfung der Zentralschmierung der Schließeinheit und Kontrolle auf beschädigte Schläuche oder Leckage"},
    40: {"Schutzeinrichtungen: Führungen reinigen, schmieren", "Safety devices: clean and lubricate guides", "Clean and lubricate guides of the protective devices (closing unit and injection unit)"},
    41: {"Schutzeinrichtungen: prüfen", "Safety devices: inspect", "Schutzvorrichtungen und mechanische Anschläge prüfen."},
    44: {"Führungsleisten reinigen", "Führungswagen der Spritzeinheiten schmieren", "Laufflächen der Auflageleisten reinigen"},
    45: {"Filtereinsatz austauschen"},
    46: {"Spritzeinheit: Getriebegehäuse schmieren", "Injection unit: lubricate gear housing", "Getriebegehäuse der Spritzeinheit schmieren"},
    48: {"Getriebeöl wechseln"},
    49: {"Die Säulen der Spritzeinheit reinigen und leicht einölen (nur in den Bereichen, in denen keine Fahrbewegungen stattfinden)."},
    54: {"Hydraulics: hydraulic oil: particle measurement ISO 4406", "Prüfen des Hydrauliköls auf Feinverschmutzung gemäß ISO 4406"},
    55: {"Sichtprüfung des Zylindermoduls", "Prüfen auf beschädigte, lose oder verschmutzte Bauteile im Bereich Düse und Zylinder-/ Schneckenkupplung"},
    56: {"Temperiermedium wechseln"},
    92: {"Fill nuts of the mold height adjustment via grease nipples", "Pressen Sie mehrere Hübe des vorgeschriebenen Schmierstoffs in jeden Schmiernippel.", "Fahren Sie die Formhöhenverstellung über den möglichen Verstellweg vor und zurück."},
    93: {"Remove old grease from threads of the mold height adjustment", "Remove old lubricant from column threads and gears, and apply lubricant to column threads to form a covering layer.", "Lubricate form height adjustment"},
}

ADDITIONAL_SUPPORT_GROUPS = {
    "Austauschen der Sichtscheibe aus Polycarbonat": {"Replace viewing panels of polycarbonate", "Renew the polycarbonate viewing panels", "Replace polycarbonate sight glasses"},
    "Lubricate toggle system completely for 5 minutes": {"Lubricate the knee lever system completely for 5 minutes"},
    "Überprüfen der Schutzvorrichtungen": {"Prüfen Sie die Schutzeinrichtungen"},
    "Die Schutzvorrichtungen müssen regelmäßig überprüft werden": set(),
    "Inspect screw-in suspension points (swivel lifting rings) for firm attachment, corrosion, wear, deformation, cracks, and manoeuvrability": {"Prüfen der schraubbaren Anschlagpunkte", "Drehmoment der Schraube überprüfen"},
    "Sichtprüfung aller Zahnriemen": {"Prüfen auf Abrieb oder Versprödung, gegebenenfalls austauschen"},
}


class StatusChange(BaseModel):
    workflow_status: str
    user_name: str
    comment: str | None = None


class PlanningChange(BaseModel):
    planned_date: date | None = None
    assigned_to: str | None = None
    user_name: str
    comment: str | None = None


class Comment(BaseModel):
    user_name: str
    comment: str


class Completion(BaseModel):
    user_name: str
    comment: str | None = None


def _db():
    url = os.getenv("DATABASE_URL")
    if not url:
        raise HTTPException(503, "DATABASE_URL is not configured.")
    return psycopg.connect(url)


def _authorize(key: str | None) -> None:
    expected = os.getenv("PDM_API_KEY")
    if expected and key != expected:
        raise HTTPException(401, "Invalid API key.")


def initialize_maintenance() -> None:
    """Create idempotent schema and seed the reviewed machine schedule.

    Gleichzeitige Anfragen laufen über eine Advisory-Sperre nacheinander
    (sonst kollidieren parallele CREATE TABLE IF NOT EXISTS in PostgreSQL).
    """
    with _db() as con, con.cursor() as cur:
        cur.execute("SELECT pg_advisory_xact_lock(hashtext('pdm_maintenance_schema'))")
        cur.execute(SCHEMA)
        for job, name, subsystem, interval, basis, condition in MACHINE_TASKS:
            unit = "months" if basis == "calendar_months" else ("hours" if interval is not None else None)
            cur.execute("""
                INSERT INTO maintenance_task_definitions
                (machine_id, arburg_job_number, task_name, component_subsystem, description,
                 source_classification, interval_value, interval_unit, counter_basis,
                 condition_code, document_name, supporting_excerpt)
                SELECT 'arburg_01',%s,%s,%s,%s,'MACHINE_SPECIFIC',%s,%s,%s,%s,
                       'machine_de_german_maintenance.pdf',%s
                WHERE NOT EXISTS (SELECT 1 FROM maintenance_task_definitions
                    WHERE machine_id='arburg_01' AND source_classification='MACHINE_SPECIFIC'
                      AND arburg_job_number=%s AND task_name=%s)
            """, (str(job), name, subsystem, name, interval, unit, basis, condition,
                  "Reviewed machine-specific schedule: operating hours in automatic.", str(job), name))
        cur.execute("""
            INSERT INTO maintenance_task_state(task_id)
            SELECT id FROM maintenance_task_definitions ON CONFLICT DO NOTHING
        """)
        _apply_operational_authority(cur)
        _apply_instruction_mapping(cur)


def instruction_manifest() -> dict[int, dict[str, Any]]:
    if not INSTRUCTION_MANIFEST.is_file():
        return {}
    rows = json.loads(INSTRUCTION_MANIFEST.read_text(encoding="utf-8"))
    return {int(row["job_number"]): row for row in rows}


def _apply_instruction_mapping(cur) -> None:
    """Map verified sheets by machine-specific ARBURG job number only."""
    cur.execute("""UPDATE maintenance_task_definitions
        SET instruction_document=NULL,instruction_source=NULL,instruction_source_pages=NULL
        WHERE machine_id='arburg_01'""")
    for job, item in instruction_manifest().items():
        cur.execute("""UPDATE maintenance_task_definitions
            SET instruction_document=%s,instruction_source=%s,
                instruction_source_pages=%s::jsonb
            WHERE machine_id='arburg_01' AND source_classification='MACHINE_SPECIFIC'
              AND arburg_job_number=%s""",
            (item["instruction_document"], INSTRUCTION_SOURCE,
             json.dumps(item["source_pages"]), str(job)))


def _apply_operational_authority(cur) -> None:
    """Apply the reviewed machine-specific authority without deleting evidence."""
    cur.execute("UPDATE maintenance_task_definitions SET operational=TRUE,superseded_by_task_id=NULL,mapping_status='RESOLVED' WHERE source_classification='MACHINE_SPECIFIC'")
    cur.execute("SELECT id,arburg_job_number FROM maintenance_task_definitions WHERE machine_id='arburg_01' AND source_classification='MACHINE_SPECIFIC'")
    authority = {int(job): task_id for task_id, job in cur.fetchall()}
    for job, names in SUPERSEDED_NAMES.items():
        if job not in authority:
            continue
        cur.execute("""UPDATE maintenance_task_definitions SET operational=FALSE,
            superseded_by_task_id=%s,mapping_status='SUPERSEDED'
            WHERE machine_id='arburg_01' AND source_classification='ADDITIONAL_DOCUMENTED'
              AND task_name = ANY(%s)""", (authority[job], list(names)))
    for authority_name, supporting_names in ADDITIONAL_SUPPORT_GROUPS.items():
        cur.execute("""SELECT id FROM maintenance_task_definitions WHERE machine_id='arburg_01'
            AND source_classification='ADDITIONAL_DOCUMENTED' AND task_name=%s ORDER BY id LIMIT 1""", (authority_name,))
        row = cur.fetchone()
        if row and supporting_names:
            cur.execute("""UPDATE maintenance_task_definitions SET operational=FALSE,
                superseded_by_task_id=%s,mapping_status='SUPERSEDED'
                WHERE machine_id='arburg_01' AND source_classification='ADDITIONAL_DOCUMENTED'
                  AND task_name = ANY(%s)""", (row[0], list(supporting_names)))
    # Preserve one event check and one weekly check; translated copies are evidence.
    cur.execute("""SELECT id FROM maintenance_task_definitions WHERE task_name='Die Schutzvorrichtungen müssen regelmäßig überprüft werden' AND counter_basis='condition_based' ORDER BY id LIMIT 1""")
    event_authority = cur.fetchone()
    if event_authority:
        cur.execute("""UPDATE maintenance_task_definitions SET operational=FALSE,superseded_by_task_id=%s,mapping_status='SUPERSEDED'
            WHERE task_name='Überprüfen der Schutzvorrichtungen' AND counter_basis='condition_based'""", (event_authority[0],))
    cur.execute("""SELECT id FROM maintenance_task_definitions WHERE task_name='Die Schutzvorrichtungen müssen regelmäßig überprüft werden' AND counter_basis='calendar_weeks' ORDER BY id LIMIT 1""")
    weekly_authority = cur.fetchone()
    if weekly_authority:
        cur.execute("""UPDATE maintenance_task_definitions SET operational=FALSE,superseded_by_task_id=%s,mapping_status='SUPERSEDED'
            WHERE task_name='Überprüfen der Schutzvorrichtungen' AND counter_basis='calendar_weeks'""", (weekly_authority[0],))
    # Unresolved generic hours are retained for audit, never scheduled.
    cur.execute("""UPDATE maintenance_task_definitions SET operational=FALSE,
        mapping_status='COUNTER_UNRESOLVED' WHERE machine_id='arburg_01'
        AND source_classification!='MACHINE_SPECIFIC'
        AND counter_basis LIKE 'machine_operating_hours%'
        AND superseded_by_task_id IS NULL""")


def read_counters() -> dict[str, dict[str, Any]]:
    """Read all maintenance counters in one Influx query."""
    fields = list(COUNTER_FIELDS.values())
    result = {b: {"counter_basis": b, "value": None, "timestamp": None, "age_seconds": None,
                  "available": False, "stale": False, "reset": False, "source_field": f}
              for b, f in COUNTER_FIELDS.items()}
    token = os.getenv("INFLUXDB_TOKEN", "")
    if not token:
        return result
    clauses = " or ".join(f'r._field == "{field}"' for field in fields)
    flux = f'''from(bucket: "{os.getenv("INFLUXDB_BUCKET_EXPERT", "arburg_expert")}")
      |> range(start: -30d)
      |> filter(fn: (r) => r._measurement == "{os.getenv("INFLUXDB_MEASUREMENT", "arburg_machine_data")}")
      |> filter(fn: (r) => {clauses})
      |> group(columns: ["_field"])
      |> sort(columns: ["_time"], desc: true)
      |> limit(n: 2)'''
    try:
        with InfluxDBClient(url=os.getenv("INFLUXDB_URL", "http://host.docker.internal:8086"),
                            token=token, org=os.getenv("INFLUXDB_ORG", "pdm"), timeout=30000) as client:
            tables = client.query_api().query(flux)
        by_field: dict[str, list] = {}
        for table in tables:
            for record in table.records:
                by_field.setdefault(record.get_field(), []).append(record)
        now = datetime.now(timezone.utc)
        for basis, field in COUNTER_FIELDS.items():
            records = sorted(by_field.get(field, []), key=lambda r: r.get_time(), reverse=True)
            if not records:
                continue
            latest = records[0]
            age = max(0.0, (now - latest.get_time()).total_seconds())
            reset = len(records) > 1 and float(latest.get_value()) < float(records[1].get_value())
            result[basis].update(value=float(latest.get_value()), timestamp=latest.get_time().isoformat(),
                                 age_seconds=age, available=True, stale=age > STALE_SECONDS, reset=reset)
    except Exception:
        pass
    return result


def calculate_due(task: dict, counter: dict | None, today: date | None = None) -> dict:
    """Calculate due state independently from workflow state."""
    today = today or datetime.now(timezone.utc).date()
    basis, interval = task["counter_basis"], task["interval_value"]
    if basis in ("condition_based", "event_based"):
        return {"due_status": "CONDITION_REQUIRED", "remaining": None, "overdue_by": None}
    calendar_offsets = {
        "calendar_days": lambda n: relativedelta(days=n),
        "calendar_weeks": lambda n: relativedelta(weeks=n),
        "calendar_months": lambda n: relativedelta(months=n),
        "calendar_years": lambda n: relativedelta(years=n),
    }
    if basis in calendar_offsets:
        anchor = task.get("last_completed_at")
        due = task.get("next_due_date")
        if due is None and anchor is None:
            return {"due_status": "COUNTER_UNAVAILABLE", "remaining": None, "overdue_by": None}
        anchor_date = anchor.date() if isinstance(anchor, datetime) else None
        due = due or (anchor_date + calendar_offsets[basis](int(interval)))
        remaining = (due - today).days
        return {"due_status": "OVERDUE" if remaining < 0 else "DUE" if remaining == 0 else "UPCOMING" if remaining <= 90 else "NOT_DUE",
                "remaining": max(0, remaining), "overdue_by": max(0, -remaining), "next_due_date": due.isoformat()}
    if not counter or not counter["available"]:
        return {"due_status": "COUNTER_UNAVAILABLE", "remaining": None, "overdue_by": None}
    if task.get("last_completed_counter") is not None and float(counter["value"]) < float(task["last_completed_counter"]):
        return {"due_status": "COUNTER_RESET", "remaining": None, "overdue_by": None}
    if counter["stale"] or counter.get("reset"):
        return {"due_status": "COUNTER_STALE", "remaining": None, "overdue_by": None}
    anchor = task.get("last_completed_counter") or 0.0
    due = task.get("next_due_counter") or (anchor + float(interval))
    remaining = due - float(counter["value"])
    upcoming = max(float(interval) * 0.10, 100.0)
    status = "OVERDUE" if remaining < 0 else "DUE" if remaining == 0 else "UPCOMING" if remaining <= upcoming else "NOT_DUE"
    return {"due_status": status, "remaining": max(0.0, remaining),
            "overdue_by": max(0.0, -remaining), "next_due_counter": due}


def is_completion_transition(old_status: str) -> bool:
    """Only a genuine transition into COMPLETED may create a completion event."""
    return old_status not in {"COMPLETED", "CLOSED"}


def valid_completion_transition(old_status: str) -> bool:
    return "COMPLETED" in VALID_TRANSITIONS.get(old_status, set())


def valid_status_transition(old_status: str, new_status: str) -> bool:
    return new_status in VALID_TRANSITIONS.get(old_status, set())


def _task_rows(machine_id: str, record_scope: str = "operational") -> list[dict]:
    initialize_maintenance()
    with _db() as con, con.cursor() as cur:
        cur.execute("""SELECT d.*, s.workflow_status,s.last_completed_at,s.last_completed_counter,
            s.next_due_counter,s.next_due_date,s.assigned_to,s.planned_date
            FROM maintenance_task_definitions d JOIN maintenance_task_state s ON s.task_id=d.id
            WHERE d.machine_id=%s AND d.active
              AND (%s='all' OR (%s='operational' AND d.operational) OR (%s='supporting' AND NOT d.operational)
                   OR (%s='review' AND d.mapping_status='COUNTER_UNRESOLVED'))
            ORDER BY CASE d.source_classification WHEN 'MACHINE_SPECIFIC' THEN 0 WHEN 'ADDITIONAL_DOCUMENTED' THEN 1 ELSE 2 END,d.id""",
            (machine_id,record_scope,record_scope,record_scope,record_scope))
        cols = [d.name for d in cur.description]
        return [dict(zip(cols, row)) for row in cur.fetchall()]


def _serialize(task: dict, counters: dict) -> dict:
    counter = counters.get(task["counter_basis"])
    due = calculate_due(task, counter)
    public = {k: v for k, v in task.items()
              if k not in ("created_at", "updated_at", "instruction_document")}
    available = bool(task.get("instruction_document"))
    return {**public, **due,
            "current_counter": counter["value"] if counter else None,
            "counter_timestamp": counter["timestamp"] if counter else None,
            "manufacturer_job_number": int(task["arburg_job_number"]) if available else None,
            "instruction_available": available,
            "instruction_url": f'/api/maintenance/tasks/{task["id"]}/instruction' if available else None,
            "periodicity": (f'{task["interval_value"]:g} {task["interval_unit"]}' if task["interval_value"] else task["counter_basis"])}


def included_in_period(task: dict, date_from: date | None, date_to: date | None,
                       include_counter_based_upcoming: bool = False) -> bool:
    """Apply explicit period semantics without estimating counter-based dates."""
    if not date_from and not date_to:
        return True
    candidate = task.get("planned_date") or task.get("next_due_date")
    if candidate is None:
        return bool(include_counter_based_upcoming and task["counter_basis"] in COUNTER_FIELDS)
    return not ((date_from and candidate < date_from) or (date_to and candidate > date_to))


def summary_distributions(rows: list[dict]) -> tuple[dict, dict, dict]:
    """Build chart counts from operational task states only."""
    rows = [task for task in rows if task.get("operational", True)]
    due_keys = ("OVERDUE", "DUE", "UPCOMING", "NOT_DUE", "COUNTER_STALE", "COUNTER_RESET", "COUNTER_UNAVAILABLE", "CONDITION_REQUIRED")
    due = {key: sum(task["due_status"] == key for task in rows) for key in due_keys}
    workflow = {key: sum(task["workflow_status"] == key for task in rows) for key in WORKFLOW}
    automatic = [task for task in rows if task["counter_basis"] == "automatic_operating_hours"]
    buckets = {
        "OVERDUE": sum(task["due_status"] == "OVERDUE" for task in automatic),
        "0_100": sum(task["due_status"] != "OVERDUE" and task["remaining"] is not None and task["remaining"] <= 100 for task in automatic),
        "101_500": sum(task["remaining"] is not None and 100 < task["remaining"] <= 500 for task in automatic),
        "501_1000": sum(task["remaining"] is not None and 500 < task["remaining"] <= 1000 for task in automatic),
        "1001_5000": sum(task["remaining"] is not None and 1000 < task["remaining"] <= 5000 for task in automatic),
        "GT_5000": sum(task["remaining"] is not None and task["remaining"] > 5000 for task in automatic),
    }
    return due, workflow, buckets


def _filtered(machine_id: str, periodicity=None, subsystem=None, due_status=None,
              workflow_status=None, source_classification=None, date_from=None, date_to=None,
              record_scope="operational", include_counter_based_upcoming=False,
              due_soon=False, sort_by=None, sort_direction="asc") -> tuple[list[dict], dict]:
    counters = read_counters()
    tasks = [_serialize(t, counters) for t in _task_rows(machine_id, record_scope)]
    def keep(t):
        if periodicity and t["periodicity"] != periodicity: return False
        if subsystem and t["component_subsystem"] != subsystem: return False
        if due_status and t["due_status"] != due_status: return False
        if workflow_status and t["workflow_status"] != workflow_status: return False
        if source_classification and t["source_classification"] != source_classification: return False
        if due_soon and not (t["counter_basis"] == "automatic_operating_hours"
                             and t["remaining"] is not None
                             and t["due_status"] not in {"COUNTER_STALE", "COUNTER_RESET", "COUNTER_UNAVAILABLE"}
                             and t["remaining"] <= DUE_SOON_HOURS): return False
        if not included_in_period(t, date_from, date_to, include_counter_based_upcoming): return False
        return True
    order = {"OVERDUE": 0, "DUE": 1, "UPCOMING": 2, "NOT_DUE": 3, "CONDITION_REQUIRED": 4,
             "COUNTER_STALE": 5, "COUNTER_UNAVAILABLE": 6}
    rows = list(t for t in tasks if keep(t))
    reverse = sort_direction.lower() == "desc"
    if sort_by == "remaining":
        rows.sort(key=lambda t: (t["remaining"] is None, t["interval_unit"] or "", t["remaining"] or 0), reverse=reverse)
    elif sort_by == "next_due":
        rows.sort(key=lambda t: (t["next_due_counter"] is None, t["next_due_counter"] or 0,
                                 t["next_due_date"] is None, t["next_due_date"] or date.max), reverse=reverse)
    elif sort_by == "due_status":
        rows.sort(key=lambda t: order.get(t["due_status"], 9), reverse=reverse)
    elif sort_by == "workflow_status":
        rows.sort(key=lambda t: WORKFLOW.index(t["workflow_status"]), reverse=reverse)
    elif sort_by == "periodicity":
        rows.sort(key=lambda t: (t["interval_unit"] or "", t["interval_value"] or 0), reverse=reverse)
    else:
        rows.sort(key=lambda t: (order.get(t["due_status"], 9), t["remaining"] if t["remaining"] is not None else 1e99))
    return rows, counters


@router.get("/tasks")
def tasks(machine_id: str = "arburg_01", periodicity: str | None = None, subsystem: str | None = None,
          due_status: str | None = None, workflow_status: str | None = None,
          source_classification: str | None = None, date_from: date | None = Query(None, alias="from"),
          date_to: date | None = Query(None, alias="to"), record_scope: str = "operational",
          due_soon: bool = False, sort_by: str | None = None, sort_direction: str = "asc"):
    rows, _ = _filtered(machine_id, periodicity, subsystem, due_status, workflow_status,
                        source_classification, date_from, date_to, record_scope, False,
                        due_soon, sort_by, sort_direction)
    return {"machine_id": machine_id, "tasks": rows}


@router.get("/summary")
def summary(machine_id: str = "arburg_01", date_from: date | None = Query(None, alias="from"), date_to: date | None = Query(None, alias="to")):
    rows, counters = _filtered(machine_id)
    due, workflow, remaining_hours_buckets = summary_distributions(rows)
    with _db() as con, con.cursor() as cur:
        cur.execute("""SELECT count(*) FROM maintenance_work_history h JOIN maintenance_task_definitions d ON d.id=h.task_id
            WHERE d.machine_id=%s AND d.operational AND h.action_type='COMPLETED'
              AND (%s::date IS NULL OR h.timestamp::date >= %s::date)
              AND (%s::date IS NULL OR h.timestamp::date <= %s::date)""", (machine_id,date_from,date_from,date_to,date_to))
        completed = cur.fetchone()[0]
        cur.execute("""SELECT to_char(date_trunc('month', h.timestamp), 'YYYY-MM') AS month, count(*)
            FROM maintenance_work_history h JOIN maintenance_task_definitions d ON d.id=h.task_id
            WHERE d.machine_id=%s AND d.operational AND h.action_type='COMPLETED'
              AND (%s::date IS NULL OR h.timestamp::date >= %s::date)
              AND (%s::date IS NULL OR h.timestamp::date <= %s::date)
            GROUP BY date_trunc('month', h.timestamp) ORDER BY date_trunc('month', h.timestamp)""",
            (machine_id,date_from,date_from,date_to,date_to))
        completion_by_month = [{"month": month, "count": count} for month, count in cur.fetchall()]
    return {"machine_id": machine_id, "total_active": len(rows), "due": due,
            "due_status": due, "workflow": workflow, "workflow_status": workflow,
            "remaining_hours_buckets": remaining_hours_buckets,
            "completed_in_period": completed, "completion_by_month": completion_by_month,
            "due_soon_hours": DUE_SOON_HOURS, "counters": counters}


@router.get("/tasks/{task_id}")
def task_detail(task_id: int):
    rows, counters = _filtered("arburg_01", record_scope="all")
    task = next((t for t in rows if t["id"] == task_id), None)
    if not task: raise HTTPException(404, "Maintenance task not found.")
    with _db() as con, con.cursor() as cur:
        cur.execute("SELECT id,timestamp,action_type,old_status,new_status,comment,counter_value,counter_basis,user_name FROM maintenance_work_history WHERE task_id=%s ORDER BY timestamp DESC", (task_id,))
        cols = [d.name for d in cur.description]
        history = [dict(zip(cols, r)) for r in cur.fetchall()]
        cur.execute("""SELECT id,task_name,component_subsystem,interval_value,interval_unit,counter_basis,
            source_classification,document_name,document_page,supporting_excerpt,mapping_status
            FROM maintenance_task_definitions WHERE superseded_by_task_id=%s ORDER BY id""", (task_id,))
        evidence_cols=[d.name for d in cur.description]
        evidence=[dict(zip(evidence_cols,r)) for r in cur.fetchall()]
    return {"task": task, "history": history, "supporting_documentation": evidence}


def resolve_instruction_path(relative_path: str) -> Path:
    candidate = (Path(__file__).resolve().parent / relative_path).resolve()
    if not candidate.is_relative_to(DOCUMENT_ROOT) or candidate.suffix.lower() != ".pdf":
        raise HTTPException(404, "This maintenance task has no verified instruction sheet.")
    return candidate


def instruction_file_response(path: Path, download: bool = False) -> FileResponse:
    return FileResponse(path, media_type="application/pdf", filename=path.name,
                        content_disposition_type="attachment" if download else "inline")


@router.get("/tasks/{task_id}/instruction")
def task_instruction(task_id: int, download: bool = False):
    with _db() as con, con.cursor() as cur:
        cur.execute("""SELECT instruction_document,arburg_job_number
            FROM maintenance_task_definitions
            WHERE id=%s AND active AND operational
              AND source_classification='MACHINE_SPECIFIC'
              AND instruction_document IS NOT NULL""", (task_id,))
        row = cur.fetchone()
    if not row:
        raise HTTPException(404, "This maintenance task has no verified instruction sheet.")
    path = resolve_instruction_path(row[0])
    if not path.is_file() or path.read_bytes()[:4] != b"%PDF":
        raise HTTPException(404, "This maintenance task has no verified instruction sheet.")
    return instruction_file_response(path, download)


def _history(cur, task_id, action, user, old=None, new=None, comment=None, counter=None, basis=None):
    cur.execute("INSERT INTO maintenance_work_history(task_id,action_type,old_status,new_status,comment,counter_value,counter_basis,user_name) VALUES (%s,%s,%s,%s,%s,%s,%s,%s)",
                (task_id, action, old, new, comment, counter, basis, user))


@router.patch("/tasks/{task_id}/status")
def change_status(task_id: int, body: StatusChange, x_api_key: str | None = Header(None)):
    _authorize(x_api_key)
    if body.workflow_status not in WORKFLOW or body.workflow_status == "COMPLETED":
        raise HTTPException(422, "Use the completion endpoint when entering COMPLETED.")
    with _db() as con, con.cursor() as cur:
        cur.execute("""SELECT s.workflow_status FROM maintenance_task_state s
            JOIN maintenance_task_definitions d ON d.id=s.task_id
            WHERE s.task_id=%s AND d.operational FOR UPDATE""", (task_id,)); row=cur.fetchone()
        if not row: raise HTTPException(404, "Maintenance task not found.")
        if not valid_status_transition(row[0], body.workflow_status):
            raise HTTPException(409, f"Invalid workflow transition: {row[0]} -> {body.workflow_status}.")
        cur.execute("UPDATE maintenance_task_state SET workflow_status=%s,updated_at=now() WHERE task_id=%s", (body.workflow_status, task_id))
        _history(cur, task_id, "STATUS_CHANGED", body.user_name, row[0], body.workflow_status, body.comment)
    return {"updated": True}


@router.patch("/tasks/{task_id}/planning")
def planning(task_id: int, body: PlanningChange, x_api_key: str | None = Header(None)):
    _authorize(x_api_key)
    with _db() as con, con.cursor() as cur:
        cur.execute("""UPDATE maintenance_task_state s SET planned_date=%s,assigned_to=%s,updated_at=now()
            FROM maintenance_task_definitions d WHERE s.task_id=%s AND d.id=s.task_id AND d.operational
            RETURNING s.task_id""", (body.planned_date, body.assigned_to, task_id))
        if not cur.fetchone(): raise HTTPException(404, "Maintenance task not found.")
        _history(cur, task_id, "PLANNING_UPDATED", body.user_name, comment=body.comment)
    return {"updated": True}


@router.post("/tasks/{task_id}/comments")
def add_comment(task_id: int, body: Comment, x_api_key: str | None = Header(None)):
    _authorize(x_api_key)
    with _db() as con, con.cursor() as cur:
        _history(cur, task_id, "COMMENT_ADDED", body.user_name, comment=body.comment)
    return {"stored": True}


@router.post("/tasks/{task_id}/complete")
def complete(task_id: int, body: Completion, x_api_key: str | None = Header(None)):
    _authorize(x_api_key); counters = read_counters(); now = datetime.now(timezone.utc)
    with _db() as con, con.cursor() as cur:
        cur.execute("""SELECT d.counter_basis,d.interval_value,s.workflow_status FROM maintenance_task_definitions d JOIN maintenance_task_state s ON s.task_id=d.id WHERE d.id=%s AND d.operational FOR UPDATE""", (task_id,)); row=cur.fetchone()
        if not row: raise HTTPException(404, "Maintenance task not found.")
        basis, interval, old = row; counter_value=next_due_counter=next_due_date=None
        if not is_completion_transition(old):
            raise HTTPException(409, "This task occurrence has already been completed.")
        if not valid_completion_transition(old):
            raise HTTPException(409, f"Invalid workflow transition: {old} -> COMPLETED.")
        if basis in COUNTER_FIELDS:
            counter=counters[basis]
            if not counter["available"]: raise HTTPException(422, "Maintenance counter is unavailable.")
            if counter["stale"] or counter.get("reset"): raise HTTPException(422, "Maintenance counter is stale or has decreased.")
            counter_value=float(counter["value"]); next_due_counter=counter_value+float(interval)
        elif basis == "calendar_months": next_due_date=now.date()+relativedelta(months=int(interval))
        cur.execute("""UPDATE maintenance_task_state SET workflow_status='COMPLETED',last_completed_at=%s,last_completed_counter=%s,next_due_counter=%s,next_due_date=%s,updated_at=now() WHERE task_id=%s""", (now,counter_value,next_due_counter,next_due_date,task_id))
        _history(cur, task_id, "COMPLETED", body.user_name, old, "COMPLETED", body.comment, counter_value, basis)
    return {"completed": True, "next_due_counter": next_due_counter, "next_due_date": next_due_date}


@router.get("/tasks/{task_id}/history")
def history(task_id: int): return task_detail(task_id)["history"]


@router.get("/periodicities")
def periodicities(machine_id: str = "arburg_01"):
    rows, _ = _filtered(machine_id); return sorted({t["periodicity"] for t in rows})


@router.get("/counters")
def counters(): return read_counters()


@router.get("/export")
def export(machine_id: str = "arburg_01", format: str = "xlsx", periodicity: str | None = None,
           subsystem: str | None = None, workflow_status: str | None = None, due_status: str | None = None,
           source_classification: str | None = None, include_counter_based_upcoming: bool = False,
           date_from: date | None = Query(None, alias="from"), date_to: date | None = Query(None, alias="to")):
    rows, _ = _filtered(machine_id, periodicity, subsystem, due_status, workflow_status,
                        source_classification, date_from, date_to, "operational", include_counter_based_upcoming)
    columns = ["machine_id","arburg_job_number","task_name","component_subsystem","periodicity","counter_basis","current_counter","last_completed_at","next_due_counter","next_due_date","remaining","due_status","workflow_status","planned_date","assigned_to","document_name","document_page"]
    if format.lower() == "csv":
        out=io.StringIO(); writer=csv.DictWriter(out, fieldnames=columns); writer.writeheader(); writer.writerows({c:r.get(c) for c in columns} for r in rows)
        return StreamingResponse(iter([out.getvalue()]), media_type="text/csv", headers={"Content-Disposition":"attachment; filename=maintenance-plan.csv"})
    wb=Workbook(); ws=wb.active; ws.title="Maintenance plan"; ws.append(columns)
    for r in rows: ws.append([r.get(c) for c in columns])
    data=io.BytesIO(); wb.save(data); data.seek(0)
    return StreamingResponse(data, media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", headers={"Content-Disposition":"attachment; filename=maintenance-plan.xlsx"})
