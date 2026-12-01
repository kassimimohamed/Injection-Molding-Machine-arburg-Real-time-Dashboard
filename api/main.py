"""Ein Bewertungsdienst für das Dashboard.

- Anomalieerkennung (Modell T5, ``pdm_dashboard``): Live-Bewertung je Zyklus, Maschinenzustand, Diagnose mit SHAP.
- Betriebsdienste (``dashboard_api``): Anmeldung, Produktqualität, Produktionskennzahlen, Energie, Wartung,
  Meldungen, Maschinenassistent, Datenexport. Die Anmeldung gilt für alle Endpunkte.

Ablauf je Zyklus: Collector → ``POST /api/cycles/process`` → Bewertung T5 → Zyklus-, Qualitäts- und Kennzahlenkette
(``final_model_candidate15/steps``, im Hintergrund).
Start: ``uvicorn main:app --host 0.0.0.0 --port 8000``
"""
from __future__ import annotations

import logging
import os
import runpy
import threading
from pathlib import Path

import psycopg

from dashboard_api import app as services
from pdm_dashboard import main as anomaly

LOG = logging.getLogger("pdm")
MACHINE_ID = os.getenv("PDM_MACHINE_ID", "arburg_01")   # Kennung der Maschine in den Betriebsdiensten
app = services.app

# Endpunkte und Start der Anomalieerkennung in denselben Dienst übernehmen (gleiche Anmeldung und Middleware)
for route in anomaly.app.router.routes:
    if route.path.startswith("/api/"):
        app.router.routes.append(route)
app.router.on_startup.append(anomaly.startup)


def _ensure_operating_schema() -> None:
    """Tabellen der Zyklus- und Qualitätskette und Eintrag der Maschine anlegen (sonst erst beim ersten Zyklus)."""
    step05 = runpy.run_path(str(Path(__file__).parent / "final_model_candidate15/steps/step_05_store_postgresql.py"),
                            run_name="schema")                     # nur Definitionen, kein Lauf
    with psycopg.connect(os.environ["DATABASE_URL"], connect_timeout=10) as con:
        con.execute(step05["DDL"])
        con.execute("ALTER TABLE pdm_cycle_results ADD COLUMN IF NOT EXISTS data_scope text")
        con.execute("ALTER TABLE pdm_cycle_results ADD COLUMN IF NOT EXISTS development_split text")
        # Stillstände (Produktionskennzahlen)
        con.execute((Path(__file__).parent / "dashboard_api/sql/create_downtime_tables.sql").read_text(encoding="utf-8"))
        con.execute("""INSERT INTO pdm_machines(machine_id, machine_name, machine_type)
                       VALUES (%s, %s, 'injection_molding') ON CONFLICT (machine_id) DO NOTHING""",
                    (MACHINE_ID, os.getenv("PDM_MACHINE_NAME", "Arburg")))


app.router.on_startup.insert(0, _ensure_operating_schema)


def _quality_chain(machine_cycle: int) -> None:
    """Zyklus-, Qualitäts- und Kennzahlenkette für einen bewerteten Live-Zyklus (überspringt bereits verarbeitete)."""
    def run() -> None:
        if services._cycle_result(MACHINE_ID, machine_cycle) is not None:
            return
        with services.PIPELINE_LOCK:
            try:
                services._run_pipeline(MACHINE_ID, machine_cycle, allow_active_target=True)
            except Exception as error:                 # die Überwachung im Dienst versucht es erneut
                LOG.warning("Qualitätskette für Zyklus %s nicht ausgeführt: %s", machine_cycle, error)
    threading.Thread(target=run, name=f"quality-chain-{machine_cycle}", daemon=True).start()


anomaly.AFTER_PROCESS.append(_quality_chain)


@app.get("/api/mode")
def mode() -> dict:
    """Betriebsart für die Oberfläche: Demo mit synthetischen Daten oder echte Maschine."""
    return {"demo": os.getenv("PDM_DEMO", "0") == "1",
            "demo_login": {"username": os.getenv("PDM_ADMIN_USERNAME", "admin")} if os.getenv("PDM_DEMO", "0") == "1" else None}
