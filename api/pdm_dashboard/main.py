"""FastAPI-Anwendung des Dashboards (Modell T5, models/frozen_t5, Hauptkonfiguration A / Autoencoder).

Endpunkte (über nginx unter /api erreichbar):
  GET  /api/health                  Bereitschaft (Modell geladen)
  GET  /api/range                   früheste / späteste Zykluszeit je Herkunft (für die Zeitraumauswahl)
  GET  /api/cycles?from&to          Zyklen im Zeitraum
  GET  /api/summary?from&to         Kennzahlen im Zeitraum
  GET  /api/cycles/{id}/curves      10 Prozesskurven des Zyklus + alle Zyklen gleicher Rezeptur + Median
  GET  /api/cycles/{id}/explain     z-Werte sofort, SHAP auf Anforderung (?shap=true, im Hintergrund, zwischengespeichert);
                                    zusätzlich T² und SPE mit Grenzwerten (nur Information, Alarm bleibt A / Autoencoder)
  GET  /api/t2spe/reference         T² und SPE der normalen Trainings- und Validierungszyklen (Vergleichsdiagramm)
  POST /api/cycles/process          vom Collector: abgeschlossenen Maschinenzyklus bewerten und speichern
"""
from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pdm import explain, window
from pydantic import BaseModel

from . import store
from .influx_source import read_cycle
from .model_service import STATUS_FLAGGED, STATUS_NOT_RATED, ModelService

LOG = logging.getLogger("pdm_dashboard")
CURVE_SIGNALS = ["einspritzdruck_ist_bar", "einspritzstrom_ist_cm3_per_s", "schneckenvolumen_ist_cm3", "druckmesssystem_3_ist_bar",
                 "werkzeugweg_ist_mm", "werkzeuggeschwindigkeit_ist_mm_per_s", "werkzeugkraft_ist_kn", "auswerferweg_ist_mm",
                 "auswerfergeschwindigkeit_ist_mm_per_s", "temperaturmesssystem_5_ist_degc"]
GRID = np.round(np.arange(0, 501) * 0.05, 2)          # gemeinsames Zeitraster 0–25 s (Messgrafik, 0,05 s)

app = FastAPI(title="PdM-Dashboard T5", version="1.2")
# Weitere Schritte nach dem Speichern eines Live-Zyklus (Aufruf mit der Maschinenzyklusnummer, darf nicht blockieren)
AFTER_PROCESS: list = []
state: dict = {"service": None, "error": None}
shap_pool = ThreadPoolExecutor(max_workers=1)
shap_running: set[str] = set()
shap_lock = threading.Lock()


def _load_service() -> None:
    try:
        svc = ModelService()
        # SHAP einmal vorab ausführen (Import, Kompilierung), damit der erste Aufruf nicht 75 s dauert
        t0 = time.perf_counter()
        explain.shap_values(svc.f, svc.background[:1], svc.background, nsamples=50, seed=0)
        LOG.warning("Modell %s geladen, SHAP vorgewärmt in %.1f s", svc.main, time.perf_counter() - t0)
        state["service"] = svc
    except Exception as error:                     # sichtbar über /api/health
        state["error"] = repr(error)
        LOG.exception("Modell konnte nicht geladen werden")


@app.on_event("startup")
def startup() -> None:
    store.ensure_schema()
    threading.Thread(target=_load_service, daemon=True).start()


def service() -> ModelService:
    if state["service"] is None:
        raise HTTPException(503, "Modell wird geladen." if state["error"] is None else f"Modellfehler: {state['error']}")
    return state["service"]


def grid_curves(time_s, frame: pd.DataFrame) -> pd.DataFrame:
    """Kurven auf das gemeinsame 0,05-s-Raster legen (Index = Rasterpunkt)."""
    index = np.round(np.asarray(time_s, dtype=float) / 0.05).astype(int)
    keep = (index >= 0) & (index < len(GRID))
    out = pd.DataFrame(np.nan, index=range(len(GRID)), columns=CURVE_SIGNALS)
    values = frame[CURVE_SIGNALS].to_numpy(float)[keep]
    out.iloc[index[keep]] = values
    return out


# ---------------------------------------------------------------------------- Collector
class ProcessRequest(BaseModel):
    machine_cycle: int
    observed_at: datetime | None = None          # Zeitpunkt nahe dem Zyklus (Suchfenster in InfluxDB)
    source: str = "expert"                       # Datenquelle (Tag opc_source)


@app.post("/api/cycles/process")
def process_cycle(request: ProcessRequest):
    """Liest den Zyklus aus InfluxDB, bewertet ihn mit dem eingefrorenen Modell und speichert das Ergebnis samt Latenz."""
    svc = service()
    around = request.observed_at or datetime.now(timezone.utc)
    try:
        raw, setpoints = read_cycle(request.machine_cycle, around, request.source)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    cycle_id = f"live:{request.machine_cycle}"
    result = svc.score_cycle(raw, cycle_id)
    cycle_start, cycle_end = raw.timestamp.min().to_pydatetime(), raw.timestamp.max().to_pydatetime()
    processed_at = datetime.now(timezone.utc)
    row = {**{k: result[k] for k in ("setpoints", "recipe", "recipe_known", "score", "tau", "status", "reason", "residuals")},
           "cycle_id": cycle_id, "origin": "live", "machine_cycle": request.machine_cycle, "cycle_start": cycle_start,
           "cycle_end": cycle_end, "processed_at": processed_at, "latency_s": (processed_at - cycle_end).total_seconds()}
    # Kurven so speichern, wie das Modell sie bewertet: Aufzeichnungsfenster korrigiert (T5, pdm.window)
    shown, _, _ = window.correct_cycle(raw.assign(cycle_key=cycle_id))
    curves = store.curves_payload(GRID, grid_curves(shown.time_s, shown), CURVE_SIGNALS)
    with store.connect() as con:
        store.upsert_cycle(con, row, curves)
    for hook in AFTER_PROCESS:                    # z. B. Qualitäts- und Kennzahlenkette (main.py)
        hook(request.machine_cycle)
    return {"cycle_id": cycle_id, "status": row["status"], "score": row["score"], "recipe": row["recipe"],
            "setpoints": result["setpoints"], "setpoint_snapshot_time": setpoints.get("time"), "latency_s": row["latency_s"]}


# ---------------------------------------------------------------------------- Abfragen
def _period(start: datetime | None, end: datetime | None, include_synthetic: bool):
    clauses, params = [], []
    if start is not None:
        clauses.append("cycle_start >= %s"); params.append(start)
    if end is not None:
        clauses.append("cycle_start <= %s"); params.append(end)
    if not include_synthetic:
        clauses.append("origin <> 'synthetisch'")
    return (" WHERE " + " AND ".join(clauses)) if clauses else "", params


@app.get("/api/health")
def health():
    return {"ready": state["service"] is not None, "error": state["error"]}


@app.get("/api/range")
def period_range():
    with store.connect() as con:
        rows = con.execute("""SELECT origin, min(cycle_start) AS first, max(cycle_start) AS last, count(*) AS cycles
                              FROM cycles WHERE origin <> 'synthetisch' GROUP BY origin""").fetchall()
    return {r["origin"]: {"first": r["first"], "last": r["last"], "cycles": r["cycles"]} for r in rows}


@app.get("/api/cycles")
def cycles(start: datetime | None = Query(None, alias="from"), end: datetime | None = Query(None, alias="to"),
           include_synthetic: bool = False, limit: int = Query(5000, le=20000)):
    where, params = _period(start, end, include_synthetic)
    with store.connect() as con:
        rows = con.execute(f"SELECT {store.LIST_COLUMNS}, residuals FROM cycles{where} ORDER BY cycle_start, cycle_id LIMIT %s",
                           [*params, limit]).fetchall()
    svc = state["service"]
    counts = svc.recipe_train_cycles if svc else {}
    # T² / SPE aus den gespeicherten Residuen (Zusatzinformation, nicht Teil der Alarmregel)
    rated = [r for r in rows if r["residuals"] is not None]
    extra = dict(zip((r["cycle_id"] for r in rated), svc.t2_spe([r["residuals"] for r in rated]))) if svc and rated else {}
    for r in rows:
        r.pop("residuals")
        r["recipe_train_cycles"] = int(counts.get(r["recipe"], 0)) if r["recipe"] else None
        r["t2_spe"] = extra.get(r["cycle_id"])
    return {"tau": svc.tau if svc else None, "t2_spe_limits": svc.t2_spe_limits if svc else None, "cycles": rows}


@app.get("/api/summary")
def summary(start: datetime | None = Query(None, alias="from"), end: datetime | None = Query(None, alias="to")):
    where, params = _period(start, end, False)
    with store.connect() as con:
        row = con.execute(f"""SELECT count(*) AS cycles,
                                     count(*) FILTER (WHERE status = %s) AS flagged,
                                     count(*) FILTER (WHERE status = %s) AS not_rated
                              FROM cycles{where}""", [STATUS_FLAGGED, STATUS_NOT_RATED, *params]).fetchone()
    rated = row["cycles"] - row["not_rated"]
    return {**row, "rated": rated, "alarm_rate": (row["flagged"] / rated) if rated else None}


def _cycle(con, cycle_id: str) -> dict:
    row = con.execute("SELECT * FROM cycles WHERE cycle_id = %s", (cycle_id,)).fetchone()
    if row is None:
        raise HTTPException(404, f"Zyklus {cycle_id} nicht gefunden.")
    return row


@app.get("/api/t2spe/reference")
def t2_spe_reference():
    """Vergleichspunkte (T², SPE) der normalen Zyklen: 453 Training, 81 Validierung; dazu die Grenzwerte."""
    svc = service()
    return {"limits": svc.t2_spe_limits, **svc.t2_spe_reference}


@app.get("/api/cycles/{cycle_id}")
def cycle_detail(cycle_id: str):
    with store.connect() as con:
        row = _cycle(con, cycle_id)
    row.pop("residuals", None)
    return row


@app.get("/api/cycles/{cycle_id}/curves")
def cycle_curves(cycle_id: str, peers: str = Query("ok", pattern="^(ok|all)$")):
    """Kurven des Zyklus und der Vergleichszyklen derselben Rezeptur (ohne den Zyklus selbst) samt Median.

    peers=ok: nur normale Zyklen (Status OK); peers=all: alle Zyklen der Rezeptur (ohne synthetische).
    """
    with store.connect() as con:
        row = _cycle(con, cycle_id)
        own = con.execute("SELECT curves FROM cycle_curves WHERE cycle_id = %s", (cycle_id,)).fetchone()
        peer_rows = con.execute("""SELECT c.cycle_id, k.curves FROM cycles c JOIN cycle_curves k USING (cycle_id)
                               WHERE c.recipe = %s AND c.origin <> 'synthetisch' AND c.cycle_id <> %s
                                 AND (%s = 'all' OR c.status = 'OK')
                               ORDER BY c.cycle_start""", (row["recipe"], cycle_id, peers)).fetchall()
    if own is None:
        raise HTTPException(404, f"Keine Kurven für {cycle_id}.")
    signals = {}
    for s in CURVE_SIGNALS:
        stack = np.array([[np.nan if v is None else v for v in p["curves"][s]] for p in peer_rows]) if peer_rows else np.empty((0, len(GRID)))
        with np.errstate(all="ignore"):
            median = np.nanmedian(stack, axis=0) if len(stack) else np.full(len(GRID), np.nan)
        signals[s] = {"cycle": own["curves"][s], "median": [None if not np.isfinite(v) else round(float(v), 4) for v in median],
                      "peers": [p["curves"][s] for p in peer_rows]}
    return {"cycle_id": cycle_id, "recipe": row["recipe"], "recipe_known": row["recipe_known"], "time_s": own["curves"]["time_s"],
            "peer_ids": [p["cycle_id"] for p in peer_rows], "signals": signals}


def _compute_shap(cycle_id: str, x: list[float]) -> None:
    try:
        t0 = time.perf_counter()
        values, expected = service().shap(x)
        seconds = time.perf_counter() - t0
        with store.connect() as con:
            con.execute("""INSERT INTO shap_cache (cycle_id, shap, expected, seconds) VALUES (%s, %s, %s, %s)
                           ON CONFLICT (cycle_id) DO UPDATE SET shap = EXCLUDED.shap, expected = EXCLUDED.expected,
                           seconds = EXCLUDED.seconds, computed_at = now()""", (cycle_id, values.tolist(), expected, seconds))
    except Exception:
        LOG.exception("SHAP für %s fehlgeschlagen", cycle_id)
    finally:
        with shap_lock:
            shap_running.discard(cycle_id)


@app.get("/api/cycles/{cycle_id}/explain")
def explain_cycle(cycle_id: str, shap: bool = False):
    """z-Werte sofort; SHAP aus dem Zwischenspeicher oder – mit ?shap=true – Berechnung im Hintergrund starten."""
    svc = service()
    with store.connect() as con:
        row = _cycle(con, cycle_id)
        cached = con.execute("SELECT shap, expected, seconds, computed_at FROM shap_cache WHERE cycle_id = %s", (cycle_id,)).fetchone()
        recipe_cycles = con.execute("SELECT count(*) AS n FROM cycles WHERE recipe = %s AND origin <> 'synthetisch'",
                                    (row["recipe"],)).fetchone()["n"] if row["recipe"] else None
    base = {"cycle_id": cycle_id, "status": row["status"], "reason": row["reason"], "score": row["score"], "tau": row["tau"],
            "recipe": row["recipe"], "recipe_known": row["recipe_known"], "origin": row["origin"], "cycle_start": row["cycle_start"],
            "recipe_cycles": recipe_cycles,
            "recipe_train_cycles": int(svc.recipe_train_cycles.get(row["recipe"], 0)) if row["recipe"] else None}
    if row["residuals"] is None:
        return {**base, "shap_status": "nicht verfügbar", "subsystems": None, "t2_spe": None}
    base["t2_spe"] = svc.t2_spe(row["residuals"])[0]
    z = svc.z_values(row["residuals"])[0]
    if cached is not None:
        return {**base, "shap_status": "fertig", "shap_seconds": cached["seconds"], "expected_value": cached["expected"],
                "subsystems": svc.breakdown(z, cached["shap"])}
    status = "nicht angefordert"
    with shap_lock:
        if cycle_id in shap_running:
            status = "läuft"
        elif shap:
            shap_running.add(cycle_id)
            shap_pool.submit(_compute_shap, cycle_id, row["residuals"])
            status = "läuft"
    return {**base, "shap_status": status, "subsystems": svc.breakdown(z)}
