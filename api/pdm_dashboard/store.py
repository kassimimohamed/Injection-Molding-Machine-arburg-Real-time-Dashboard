"""PostgreSQL: Ergebnisse je Zyklus, Kurven und SHAP-Zwischenspeicher."""
from __future__ import annotations

import json
import math
import os

import numpy as np
import psycopg
from psycopg.rows import dict_row

SCHEMA = """
CREATE TABLE IF NOT EXISTS cycles (
    cycle_id      text PRIMARY KEY,
    origin        text NOT NULL,              -- historisch | live | synthetisch
    machine_cycle bigint,
    source_key    text,                       -- synthetisch: Quellzyklus
    split         text,                       -- Aufteilung des Modelllaufs (historische Zyklen)
    deviation     text,                       -- synthetisch: Abweichungstyp
    cycle_start   timestamptz NOT NULL,
    cycle_end     timestamptz,
    setpoints     jsonb,
    recipe        text,
    recipe_known  boolean,
    score         double precision,
    tau           double precision NOT NULL,
    status        text NOT NULL,              -- OK | Auffällig | Nicht bewertet
    reason        text,
    residuals     double precision[],
    latency_s     double precision,           -- Zyklusende → gespeichert (live)
    processed_at  timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_cycles_start ON cycles (cycle_start);
CREATE INDEX IF NOT EXISTS ix_cycles_recipe ON cycles (recipe);
CREATE TABLE IF NOT EXISTS cycle_curves (
    cycle_id text PRIMARY KEY REFERENCES cycles (cycle_id) ON DELETE CASCADE,
    curves   jsonb NOT NULL                   -- {"time_s": [...], Signal: [...]}
);
CREATE TABLE IF NOT EXISTS shap_cache (
    cycle_id    text PRIMARY KEY REFERENCES cycles (cycle_id) ON DELETE CASCADE,
    shap        double precision[] NOT NULL,
    expected    double precision NOT NULL,
    seconds     double precision NOT NULL,
    computed_at timestamptz NOT NULL DEFAULT now()
);
"""

LIST_COLUMNS = ("cycle_id, origin, machine_cycle, split, cycle_start, cycle_end, recipe, recipe_known, score, tau, status, reason, latency_s, "
                "(SELECT count(*) FROM cycles c2 WHERE c2.recipe = cycles.recipe AND c2.origin <> 'synthetisch') AS recipe_cycles")


def connect():
    return psycopg.connect(os.environ["DATABASE_URL"], row_factory=dict_row)


def ensure_schema() -> None:
    # API und Backfill starten gleichzeitig; die Sperre verhindert, dass beide die Tabellen parallel anlegen.
    with connect() as con:
        con.execute("SELECT pg_advisory_xact_lock(7311)")
        con.execute(SCHEMA)


def _finite_or_null(values: dict | None) -> dict | None:
    """Fehlende Einstellwerte (NaN) als null speichern – PostgreSQL-JSON kennt kein NaN."""
    if values is None:
        return None
    return {k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in values.items()}


def upsert_cycle(con, row: dict, curves: dict | None) -> None:
    """Speichert ein Zyklusergebnis (und optional seine Kurven); vorhandene Einträge werden ersetzt."""
    con.execute(
        """INSERT INTO cycles (cycle_id, origin, machine_cycle, source_key, split, deviation, cycle_start, cycle_end,
                               setpoints, recipe, recipe_known, score, tau, status, reason, residuals, latency_s, processed_at)
           VALUES (%(cycle_id)s, %(origin)s, %(machine_cycle)s, %(source_key)s, %(split)s, %(deviation)s, %(cycle_start)s,
                   %(cycle_end)s, %(setpoints)s, %(recipe)s, %(recipe_known)s, %(score)s, %(tau)s, %(status)s, %(reason)s,
                   %(residuals)s, %(latency_s)s, coalesce(%(processed_at)s, now()))
           ON CONFLICT (cycle_id) DO UPDATE SET origin = EXCLUDED.origin, machine_cycle = EXCLUDED.machine_cycle,
               source_key = EXCLUDED.source_key, split = EXCLUDED.split, deviation = EXCLUDED.deviation,
               cycle_start = EXCLUDED.cycle_start, cycle_end = EXCLUDED.cycle_end, setpoints = EXCLUDED.setpoints,
               recipe = EXCLUDED.recipe, recipe_known = EXCLUDED.recipe_known, score = EXCLUDED.score, tau = EXCLUDED.tau,
               status = EXCLUDED.status, reason = EXCLUDED.reason, residuals = EXCLUDED.residuals,
               latency_s = EXCLUDED.latency_s, processed_at = EXCLUDED.processed_at""",
        {"source_key": None, "split": None, "deviation": None, "machine_cycle": None, "latency_s": None,
         "processed_at": None, **row, "setpoints": json.dumps(_finite_or_null(row.get("setpoints")))},
    )
    if curves is not None:
        con.execute("""INSERT INTO cycle_curves (cycle_id, curves) VALUES (%s, %s)
                       ON CONFLICT (cycle_id) DO UPDATE SET curves = EXCLUDED.curves""",
                    (row["cycle_id"], json.dumps(curves)))
    con.execute("DELETE FROM shap_cache WHERE cycle_id = %s", (row["cycle_id"],))


def curves_payload(time_s, frame, signals) -> dict:
    """Kurven eines Zyklus als JSON-taugliches Wörterbuch (4 Nachkommastellen, NaN → null)."""
    def clean(values):
        return [None if not np.isfinite(v) else round(float(v), 4) for v in np.asarray(values, dtype=float)]
    return {"time_s": clean(time_s), **{s: clean(frame[s]) for s in signals}}
