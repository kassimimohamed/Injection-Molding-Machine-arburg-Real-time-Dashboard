"""Historische Zyklen der Projektdaten mit demselben Bewertungscode in PostgreSQL schreiben.

- alle Zyklen des T5-Datensatzes (data/derived/dataset_t5.parquet laut config.yaml: Einstellwerte korrigiert,
  Aufzeichnungsfenster korrigiert; Erfassungsfehler → „Nicht bewertet“),
- die synthetischen Validierungsabweichungen (8 Stufen × Validierungszyklen), Herkunft „synthetisch“;
  bewertet ohne erneute Fensterkorrektur, wie im Modelllauf (Schritt 4).
Läuft nur, wenn noch keine historischen Zyklen gespeichert sind (``--force`` erzwingt einen neuen Lauf).
Aufruf: python -m pdm_dashboard.backfill [--force]
"""
from __future__ import annotations

import logging
import sys
import time

import numpy as np
import pandas as pd

from . import store
from .main import CURVE_SIGNALS, GRID, grid_curves
from .model_service import STATUS_NOT_RATED, ModelService

LOG = logging.getLogger("pdm_dashboard.backfill")
ORIGIN = {"historical": "historisch", "prospective": "historisch", "live_pipeline": "live"}


def main(force: bool = False) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    store.ensure_schema()
    with store.connect() as con:
        existing = con.execute("SELECT count(*) AS n FROM cycles WHERE cycle_id NOT LIKE 'live:%%'").fetchone()["n"]
    if existing and not force:
        LOG.info("Historische Zyklen bereits vorhanden (%s) – kein neuer Lauf.", existing)
        return
    t0 = time.time()
    svc = ModelService()
    raw, split = svc._raw, svc.split.set_index("cycle_key")

    # Einstellwerte aus dem T5-Datensatz (Labelkorrektur eingearbeitet); Erfassungsfehler → nicht bewertet
    excluded = set(split.index[split.cycle_eligibility.eq("EXCLUDE_DATA_QUALITY")])
    rated_keys = [k for k in raw.cycle_key.unique() if k not in excluded]
    results = {r["cycle_key"]: r for r in svc.score_cycles(raw[raw.cycle_key.isin(rated_keys)])}

    dev_raw, dev_meta = svc.synthetic_cycles()
    dev_results = {r["cycle_key"]: r for r in svc.score_cycles(dev_raw, correct_window=False)}
    LOG.info("Bewertet: %s Zyklen + %s synthetische in %.0f s", len(results), len(dev_results), time.time() - t0)

    def base(key, cycle, meta, origin):
        return {"cycle_id": key, "origin": origin, "machine_cycle": int(cycle["id"].iloc[0]), "split": meta["split"],
                "cycle_start": cycle["timestamp"].min().to_pydatetime(), "cycle_end": cycle["timestamp"].max().to_pydatetime(),
                "tau": svc.tau}

    with store.connect() as con:
        for key, cycle in raw.groupby("cycle_key", sort=False):
            meta = split.loc[key]
            row = base(key, cycle, meta, ORIGIN.get(meta["source_group"], "historisch"))
            if key in results:
                r = results[key]
                row.update({k: r[k] for k in ("setpoints", "recipe", "recipe_known", "score", "status", "reason", "residuals")})
            else:
                reason = f"Erfassungsfehler: {meta['eligibility_reason']}"
                row.update(status=STATUS_NOT_RATED, reason=reason, score=None, residuals=None, recipe=None, recipe_known=None,
                           setpoints=None)
            store.upsert_cycle(con, row, store.curves_payload(GRID, grid_curves(cycle.time_s, cycle), CURVE_SIGNALS))
        for m in dev_meta.itertuples():
            cycle = dev_raw[dev_raw.cycle_key.eq(m.cycle_key)]
            row = base(m.cycle_key, cycle, split.loc[m.source_key], "synthetisch")
            r = dev_results[m.cycle_key]
            row.update({k: r[k] for k in ("setpoints", "recipe", "recipe_known", "score", "status", "reason", "residuals")},
                       source_key=m.source_key, deviation=m.label)
            store.upsert_cycle(con, row, store.curves_payload(GRID, grid_curves(cycle.time_s, cycle), CURVE_SIGNALS))
    LOG.info("Gespeichert in %.0f s", time.time() - t0)


if __name__ == "__main__":
    main(force="--force" in sys.argv)
