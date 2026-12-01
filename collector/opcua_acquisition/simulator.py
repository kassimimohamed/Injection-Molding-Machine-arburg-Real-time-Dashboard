"""Demo: synthetische Maschine statt OPC UA (keine Maschinendaten).

Erzeugt laufend Zyklen mit demo/synthetic_machine.py und schreibt sie wie der Collector nach InfluxDB:
Einstellwerte beim Zyklusstart, Prozess-, Energie- und Zustandswerte während des Zyklus, die drei Messgrafik-Pakete,
gelegentlich Maschinenmeldungen; danach Meldung des abgeschlossenen Zyklus an den Bewertungsdienst.
Meist laufen bekannte Rezepturen der Demodaten; zeitweise eine neue Rezeptur und einzelne Zyklen mit Abweichung
(z. B. Nachdruck zu gering), damit die Demo auffällige Zyklen zeigt.

Aufruf: python -m opcua_acquisition.simulator   (Profil "demo", siehe compose.demo.yaml)
"""
from __future__ import annotations

import logging
import os
import random
import threading
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests
from influxdb_client import WriteOptions
from influxdb_client.client.write_api import SYNCHRONOUS

from synthetic_machine import DEVIATIONS, LEVELS, RECIPE_COLUMNS, T, cycle_curves, true_quality

from .collector import (CHART_POSITION_FIELDS, MESSGRAFIK_COMPLETION_WAIT_S, MESSGRAFIK_INFLUX_VISIBILITY_BUFFER_S,
                        create_influx_client, notify_completed_cycle, write_curve, write_cycle_setpoints, write_events,
                        write_scalar_snapshot)

LOG = logging.getLogger("demo-simulator")
SOURCE = "expert"
DATASET = os.getenv("DEMO_DATASET", "/demo/data/derived/dataset_t5.parquet")
SCALAR_STEP_S = 0.05
RUN_LENGTH = (6, 14)               # Zyklen je Rezepturlauf
DEVIATION_EVERY = 9                # etwa jeder neunte Zyklus mit Abweichung
NEW_RECIPE_SHARE = 0.15            # Anteil der Läufe mit einer Rezeptur, die nicht in den Demodaten vorkommt
API_BASE = os.getenv("PDM_API_BASE", "http://api:8000")


def report_quality(machine_cycle: int, label: int) -> None:
    """Simuliertes Prüfergebnis des Formteils an den Bewertungsdienst (wie eine Eingabe aus der Qualitätsprüfung).

    Der Ergebnisdatensatz des Zyklus entsteht im Hintergrund nach der Bewertung; daher bis zu 2 min wiederholen.
    """
    headers = {"x-api-key": os.environ["PDM_API_KEY"]} if os.getenv("PDM_API_KEY") else {}
    url = f"{API_BASE}/api/v1/machines/arburg_01/cycles/{machine_cycle}/quality-label"
    for _ in range(24):
        try:
            response = requests.post(url, json={"quality_label": label, "source": "demo_simulation"}, headers=headers,
                                     timeout=30)
            if response.status_code != 404:
                response.raise_for_status()
                return
        except requests.RequestException as error:
            LOG.warning("Prüfergebnis Zyklus %s: %s", machine_cycle, error)
        time.sleep(5)
    LOG.warning("Prüfergebnis Zyklus %s nicht gespeichert (Zyklus nicht gefunden)", machine_cycle)


def known_recipes() -> list[dict]:
    data = pd.read_parquet(DATASET, columns=["cycle_key", *RECIPE_COLUMNS])
    return data.groupby("cycle_key")[RECIPE_COLUMNS].median().drop_duplicates().to_dict("records")


def new_recipe(known: list[dict], rng: random.Random) -> dict:
    seen = {tuple(r[c] for c in RECIPE_COLUMNS) for r in known}
    while True:
        r = {c: rng.choice(v) for c, v in LEVELS.items()}
        if tuple(r[c] for c in RECIPE_COLUMNS) not in seen:
            return r


def power_profile(duration: float, rng: random.Random) -> np.ndarray:
    """Netzleistung (kW) während des Zyklus: Grundlast, Spitzen beim Einspritzen und Dosieren."""
    t = np.arange(0, duration, SCALAR_STEP_S)
    base = 4.2 + rng.uniform(-0.2, 0.2)
    return base + 9.0 * np.exp(-((t - 0.8) / 0.5) ** 2) + 5.0 * np.exp(-((t - 4.5) / 2.0) ** 2)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    bucket = os.getenv("INFLUXDB_BUCKET_EXPERT", "arburg_expert")
    rng = random.Random(int(os.getenv("DEMO_SEED", "1")))
    nrng = np.random.default_rng(int(os.getenv("DEMO_SEED", "1")))
    known = known_recipes()
    machine_cycle = int(os.getenv("DEMO_FIRST_CYCLE", str(int(time.time() // 30) % 900000 + 100000)))
    energy_kwh, operating_h, count = 0.0, 1250.0, 0
    LOG.info("Demo-Simulator: %s bekannte Rezepturen, erster Zyklus %s", len(known), machine_cycle)
    with create_influx_client() as influx:
        writer = influx.write_api(write_options=WriteOptions(batch_size=500, flush_interval=500))
        sync_writer = influx.write_api(write_options=SYNCHRONOUS)
        while True:
            is_new = rng.random() < NEW_RECIPE_SHARE
            recipe = new_recipe(known, rng) if is_new else rng.choice(known)
            LOG.info("Rezepturlauf %s%s", "/".join(f"{recipe[c]:g}" for c in RECIPE_COLUMNS), " (neu)" if is_new else "")
            for _ in range(rng.randint(*RUN_LENGTH)):
                count += 1
                deviation = rng.choice(list(DEVIATIONS)) if count % DEVIATION_EVERY == 0 else None
                cycle = cycle_curves(recipe, nrng, deviation=deviation, drift=count)
                duration = float(cycle["process"]["influx_zykluszeit_istwert_s"])
                start = datetime.now(timezone.utc)
                values = {**{c: float(recipe[c]) for c in RECIPE_COLUMNS},
                          "influx_nachdruckhoehe_2_bar": float(recipe["influx_nachdruckhoehe_1_bar"])}
                scalars = {"Zyklenzaehler_Maschine": float(machine_cycle), **values, **cycle["process"],
                           "maschinenzyklen": float(machine_cycle), "machine_status": 3.0, "machine_activity": 1.0,
                           "machine_heating_status": 1.0, "machine_drive_status": 1.0}
                write_cycle_setpoints(sync_writer, bucket, machine_cycle, scalars, start, SOURCE)
                power = power_profile(max(duration, 25.0), rng)
                for i, kw in enumerate(power):
                    at = start + timedelta(seconds=i * SCALAR_STEP_S)
                    energy_kwh += kw * SCALAR_STEP_S / 3600
                    fields = {**scalars, "netzleistung_istwert": round(float(kw), 3), "energiebedarf": round(energy_kwh, 4),
                              "netzspannung_istwert": float(cycle["process"]["influx_spannung_v"]),
                              "effektivstrom_netz_istwert": round(float(kw) * 1000 / (1.732 * 400), 2),
                              "betriebsstunden_automatik": round(operating_h + i * SCALAR_STEP_S / 3600, 4)}
                    write_scalar_snapshot(writer, bucket, fields, SOURCE, at=at)
                operating_h += len(power) * SCALAR_STEP_S / 3600
                for chart, fields in CHART_POSITION_FIELDS.items():
                    if fields:
                        write_curve(sync_writer, bucket, machine_cycle, {
                            "chart_name": chart, "cycle_start": start, "trigger_delay_s": 0.0, "sample_interval_s": 0.05,
                            "sample_count": len(T), "curves": {f: cycle["curves"][f].astype(float).tolist() for f in fields}},
                            SOURCE)
                if deviation or rng.random() < 0.03:
                    text = f"Demo: {deviation}" if deviation else "Demo: Hinweis Schmierintervall"
                    write_events(writer, bucket, [{"source": SOURCE, "event_type": "machine_message_line",
                                                   "node_id": "demo", "time": start, "value": {"text": text}}])
                writer.flush()
                end = start + timedelta(seconds=duration)
                time.sleep(max(0.0, (end - datetime.now(timezone.utc)).total_seconds())
                           + MESSGRAFIK_COMPLETION_WAIT_S + MESSGRAFIK_INFLUX_VISIBILITY_BUFFER_S)
                try:
                    result = notify_completed_cycle(machine_cycle, end, SOURCE)
                    label = true_quality(recipe, deviation, nrng)
                    threading.Thread(target=report_quality, args=(machine_cycle, label), daemon=True).start()
                    LOG.info("Zyklus %s: %s %s, Prüfergebnis %s%s", machine_cycle, result.get("status"), result.get("score"),
                             "schlecht" if label else "gut", f" ({deviation})" if deviation else "")
                except Exception as error:                       # Bewertungsdienst noch nicht bereit
                    LOG.warning("Zyklus %s nicht bewertet: %s", machine_cycle, error)
                machine_cycle += 1


if __name__ == "__main__":
    main()
