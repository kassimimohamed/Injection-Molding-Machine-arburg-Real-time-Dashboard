"""Wiedergabe historischer Zyklen als Live-Zyklen über den Schreib- und Meldeweg des Collectors.

Ersetzt nur die OPC-UA-Verbindung: Für jeden Zyklus werden – mit den Funktionen aus collector.py – geschrieben:
1. 1 s vor dem Zählerwechsel ändert der „Bediener“ die Einstellwerte auf die (korrigierten) Werte dieses Zyklus,
2. beim Zählerwechsel die Momentaufnahme der Einstellwerte (write_cycle_setpoints, wie im Collector),
3. während des Zyklus die Skalare alle 0,05 s (write_scalar_snapshot; enthält Prozessgrößen und Einstellwerte),
4. die drei Messgrafik-Pakete (write_curve), danach die Meldung an die API (notify_completed_cycle).
Zum Vergleich wird festgehalten, welche Einstellwerte die frühere Regel (letzter Wert bis 45 s nach Zyklusbeginn) ergäbe.

Aufruf: python -m opcua_acquisition.replay --keys keys.txt --out ergebnis.csv [--realtime] [--first-cycle 900001] [--source replay]
"""
from __future__ import annotations

import argparse
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
from influxdb_client import WriteOptions
from influxdb_client.client.write_api import SYNCHRONOUS

from .collector import (CHART_POSITION_FIELDS, MESSGRAFIK_COMPLETION_WAIT_S, MESSGRAFIK_INFLUX_VISIBILITY_BUFFER_S,
                        create_influx_client, notify_completed_cycle, write_curve, write_cycle_setpoints,
                        write_scalar_snapshot)

PROJECT = Path(os.getenv("PDM_PROJECT_ROOT", "/project"))
SETPOINTS = {"heizzone_5_setpoint_degc": "heizzone_5_setpoint_cycle", "influx_nachdruckhoehe_1_bar": "influx_nachdruckhoehe_1_bar",
             "influx_nachdruckzeit_s": "influx_nachdruckzeit_s", "influx_restkuehlzeit_s": "influx_restkuehlzeit_s",
             "influx_einspritzstrom_2_cm3_per_s": "influx_einspritzstrom_2_cm3_per_s"}
PROCESS = {"influx_zykluszeit_istwert_s": "influx_zykluszeit_istwert_s", "influx_dosierzeit_s": "influx_dosierzeit_s",
           "influx_oeltemperatur_degc": "influx_oeltemperatur_degc",
           "influx_temperaturen_heizzone_5_degc": "influx_temperaturen_heizzone_5_degc", "influx_spannung_v": "netzspannung_istwert",
           "influx_werkzeugsicherungszeit_s": "influx_werkzeugsicherungszeit_s", "influx_betriebsart_maschine": "influx_betriebsart_maschine",
           "influx_nachdruckhoehe_2_bar": "influx_nachdruckhoehe_2_bar"}
OPERATOR_LEAD_S = 1.0          # Einstellwerte werden 1 s vor dem Zählerwechsel geändert
OLD_RULE_WINDOW_S = 45.0       # frühere Regel: letzter Wert bis 45 s nach Zyklusbeginn


def load(keys: list[str]) -> pd.DataFrame:
    """Zyklen des T5-Datensatzes (Einstellwerte nach der Labelkorrektur, Aufzeichnungsfenster korrigiert)."""
    return pd.read_parquet(PROJECT / "data/derived/dataset_t5.parquet", filters=[("cycle_key", "in", keys)])


def setpoints_of(key: str, cycle: pd.DataFrame) -> dict:
    """Einstellwerte, die der Bediener für diesen Zyklus einstellt (Werte des T5-Datensatzes)."""
    return {f: float(cycle[c].median()) for f, c in SETPOINTS.items()}


def run(keys: list[str], out: Path, realtime: bool, first_cycle: int, source: str = "replay") -> None:
    raw = load(keys)
    bucket = os.getenv("INFLUXDB_BUCKET_EXPERT", "arburg_expert")
    cycles = [(k, raw[raw.cycle_key.eq(k)].sort_values("time_s")) for k in keys]
    plan = [setpoints_of(k, c) for k, c in cycles]
    durations = [float(c.time_s.max()) + 0.05 for _, c in cycles]
    t = datetime.now(timezone.utc) - (timedelta(0) if realtime else timedelta(seconds=sum(durations) + 60))
    rows = []
    with create_influx_client() as influx:
        # wie im Collector: Skalare gebündelt, Einstellwerte und Messgrafik synchron
        writer = influx.write_api(write_options=WriteOptions(batch_size=100, flush_interval=500))
        sync_writer = influx.write_api(write_options=SYNCHRONOUS)
        for i, ((key, cycle), values, duration) in enumerate(zip(cycles, plan, durations)):
            machine_cycle = first_cycle + i
            start = t
            if realtime:
                time.sleep(max(0.0, (start - datetime.now(timezone.utc)).total_seconds()))
            # 1) Bediener ändert die Einstellwerte kurz vor dem Zählerwechsel; 2) Momentaufnahme beim Zählerwechsel
            t_write = time.perf_counter()
            scalars = {"Zyklenzaehler_Maschine": float(machine_cycle - 1), **values}
            write_scalar_snapshot(writer, bucket, scalars, source, at=start - timedelta(seconds=OPERATOR_LEAD_S))
            scalars["Zyklenzaehler_Maschine"] = float(machine_cycle)
            write_cycle_setpoints(sync_writer, bucket, machine_cycle, scalars, start, source)
            # 3) Skalare während des Zyklus
            for row in cycle.itertuples():
                at = start + timedelta(seconds=float(row.time_s))
                fields = {**scalars, **{target: float(getattr(row, column)) for column, target in PROCESS.items()
                                        if pd.notna(getattr(row, column))}}
                write_scalar_snapshot(writer, bucket, fields, source, at=at)
            # 4) Messgrafik-Pakete (gleiches Format wie _parse_structured_curves)
            for chart, fields in CHART_POSITION_FIELDS.items():
                if not fields:
                    continue
                write_curve(sync_writer, bucket, machine_cycle, {
                    "chart_name": chart, "cycle_start": start, "trigger_delay_s": 0.0, "sample_interval_s": 0.05,
                    "sample_count": len(cycle), "curves": {f: cycle[f].astype(float).tolist() for f in fields}}, source)
            writer.flush()
            write_s = time.perf_counter() - t_write
            end = start + timedelta(seconds=duration)
            if realtime:   # Collector wartet auf stabile Pakete und die Sichtbarkeit in InfluxDB
                time.sleep(max(0.0, (end - datetime.now(timezone.utc)).total_seconds())
                           + MESSGRAFIK_COMPLETION_WAIT_S + MESSGRAFIK_INFLUX_VISIBILITY_BUFFER_S)
            response = notify_completed_cycle(machine_cycle, end, source)
            # Frühere Regel: letzter Wert im Fenster bis 45 s nach Zyklusbeginn → Werte des Zyklus, der dann läuft
            elapsed, j = OLD_RULE_WINDOW_S, i
            while j + 1 < len(cycles) and elapsed >= durations[j] - OPERATOR_LEAD_S:
                elapsed -= durations[j]; j += 1
            rows.append({"replay_cycle": machine_cycle, "cycle_id": response["cycle_id"], "source_key": key,
                         **{f"label__{f}": v for f, v in values.items()},
                         **{f"assigned__{f}": response["setpoints"].get(f) for f in values},
                         **{f"old_rule__{f}": v for f, v in plan[j].items()},
                         "status": response["status"], "score": response["score"], "latency_s": response["latency_s"],
                         "replay_write_s": round(write_s, 2)})
            t = end
        writer.close()
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"{len(rows)} Zyklen wiedergegeben → {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--keys", required=True, type=Path, help="Datei mit einem cycle_key je Zeile")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--realtime", action="store_true", help="in Echtzeit (Latenz wie im Betrieb)")
    parser.add_argument("--first-cycle", type=int, default=900001)
    parser.add_argument("--source", default="replay", help="Datenquelle (Tag opc_source)")
    args = parser.parse_args()
    run([k.strip() for k in args.keys.read_text().splitlines() if k.strip()], args.out, args.realtime, args.first_cycle, args.source)
