"""Liest einen abgeschlossenen Live-Zyklus aus InfluxDB – nur seine eigenen Daten, keine Suche über 24 h.

Datenmodell (geschrieben vom Collector, pipeline/opcua_acquisition/collector.py):
- arburg_cycle_setpoints  Tag machine_cycle: Einstellwerte im Moment des Zyklusstarts (Zählerwechsel)
- arburg_machine_data     Tag machine_cycle: Messgrafik-Kurven (10 Signale, 0,05 s)
- arburg_machine_data     ohne Tag: Prozessgrößen als 25-ms-Momentaufnahmen (nur im Zeitfenster der Kurve gelesen)
"""
from __future__ import annotations

import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from influxdb_client import InfluxDBClient
from pdm.config import load_config

# Sollwert Heizzone 5 ohne eigenen OPC-Knoten: nächste Stufe zum Median des Istwerts im Zyklus (wie die Trainingsdaten,
# 760 von 760 Zyklen; Regel des Vorprojekts „nearest_setpoint_from_zone5_actual“, höchstens 15 °C Abstand)
MELT_LEVELS = np.array(load_config()["data"]["melt_temperature_levels"], dtype=float)
MAX_HEATER_DISTANCE_DEGC = 15.0


def heater_setpoint_from_actual(actual: pd.Series) -> float:
    """Nächste Schmelzetemperaturstufe zum Median des Istwerts Heizzone 5; NaN, wenn kein Istwert oder > 15 °C entfernt."""
    median = pd.to_numeric(actual, errors="coerce").median()
    if not np.isfinite(median):
        return np.nan
    nearest = float(MELT_LEVELS[np.abs(MELT_LEVELS - median).argmin()])
    return nearest if abs(median - nearest) <= MAX_HEATER_DISTANCE_DEGC else np.nan

MEASUREMENT = os.getenv("INFLUXDB_MEASUREMENT", "arburg_machine_data")
SETPOINT_MEASUREMENT = "arburg_cycle_setpoints"
# Feldname im Collector → Spaltenname der Projektdaten
PROCESS_FIELDS = {"influx_zykluszeit_istwert_s": "influx_zykluszeit_istwert_s", "influx_dosierzeit_s": "influx_dosierzeit_s",
                  "influx_oeltemperatur_degc": "influx_oeltemperatur_degc",
                  "influx_temperaturen_heizzone_5_degc": "influx_temperaturen_heizzone_5_degc",
                  "netzspannung_istwert": "influx_spannung_v",
                  "influx_werkzeugsicherungszeit_s": "influx_werkzeugsicherungszeit_s",
                  "influx_betriebsart_maschine": "influx_betriebsart_maschine"}
SETPOINT_FIELDS = {"heizzone_5_setpoint_degc": "heizzone_5_setpoint_cycle",
                   "influx_nachdruckhoehe_1_bar": "influx_nachdruckhoehe_1_bar",
                   "influx_nachdruckzeit_s": "influx_nachdruckzeit_s", "influx_restkuehlzeit_s": "influx_restkuehlzeit_s",
                   "influx_einspritzstrom_2_cm3_per_s": "influx_einspritzstrom_2_cm3_per_s"}


def _client() -> InfluxDBClient:
    return InfluxDBClient(url=os.environ["INFLUXDB_URL"], token=os.environ["INFLUXDB_TOKEN"],
                          org=os.environ.get("INFLUXDB_ORG", "pdm"), timeout=60_000)


def _query(client, flux: str) -> pd.DataFrame:
    frame = client.query_api().query_data_frame(flux)
    if isinstance(frame, list):
        frame = pd.concat(frame, ignore_index=True) if frame else pd.DataFrame()
    return frame


def read_cycle(machine_cycle: int, around: datetime, source: str = "expert", window_s: float = 3600.0) -> tuple[pd.DataFrame, dict]:
    """Rohzeilen eines Live-Zyklus im Format der Projektdaten und die Einstellwerte beim Zyklusstart.

    around: Zeitpunkt in der Nähe des Zyklus (vom Collector gemeldet); gesucht wird nur ± window_s um diesen Punkt.
    source: Datenquelle (Tag opc_source). Prozessgrößen tragen keine Zyklusnummer; sie werden dem Zyklus über die
    Quelle und sein eigenes Zeitfenster (erster bis letzter Kurvenpunkt) zugeordnet, nicht über den Eingang.
    """
    bucket = os.getenv("INFLUXDB_BUCKET_EXPERT", "arburg_expert")
    start, stop = (around - timedelta(seconds=window_s)).isoformat(), (around + timedelta(seconds=window_s)).isoformat()
    tag = f'r.machine_cycle == "{int(machine_cycle)}" and r.opc_source == "{source}"'
    with _client() as client:
        setp = _query(client, f'''from(bucket: "{bucket}") |> range(start: {start}, stop: {stop})
            |> filter(fn: (r) => r._measurement == "{SETPOINT_MEASUREMENT}" and {tag})
            |> group() |> pivot(rowKey: ["_time"], columnKey: ["_field"], valueColumn: "_value") |> sort(columns: ["_time"]) |> limit(n: 1)''')
        curves = _query(client, f'''from(bucket: "{bucket}") |> range(start: {start}, stop: {stop})
            |> filter(fn: (r) => r._measurement == "{MEASUREMENT}" and {tag})
            |> drop(columns: ["chart", "opc_source"])
            |> group() |> pivot(rowKey: ["_time"], columnKey: ["_field"], valueColumn: "_value") |> sort(columns: ["_time"])''')
        if curves.empty:
            raise ValueError(f"Keine Kurven für Maschinenzyklus {machine_cycle} (Quelle {source}) in InfluxDB.")
        first, last = curves["_time"].min(), curves["_time"].max()
        fields = " or ".join(f'r._field == "{f}"' for f in PROCESS_FIELDS)
        # Zeitfenster des Zyklus: Zyklusstart (erster Kurvenpunkt) bis Zyklusende (letzter Kurvenpunkt, einschließlich)
        scalars = _query(client, f'''from(bucket: "{bucket}")
            |> range(start: {first.isoformat()}, stop: {(last + pd.Timedelta(microseconds=1)).isoformat()})
            |> filter(fn: (r) => r._measurement == "{MEASUREMENT}" and not exists r.machine_cycle
                                 and r.opc_source == "{source}" and ({fields}))
            |> drop(columns: ["opc_source"])
            |> group() |> pivot(rowKey: ["_time"], columnKey: ["_field"], valueColumn: "_value") |> sort(columns: ["_time"])''')
    frame = curves.drop(columns=[c for c in curves.columns if c in ("result", "table", "_start", "_stop", "_measurement",
                                                                     "machine_cycle", "Zyklenzaehler_Maschine")])
    frame = frame.rename(columns={"_time": "timestamp"}).sort_values("timestamp").reset_index(drop=True)
    if not scalars.empty:
        scalars = scalars.rename(columns={"_time": "timestamp"})[["timestamp", *[f for f in PROCESS_FIELDS if f in scalars]]]
        frame = pd.merge_asof(frame, scalars.sort_values("timestamp"), on="timestamp", direction="backward")
        present = [f for f in PROCESS_FIELDS if f in frame]
        frame[present] = frame[present].bfill()      # Abtastwerte vor der ersten Momentaufnahme im Fenster
    frame = frame.rename(columns=PROCESS_FIELDS)
    for column in PROCESS_FIELDS.values():
        if column not in frame:
            frame[column] = np.nan
    setpoints = {}
    if not setp.empty:
        row = setp.iloc[0]
        setpoints = {target: float(row[source]) if source in row and pd.notna(row[source]) else np.nan
                     for source, target in SETPOINT_FIELDS.items()}
        setpoints["time"] = pd.Timestamp(row["_time"]).isoformat()
    # Sollwert Heizzone 5 fehlt (kein Knoten gesetzt) → aus dem Istwert des Zyklus ableiten
    if not np.isfinite(setpoints.get("heizzone_5_setpoint_cycle", np.nan)):
        setpoints["heizzone_5_setpoint_cycle"] = heater_setpoint_from_actual(frame["influx_temperaturen_heizzone_5_degc"])
        setpoints["heizzone_5_setpoint_source"] = "istwert"
    for target in SETPOINT_FIELDS.values():
        frame[target] = setpoints.get(target, np.nan)
    frame["time_s"] = (frame["timestamp"] - frame["timestamp"].iloc[0]).dt.total_seconds().round(4)
    frame["sample_index"] = np.arange(len(frame))
    frame["id"] = int(machine_cycle)
    frame["source_group"] = "live"
    return frame, setpoints
