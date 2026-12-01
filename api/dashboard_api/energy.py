"""Energy monitoring from downsampled ARBURG InfluxDB signals."""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone

import psycopg
from fastapi import APIRouter, HTTPException, Query
from influxdb_client import InfluxDBClient
from pydantic import BaseModel, Field


router = APIRouter(prefix="/api/v1/energy", tags=["energy"])

DATABASE_URL = os.getenv("DATABASE_URL")
INFLUXDB_URL = os.getenv("INFLUXDB_URL", "http://host.docker.internal:8086")
INFLUXDB_ORG = os.getenv("INFLUXDB_ORG", "pdm")
INFLUXDB_BUCKET = os.getenv("INFLUXDB_BUCKET_EXPERT", "arburg_expert")
INFLUXDB_MEASUREMENT = os.getenv("INFLUXDB_MEASUREMENT", "arburg_machine_data")
INFLUXDB_TOKEN = os.getenv("INFLUXDB_TOKEN", "")

POWER_FIELD = "netzleistung_istwert"
ENERGY_COUNTER_FIELD = "energiebedarf"
MODE_FIELD = "influx_betriebsart_maschine"
CYCLE_FIELD = "Zyklenzaehler_Maschine"
ELECTRICAL_FIELDS = (
    POWER_FIELD,
    "netzspannung_istwert",
    "zwischenkreisspannung_istwert",
    "effektivstrom_netz_istwert",
)


class EnergyPriceRequest(BaseModel):
    price_eur_per_kwh: float = Field(ge=0, le=10)


def _connection():
    if not DATABASE_URL:
        raise HTTPException(503, "DATABASE_URL ist nicht konfiguriert.")
    return psycopg.connect(DATABASE_URL, connect_timeout=5)


def _ensure_settings_table(connection) -> None:
    connection.execute("""
        CREATE TABLE IF NOT EXISTS pdm_dashboard_settings (
            machine_id text PRIMARY KEY,
            energy_price_eur_per_kwh double precision,
            updated_at timestamptz NOT NULL DEFAULT now()
        )
    """)


def _energy_price(machine_id: str) -> float | None:
    with _connection() as connection:
        _ensure_settings_table(connection)
        row = connection.execute(
            "SELECT energy_price_eur_per_kwh FROM pdm_dashboard_settings WHERE machine_id=%s",
            (machine_id,),
        ).fetchone()
    return float(row[0]) if row and row[0] is not None else None


@router.get("/settings/{machine_id}")
def energy_settings(machine_id: str):
    return {"machine_id": machine_id, "price_eur_per_kwh": _energy_price(machine_id)}


@router.post("/settings/{machine_id}")
def save_energy_settings(machine_id: str, request: EnergyPriceRequest):
    with _connection() as connection:
        _ensure_settings_table(connection)
        connection.execute("""
            INSERT INTO pdm_dashboard_settings(machine_id, energy_price_eur_per_kwh)
            VALUES (%s, %s)
            ON CONFLICT(machine_id) DO UPDATE SET
                energy_price_eur_per_kwh=EXCLUDED.energy_price_eur_per_kwh,
                updated_at=now()
        """, (machine_id, request.price_eur_per_kwh))
    return {"machine_id": machine_id, "price_eur_per_kwh": request.price_eur_per_kwh}


def _client() -> InfluxDBClient:
    if not INFLUXDB_TOKEN:
        raise HTTPException(503, "INFLUXDB_TOKEN ist nicht konfiguriert.")
    return InfluxDBClient(
        url=INFLUXDB_URL,
        token=INFLUXDB_TOKEN,
        org=INFLUXDB_ORG,
        timeout=120_000,
    )


def _records(flux: str) -> list:
    try:
        with _client() as client:
            return [record for table in client.query_api().query(flux) for record in table.records]
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(502, f"InfluxDB-Energieabfrage fehlgeschlagen: {error}") from error


def _flux_time(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat()


def _trend_window(seconds: float) -> tuple[str, int]:
    if seconds <= 3 * 3600:
        return "10s", 10
    if seconds <= 12 * 3600:
        return "1m", 60
    if seconds <= 2 * 86400:
        return "5m", 300
    if seconds <= 14 * 86400:
        return "30m", 1800
    if seconds <= 60 * 86400:
        return "2h", 7200
    return "12h", 43200


def _energy_window(seconds: float) -> tuple[str, int]:
    return ("1m", 60) if seconds <= 30 * 86400 else ("5m", 300)


def _electrical_series(start: datetime, end: datetime, window: str) -> list[dict]:
    predicate = " or ".join(f'r._field == "{field}"' for field in ELECTRICAL_FIELDS)
    flux = f'''from(bucket: "{INFLUXDB_BUCKET}")
      |> range(start: time(v: "{_flux_time(start)}"), stop: time(v: "{_flux_time(end)}"))
      |> filter(fn: (r) => r._measurement == "{INFLUXDB_MEASUREMENT}")
      |> filter(fn: (r) => {predicate})
      |> aggregateWindow(every: {window}, fn: mean, createEmpty: false)
      |> keep(columns: ["_time", "_field", "_value"])'''
    by_time: dict[datetime, dict[str, list[float]]] = {}
    for record in _records(flux):
        if record.get_time() is None or record.get_value() is None:
            continue
        by_time.setdefault(record.get_time(), {}).setdefault(record.get_field(), []).append(float(record.get_value()))
    rows = []
    for timestamp, values in sorted(by_time.items()):
        row: dict[str, object] = {"time": timestamp}
        for field, samples in values.items():
            row[field] = sum(samples) / len(samples)
        rows.append(row)
    return rows


def _production_fractions(start: datetime, end: datetime, window: str) -> dict[datetime, float]:
    flux = f'''from(bucket: "{INFLUXDB_BUCKET}")
      |> range(start: time(v: "{_flux_time(start)}"), stop: time(v: "{_flux_time(end)}"))
      |> filter(fn: (r) => r._measurement == "{INFLUXDB_MEASUREMENT}" and r._field == "{MODE_FIELD}")
      |> map(fn: (r) => ({{r with _value: if float(v: r._value) == 1.0 then 0.0 else 1.0}}))
      |> aggregateWindow(every: {window}, fn: mean, createEmpty: false)
      |> keep(columns: ["_time", "_value"])'''
    values: dict[datetime, list[float]] = {}
    for record in _records(flux):
        if record.get_time() is not None and record.get_value() is not None:
            values.setdefault(record.get_time(), []).append(float(record.get_value()))
    return {timestamp: sum(items) / len(items) for timestamp, items in values.items()}


def _count_cycles(start: datetime, end: datetime) -> int | None:
    flux = f'''from(bucket: "{INFLUXDB_BUCKET}")
      |> range(start: time(v: "{_flux_time(start)}"), stop: time(v: "{_flux_time(end)}"))
      |> filter(fn: (r) => r._measurement == "{INFLUXDB_MEASUREMENT}" and r._field == "{CYCLE_FIELD}")
      |> group()
      |> distinct(column: "_value")
      |> count(column: "_value")'''
    values = [record.get_value() for record in _records(flux) if record.get_value() is not None]
    return int(sum(float(value) for value in values)) if values else None


def _integrate(start: datetime, end: datetime) -> dict:
    window, seconds = _energy_window((end - start).total_seconds())
    electrical = _electrical_series(start, end, window)
    fractions = _production_fractions(start, end, window)
    total = idle = production = 0.0
    classified = 0
    points = []
    for row in electrical:
        if POWER_FIELD not in row:
            continue
        power = max(0.0, float(row[POWER_FIELD]))
        energy = power * seconds / 3600.0
        fraction = fractions.get(row["time"])
        total += energy
        if fraction is not None:
            fraction = min(1.0, max(0.0, fraction))
            production += energy * fraction
            idle += energy * (1.0 - fraction)
            classified += 1
        points.append({"time": row["time"], "power_kw": power, "energy_kwh": energy, "production_fraction": fraction})
    return {
        "energy_kwh": total if points else None,
        "idle_energy_kwh": idle if classified else None,
        "production_energy_kwh": production if classified else None,
        "points": points,
        "window_seconds": seconds,
    }


def _period_energy(start: datetime, end: datetime) -> float | None:
    return _integrate(start, end)["energy_kwh"]


def _last_values() -> dict[str, dict | None]:
    predicate = " or ".join(f'r._field == "{field}"' for field in (*ELECTRICAL_FIELDS, ENERGY_COUNTER_FIELD))
    flux = f'''from(bucket: "{INFLUXDB_BUCKET}")
      |> range(start: -30d)
      |> filter(fn: (r) => r._measurement == "{INFLUXDB_MEASUREMENT}")
      |> filter(fn: (r) => {predicate})
      |> last()
      |> keep(columns: ["_time", "_field", "_value"])'''
    latest: dict[str, dict] = {}
    for record in _records(flux):
        timestamp = record.get_time()
        if timestamp is None or record.get_value() is None:
            continue
        current = latest.get(record.get_field())
        if current is None or timestamp > current["time"]:
            latest[record.get_field()] = {"time": timestamp, "value": float(record.get_value())}
    return latest


def _bucket_points(points: list[dict], span_seconds: float, price: float | None) -> list[dict]:
    if span_seconds <= 48 * 3600:
        kind = "Stunde"
        key = lambda value: value.replace(minute=0, second=0, microsecond=0)
    elif span_seconds <= 60 * 86400:
        kind = "Tag"
        key = lambda value: value.replace(hour=0, minute=0, second=0, microsecond=0)
    else:
        kind = "Woche"
        key = lambda value: (value - timedelta(days=value.weekday())).replace(hour=0, minute=0, second=0, microsecond=0)
    grouped: dict[datetime, float] = {}
    for point in points:
        bucket = key(point["time"])
        grouped[bucket] = grouped.get(bucket, 0.0) + point["energy_kwh"]
    return [{"time": timestamp.isoformat(), "energy_kwh": energy, "cost_eur": energy * price if price is not None else None, "period": kind} for timestamp, energy in sorted(grouped.items())]


@router.get("/overview")
def energy_overview(
    machine_id: str = "arburg_01",
    start: datetime = Query(...),
    end: datetime = Query(...),
):
    if end <= start:
        raise HTTPException(422, "Das Ende muss nach dem Beginn liegen.")
    if end - start > timedelta(days=366):
        raise HTTPException(422, "Der ausgewählte Zeitraum darf höchstens 366 Tage umfassen.")

    price = _energy_price(machine_id)
    selected = _integrate(start, end)
    cycles = _count_cycles(start, end)
    energy = selected["energy_kwh"]
    kwh_per_cycle = energy / cycles if energy is not None and cycles else None
    powers = [point["power_kw"] for point in selected["points"]]
    operating_points = [point for point in selected["points"] if point["production_fraction"] is not None and point["production_fraction"] > 0]
    operating_weight = sum(point["production_fraction"] for point in operating_points)
    average_operating_power = (
        sum(point["power_kw"] * point["production_fraction"] for point in operating_points) / operating_weight
        if operating_weight > 0 else None
    )
    classified = None
    if selected["idle_energy_kwh"] is not None and energy and energy > 0:
        classified = 100.0 * selected["idle_energy_kwh"] / energy

    span = end - start
    baseline_start = start - min(span, timedelta(days=30))
    baseline = _integrate(baseline_start, start)
    baseline_cycles = _count_cycles(baseline_start, start)
    baseline_kwh = baseline["energy_kwh"] / baseline_cycles if baseline["energy_kwh"] is not None and baseline_cycles and baseline_cycles >= 5 else None
    baseline_difference = 100.0 * (kwh_per_cycle - baseline_kwh) / baseline_kwh if kwh_per_cycle is not None and baseline_kwh and baseline_kwh > 0 else None

    now = datetime.now(timezone.utc)
    today = now.replace(hour=0, minute=0, second=0, microsecond=0)
    week = today - timedelta(days=today.weekday())
    month = today.replace(day=1)
    calendar_start = min(today, week, month)
    calendar = _integrate(calendar_start, now)
    def calendar_sum(period_start: datetime) -> float | None:
        values = [point["energy_kwh"] for point in calendar["points"] if point["time"] >= period_start]
        return sum(values) if values else None
    today_energy = calendar_sum(today)
    week_energy = calendar_sum(week)
    month_energy = calendar_sum(month)

    trend_window, _ = _trend_window(span.total_seconds())
    trends = _electrical_series(start, end, trend_window)
    trend_modes = _production_fractions(start, end, trend_window)
    cumulative = 0.0
    energy_points = iter(selected["points"])
    next_energy = next(energy_points, None)
    trend_result = []
    for row in trends:
        timestamp = row.pop("time")
        while next_energy is not None and next_energy["time"] <= timestamp:
            cumulative += next_energy["energy_kwh"]
            next_energy = next(energy_points, None)
        trend_result.append({"time": timestamp.isoformat(), **row, "cumulative_energy_kwh": cumulative, "production_fraction": trend_modes.get(timestamp)})

    latest = _last_values()
    latest_power = latest.get(POWER_FIELD)
    stale = latest_power is None or now - latest_power["time"] > timedelta(minutes=5)
    energy_counter = latest.get(ENERGY_COUNTER_FIELD)
    return {
        "machine_id": machine_id,
        "period_start": start.isoformat(),
        "period_end": end.isoformat(),
        "energy_method": "integrated_net_power",
        "power_unit": "kW",
        "energy_unit": "kWh",
        "energiebedarf_assessment": "unusable_constant_zero" if energy_counter and energy_counter["value"] == 0 else "not_verified_as_cumulative",
        "price_eur_per_kwh": price,
        "current_power_kw": max(0.0, latest_power["value"]) if latest_power else None,
        "current_power_timestamp": latest_power["time"].isoformat() if latest_power else None,
        "current_power_stale": stale,
        "energy_today_kwh": today_energy,
        "energy_week_kwh": week_energy,
        "energy_month_kwh": month_energy,
        "selected_energy_kwh": energy,
        "average_operating_power_kw": average_operating_power,
        "peak_power_kw": max(powers) if powers else None,
        "cycle_count": cycles,
        "energy_per_cycle_kwh": kwh_per_cycle,
        "idle_energy_kwh": selected["idle_energy_kwh"],
        "production_energy_kwh": selected["production_energy_kwh"],
        "idle_energy_percent": classified,
        "selected_cost_eur": energy * price if energy is not None and price is not None else None,
        "cost_per_cycle_eur": kwh_per_cycle * price if kwh_per_cycle is not None and price is not None else None,
        "baseline_energy_per_cycle_kwh": baseline_kwh,
        "baseline_difference_percent": baseline_difference,
        "trend": trend_result,
        "energy_buckets": _bucket_points(selected["points"], span.total_seconds(), price),
    }
