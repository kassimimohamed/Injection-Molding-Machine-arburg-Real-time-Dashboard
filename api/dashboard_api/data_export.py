"""Read-only exports for InfluxDB process samples and PostgreSQL cycle data."""

from __future__ import annotations

import csv
import io
import os
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import psycopg
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from influxdb_client import Dialect, InfluxDBClient
from openpyxl import Workbook
from psycopg import sql
from pydantic import BaseModel, Field, model_validator
from dotenv import load_dotenv


router = APIRouter(prefix="/api/v1/data-export", tags=["data-export"])

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

DATABASE_URL = os.getenv("DATABASE_URL")
INFLUXDB_URL = os.getenv("INFLUXDB_URL", "http://host.docker.internal:8086")
INFLUXDB_ORG = os.getenv("INFLUXDB_ORG", "pdm")
INFLUXDB_BUCKET = os.getenv("INFLUXDB_BUCKET_EXPERT", "arburg_expert")
INFLUXDB_MEASUREMENT = os.getenv("INFLUXDB_MEASUREMENT", "arburg_machine_data")
INFLUXDB_TOKEN = os.getenv("INFLUXDB_TOKEN", "")
_INFLUX_FIELD_CACHE: tuple[float, list[dict[str, str]]] | None = None
_INFLUX_FIELD_CACHE_SECONDS = 300


class ExportRequest(BaseModel):
    machine_id: str = Field(default="arburg_01", min_length=1, max_length=64)
    source: str = Field(pattern="^(influx_raw|postgres_cycles)$")
    start: datetime
    end: datetime
    fields: list[str] = Field(min_length=1, max_length=200)
    format: str = Field(default="csv", pattern="^(csv|xlsx|parquet)$")
    preview_limit: int = Field(default=20, ge=1, le=100)

    @model_validator(mode="after")
    def validate_period(self):
        if self.end <= self.start:
            raise ValueError("Das Ende muss nach dem Beginn liegen.")
        if self.source == "postgres_cycles" and self.format == "parquet":
            raise ValueError("Für Zyklusdaten sind CSV und XLSX verfügbar.")
        if self.source == "influx_raw" and self.format == "xlsx":
            raise ValueError("Für Rohdaten sind CSV und Parquet verfügbar.")
        return self


def _database_connection():
    if not DATABASE_URL:
        raise HTTPException(503, "DATABASE_URL ist nicht konfiguriert.")
    return psycopg.connect(DATABASE_URL, connect_timeout=5)


def _influx_frames(flux: str) -> pd.DataFrame:
    if not INFLUXDB_TOKEN:
        raise HTTPException(503, "INFLUXDB_TOKEN ist nicht konfiguriert.")
    try:
        with InfluxDBClient(
            url=INFLUXDB_URL,
            token=INFLUXDB_TOKEN,
            org=INFLUXDB_ORG,
            timeout=120_000,
        ) as client:
            result = client.query_api().query_data_frame(flux)
    except Exception as error:
        raise HTTPException(502, f"InfluxDB-Abfrage fehlgeschlagen: {error}") from error
    frames = result if isinstance(result, list) else [result]
    frames = [frame for frame in frames if isinstance(frame, pd.DataFrame) and not frame.empty]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _postgres_field_catalog() -> list[dict[str, str]]:
    with _database_connection() as connection, connection.cursor() as cursor:
        cursor.execute("""
            SELECT column_name FROM information_schema.columns
            WHERE table_schema='public' AND table_name='pdm_cycle_results'
            ORDER BY ordinal_position
        """)
        result_columns = [row[0] for row in cursor.fetchall() if row[0] != "features"]
        cursor.execute("""
            SELECT DISTINCT key, kind FROM (
                SELECT jsonb_object_keys(raw_features) AS key, 'raw_feature' AS kind
                FROM pdm_cycle_features
                UNION ALL
                SELECT jsonb_object_keys(normalized_features) AS key, 'normalized_feature' AS kind
                FROM pdm_cycle_features
            ) keys ORDER BY kind, key
        """)
        feature_rows = cursor.fetchall()
    fields = [{"name": name, "group": "Zyklusübersicht"} for name in result_columns]
    fields += [{"name": f"{kind}.{key}", "group": "Rohmerkmale" if kind == "raw_feature" else "Normalisierte Merkmale"} for key, kind in feature_rows]
    return fields


def _influx_field_catalog() -> list[dict[str, str]]:
    global _INFLUX_FIELD_CACHE
    now = time.monotonic()
    if _INFLUX_FIELD_CACHE and now - _INFLUX_FIELD_CACHE[0] < _INFLUX_FIELD_CACHE_SECONDS:
        return _INFLUX_FIELD_CACHE[1]
    flux = f'''import "influxdata/influxdb/schema"
schema.fieldKeys(
  bucket: "{INFLUXDB_BUCKET}",
  predicate: (r) => r._measurement == "{INFLUXDB_MEASUREMENT}",
  start: -10y
)'''
    frame = _influx_frames(flux)
    if frame.empty or "_value" not in frame:
        return []
    fields = [{"name": str(name), "group": "InfluxDB-Rohsignale"} for name in sorted(frame["_value"].dropna().unique())]
    _INFLUX_FIELD_CACHE = (now, fields)
    return fields


@router.get("/fields")
def export_fields(source: str):
    if source == "influx_raw":
        return {"source": source, "fields": _influx_field_catalog()}
    if source == "postgres_cycles":
        return {"source": source, "fields": _postgres_field_catalog()}
    raise HTTPException(422, "Unbekannte Datenquelle.")


def _influx_query(request: ExportRequest, suffix: str = "") -> str:
    catalog = {item["name"] for item in _influx_field_catalog()}
    selected = list(dict.fromkeys(request.fields))
    invalid = [field for field in selected if field not in catalog]
    if invalid:
        raise HTTPException(422, f"Unbekannte InfluxDB-Felder: {', '.join(invalid)}")
    field_predicate = " or ".join(
        f'r._field == "{field.replace(chr(92), chr(92) * 2).replace(chr(34), chr(92) + chr(34))}"'
        for field in selected
    )
    return f'''from(bucket: "{INFLUXDB_BUCKET}")
  |> range(start: time(v: "{request.start.isoformat()}"), stop: time(v: "{request.end.isoformat()}"))
  |> filter(fn: (r) => r._measurement == "{INFLUXDB_MEASUREMENT}")
  |> filter(fn: (r) => {field_predicate})
  |> keep(columns: ["_time", "_field", "_value", "chart", "machine_cycle"])
  {suffix}'''


def _load_influx(request: ExportRequest, limit: int | None = None) -> pd.DataFrame:
    suffix = f"|> limit(n: {limit})" if limit is not None else ""
    frame = _influx_frames(_influx_query(request, suffix))
    if frame.empty:
        return pd.DataFrame(columns=["zeit", "parameter", "wert", "messgrafik", "maschinenzyklus"])
    rename = {"_time": "zeit", "_field": "parameter", "_value": "wert", "chart": "messgrafik", "machine_cycle": "maschinenzyklus"}
    result = frame[[column for column in rename if column in frame]].rename(columns=rename)
    return result.sort_values([column for column in ("zeit", "parameter") if column in result], kind="stable")


def _count_influx(request: ExportRequest) -> int:
    frame = _influx_frames(_influx_query(request, '|> group() |> count(column: "_value")'))
    if frame.empty or "_value" not in frame:
        return 0
    return int(frame["_value"].fillna(0).sum())


def _stream_influx_csv(request: ExportRequest, batch_rows: int = 5000):
    """Stream raw InfluxDB records without buffering the complete result.

    Liest die CSV-Antwort von InfluxDB direkt (ohne FluxRecord-Objekte je Wert) und sendet Blöcke zu batch_rows Zeilen.
    """
    flux = _influx_query(request)
    if not INFLUXDB_TOKEN:
        raise HTTPException(503, "INFLUXDB_TOKEN ist nicht konfiguriert.")
    columns = ["_time", "_field", "_value", "chart", "machine_cycle"]

    def generate():
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(["zeit", "parameter", "wert", "messgrafik", "maschinenzyklus"])
        yield ("\ufeff" + output.getvalue()).encode("utf-8")
        output.seek(0)
        output.truncate(0)
        with InfluxDBClient(url=INFLUXDB_URL, token=INFLUXDB_TOKEN, org=INFLUXDB_ORG, timeout=600_000) as client:
            response = client.query_api().query_raw(flux, dialect=Dialect(header=True, annotations=[]))
            index: list[int | None] | None = None
            pending = 0
            for row in csv.reader(_split_lines(response)):
                if not row or not any(row):
                    index = None                     # Leerzeile trennt Tabellen; nächste Zeile ist wieder Kopfzeile
                    continue
                if index is None:
                    index = [row.index(column) if column in row else None for column in columns]
                    continue
                writer.writerow(["" if i is None else row[i] for i in index])
                pending += 1
                if pending >= batch_rows:
                    yield output.getvalue().encode("utf-8")
                    output.seek(0)
                    output.truncate(0)
                    pending = 0
            response.release_conn()
        if pending:
            yield output.getvalue().encode("utf-8")

    return generate()


def _split_lines(response):
    """Zeilen aus der gestreamten HTTP-Antwort (Blöcke können mitten in einer Zeile enden)."""
    rest = ""
    for chunk in response.stream(1 << 16):
        text = rest + chunk.decode("utf-8")
        parts = text.split("\n")
        rest = parts.pop()
        yield from (part.rstrip("\r") for part in parts)
    if rest:
        yield rest.rstrip("\r")


def _load_postgres(request: ExportRequest) -> pd.DataFrame:
    catalog = {item["name"] for item in _postgres_field_catalog()}
    selected = list(dict.fromkeys(request.fields))
    invalid = [field for field in selected if field not in catalog]
    if invalid:
        raise HTTPException(422, f"Unbekannte PostgreSQL-Felder: {', '.join(invalid)}")
    expressions = []
    needs_features = False
    for field in selected:
        if field.startswith("raw_feature."):
            needs_features = True
            key = field.removeprefix("raw_feature.")
            expressions.append(sql.SQL("f.raw_features ->> {} AS {}").format(sql.Literal(key), sql.Identifier(field)))
        elif field.startswith("normalized_feature."):
            needs_features = True
            key = field.removeprefix("normalized_feature.")
            expressions.append(sql.SQL("f.normalized_features ->> {} AS {}").format(sql.Literal(key), sql.Identifier(field)))
        else:
            expressions.append(sql.SQL("r.{} AS {}").format(sql.Identifier(field), sql.Identifier(field)))
    join = sql.SQL(" LEFT JOIN pdm_cycle_features f USING (cycle_uid)") if needs_features else sql.SQL("")
    query = sql.SQL("SELECT {} FROM pdm_cycle_results r{} WHERE r.machine_id=%s AND r.cycle_start >= %s AND r.cycle_start < %s ORDER BY r.cycle_start").format(sql.SQL(", ").join(expressions), join)
    with _database_connection() as connection, connection.cursor() as cursor:
        cursor.execute(query, (request.machine_id, request.start, request.end))
        rows = cursor.fetchall()
        columns = [column.name for column in cursor.description]
    return pd.DataFrame(rows, columns=columns)


def _load(request: ExportRequest) -> pd.DataFrame:
    return _load_influx(request) if request.source == "influx_raw" else _load_postgres(request)


@router.post("/preview")
def preview_export(request: ExportRequest):
    if request.source == "influx_raw":
        preview = _load_influx(request, request.preview_limit + 1)
        has_more = len(preview) > request.preview_limit
        preview = preview.head(request.preview_limit).copy()
        row_count = len(preview)
    else:
        frame = _load_postgres(request)
        row_count = len(frame)
        has_more = row_count > request.preview_limit
        preview = frame.head(request.preview_limit).copy()
    preview = preview.astype(object).where(pd.notna(preview), None)
    for column in preview.columns:
        preview[column] = preview[column].map(lambda value: value.isoformat() if isinstance(value, (datetime, pd.Timestamp)) else value)
    return {"row_count": row_count, "has_more": has_more, "columns": list(preview.columns), "rows": preview.to_dict(orient="records")}


@router.post("/download")
def download_export(request: ExportRequest):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = "rohdaten_influxdb" if request.source == "influx_raw" else "zyklusdaten_postgresql"
    filename = f"{base}_{stamp}.{request.format}"
    if request.source == "influx_raw":
        return StreamingResponse(
            _stream_influx_csv(request),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    frame = _load_postgres(request)
    if request.format == "csv":
        output = io.StringIO()
        frame.to_csv(output, index=False, quoting=csv.QUOTE_MINIMAL)
        content = output.getvalue().encode("utf-8-sig")
        media_type = "text/csv; charset=utf-8"
    elif request.format == "xlsx":
        workbook = Workbook(write_only=True)
        sheet = workbook.create_sheet("Zyklusdaten")
        sheet.append(list(frame.columns))
        for row in frame.itertuples(index=False, name=None):
            sheet.append([
                value.isoformat() if isinstance(value, (datetime, pd.Timestamp)) else value
                for value in row
            ])
        binary = io.BytesIO()
        workbook.save(binary)
        content = binary.getvalue()
        media_type = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    else:
        binary = io.BytesIO()
        try:
            frame.to_parquet(binary, index=False)
        except ImportError as error:
            raise HTTPException(503, "Parquet-Unterstützung ist im API-Container nicht installiert.") from error
        content = binary.getvalue()
        media_type = "application/octet-stream"
    return StreamingResponse(iter([content]), media_type=media_type, headers={"Content-Disposition": f'attachment; filename="{filename}"'})
