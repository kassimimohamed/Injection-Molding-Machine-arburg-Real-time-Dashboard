"""OPC UA to InfluxDB acquisition service for the ARBURG PdM pipeline."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Any

import requests
from influxdb_client import InfluxDBClient, Point, WriteOptions
from influxdb_client.client.write_api import SYNCHRONOUS
from opcua import Client


# =============================================================================
# General configuration
# =============================================================================

LOG = logging.getLogger("arburg-opcua-collector")

INTERVAL_MS = int(
    os.getenv(
        "OPCUA_SNAPSHOT_INTERVAL_MS",
        "25",
    )
)

INTERVAL_S = INTERVAL_MS / 1000.0

MESSGRAFIK_SUBSCRIPTION_INTERVAL_MS = 500

# Lesefehler in Folge, ab denen die Verbindung als verloren gilt und neu aufgebaut wird
MAX_RECOVERY_FAILURES = 3
# Größere Abweichung der Maschinenuhr: Kurven auf die Rechneruhr verschieben (siehe align_to_receiver_clock)
MACHINE_CLOCK_TOLERANCE_S = 120.0

MESSGRAFIK_RECOVERY_READ_INTERVAL_S = float(
    os.getenv(
        "OPCUA_MESSGRAFIK_RECOVERY_READ_INTERVAL_S",
        "1",
    )
)

MESSGRAFIK_METADATA_MEASUREMENT = "arburg_messgrafik_metadata"

MESSGRAFIK_COMPLETION_WAIT_S = float(
    os.getenv(
        "OPCUA_MESSGRAFIK_COMPLETION_WAIT_S",
        "5",
    )
)

MESSGRAFIK_INFLUX_VISIBILITY_BUFFER_S = float(
    os.getenv(
        "OPCUA_MESSGRAFIK_INFLUX_VISIBILITY_BUFFER_S",
        "2",
    )
)

MESSGRAFIK_FINALIZE_QUIET_S = float(
    os.getenv(
        "OPCUA_MESSGRAFIK_FINALIZE_QUIET_S",
        "90",
    )
)

MESSGRAFIK_CLOCK_UTC_OFFSET_HOURS = float(
    os.getenv(
        "OPCUA_MESSGRAFIK_CLOCK_UTC_OFFSET_HOURS",
        "1",
    )
)

MEASUREMENT = os.getenv(
    "INFLUXDB_MEASUREMENT",
    "arburg_machine_data",
)

HOST_BUCKET = os.getenv(
    "INFLUXDB_BUCKET_HOST",
    "arburg_host_computer",
)

EXPERT_BUCKET = os.getenv(
    "INFLUXDB_BUCKET_EXPERT",
    "arburg_expert",
)


# =============================================================================
# HOST COMPUTER
#
# Primary acquisition source.
#
# IMPORTANT:
# The machine must be configured for the expanded host-computer address space.
# The username is still "host_computer".
# =============================================================================


# -----------------------------------------------------------------------------
# Scalar process/context values
#
# High-speed signals belonging to Messgrafik 1/2/3 are deliberately NOT here.
# -----------------------------------------------------------------------------

HOST_SCALAR_NODES = {
    # Prozessgrößen der Modellmerkmale
    "ns=2;i=140842": "influx_zykluszeit_istwert_s",
    "ns=2;i=202732": "influx_dosierzeit_s",
    "ns=2;i=232182": "influx_werkzeugsicherungszeit_s",
    "ns=2;i=115002": "influx_oeltemperatur_degc",
    "ns=2;i=207872": "influx_temperaturen_heizzone_5_degc",
    "ns=2;i=23012": "netzspannung_istwert",

    # Einstellwerte (Rezeptur)
    "ns=2;i=201092": "influx_einspritzstrom_2_cm3_per_s",
    "ns=2;i=201292": "influx_nachdruckhoehe_1_bar",
    "ns=2;i=201332": "influx_nachdruckhoehe_2_bar",
    "ns=2;i=201202": "influx_nachdruckzeit_s",
    "ns=2;i=201842": "influx_restkuehlzeit_s",

    # Zyklus / Betriebsart
    # Object 380280 = operating mode, Value = X + 2 = 380282
    "ns=2;i=380282": "influx_betriebsart_maschine",
    "ns=2;i=238982": "Zyklenzaehler_Maschine",

    # Zähler und Betriebsstunden (Produktionskennzahlen, Wartung)
    "ns=2;i=117562": "maschinenzyklen",
    "ns=2;i=117572": "betriebsstunden_pumpe",
    "ns=2;i=117582": "betriebsstunden_automatik",
    "ns=2;i=117592": "betriebsstunden_halbautomatik",
    "ns=2;i=117602": "betriebsstunden_robotersystem",

    # Elektrische Werte (Energie)
    "ns=2;i=23002": "netzleistung_istwert",
    "ns=2;i=738802": "zwischenkreisspannung_istwert",
    "ns=2;i=738812": "effektivstrom_netz_istwert",
    "ns=2;i=692442": "energiebedarf",

    # Maschinenzustand laut ARBURG-Dokumentation (Objekt X, Wert X + 2)
    "ns=2;i=380212": "machine_status",
    "ns=2;i=380222": "machine_activity",
    "ns=2;i=382172": "machine_sequence_activity",
    "ns=2;i=142032": "machine_drive_status",
    "ns=2;i=380312": "machine_heating_status",
    # Robotersystem (nur verfügbar, wenn die Maschine damit ausgestattet ist)
    "ns=2;i=382142": "robot_operating_mode",
    "ns=2;i=382152": "robot_activity",
}

# Meldungen, Alarme und Wartungsprotokolle: keine Zahlenwerte, werden als JSON-Ereignisse gespeichert
HOST_EVENT_NODES = {
    "ns=2;i=167633": "machine_maintenance_last",       # Wartungsprotokoll Maschine (Objekt 167630, Last = X + 3)
    "ns=2;i=305663": "robot_maintenance_last",         # Wartungsprotokoll Roboter (Objekt 305660)
    "ns=2;i=72573": "alarm_protocol_last",             # Alarmprotokoll (Objekt 72570)
    "ns=2;i=596692": "machine_messages",               # aktuelle Maschinenmeldungen
    "ns=2;i=596702": "machine_messages_chronological", # Meldungen in zeitlicher Reihenfolge
    "ns=2;i=20702": "machine_message_line",            # aktuelle Meldezeile
    "ns=2;i=421162": "standstill_alarm",               # Alarm, der den Stillstand ausgelöst hat
}
EVENT_MEASUREMENT = "arburg_machine_events"

# Sollwert Zylinderheizzone 5: Knoten-ID ist nicht dokumentiert und wird per Umgebungsvariable gesetzt.
HEATER_SETPOINT_NODE = os.getenv("OPCUA_HEATER_SETPOINT_NODE", "").strip()
if HEATER_SETPOINT_NODE:
    HOST_SCALAR_NODES[HEATER_SETPOINT_NODE] = "heizzone_5_setpoint_degc"

# Einstellwerte, die beim Zyklusstart (Zählerwechsel) als Momentaufnahme gespeichert werden
SETPOINT_FIELDS = [
    "heizzone_5_setpoint_degc",
    "influx_nachdruckhoehe_1_bar",
    "influx_nachdruckhoehe_2_bar",
    "influx_nachdruckzeit_s",
    "influx_restkuehlzeit_s",
    "influx_einspritzstrom_2_cm3_per_s",
]
SETPOINT_MEASUREMENT = "arburg_cycle_setpoints"


# =============================================================================
# Messgrafik
#
# ARBURG documented chart objects:
#
# Graph 1 object = 142910 -> Value 142912
# Graph 2 object = 144480 -> Value 144482
# Graph 3 object = 573860 -> Value 573862
# Graph 4 object = 574060 -> Value 574062
#
# Graph 3 Value 573862 is already machine-confirmed.
# =============================================================================

MEASUREMENT_CHART_NODES = {
    "ns=2;i=142912": "messgrafik_1",
    "ns=2;i=144482": "messgrafik_2",
    "ns=2;i=573862": "messgrafik_3",
}


# =============================================================================
# Desired high-speed signals
#
# These 10 signals are intentionally removed from HOST_SCALAR_NODES.
# They are supplied by Messgrafik 1/2/3.
# =============================================================================

CHART_POSITION_FIELDS = {
    "messgrafik_1": [
        "einspritzdruck_ist_bar",
        "schneckenvolumen_ist_cm3",
        "auswerferweg_ist_mm",
        "einspritzstrom_ist_cm3_per_s",
    ],

    "messgrafik_2": [
        "werkzeuggeschwindigkeit_ist_mm_per_s",
        "auswerfergeschwindigkeit_ist_mm_per_s",
        "werkzeugkraft_ist_kn",
        "werkzeugweg_ist_mm",
    ],

    "messgrafik_3": [
        "druckmesssystem_3_ist_bar",
        "temperaturmesssystem_5_ist_degc",
    ],

    "messgrafik_4": [],
}


# Known internal curve NodeIDs.
#
# Graph 3 internal IDs are already confirmed from the machine.
#
# The previous scalar IDs for Graph 1/2 are retained here only as
# identifiers that may appear inside the structured packet.
# They are NOT subscribed to as scalar signals anymore.

CURVE_FIELD_BY_INTERNAL_ID = {
    # Messgrafik 1
    201722: "einspritzdruck_ist_bar",
    201732: "schneckenvolumen_ist_cm3",
    37962: "auswerferweg_ist_mm",
    201692: "einspritzstrom_ist_cm3_per_s",

    # Messgrafik 2
    231922: "werkzeuggeschwindigkeit_ist_mm_per_s",
    34012: "auswerfergeschwindigkeit_ist_mm_per_s",
    318942: "werkzeugkraft_ist_kn",
    235662: "werkzeugweg_ist_mm",

    # Messgrafik 3 - machine confirmed
    643562: "druckmesssystem_3_ist_bar",
    643582: "temperaturmesssystem_5_ist_degc",
}


VALUE_RANGES = {
    # Reject known invalid OPC sentinel.
    "temperaturmesssystem_5_ist_degc": (
        -20.0,
        200.0,
    ),
}


# Temporary single-session architecture.
CURRENT_SCALAR_NODES = dict(HOST_SCALAR_NODES)


# =============================================================================
# Helpers
# =============================================================================


def safe_json_value(value: Any) -> Any:
    """Convert OPC-UA values into JSON-serialisable Python values."""

    if hasattr(value, "Value"):
        return safe_json_value(value.Value)

    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(
                tzinfo=timezone.utc
            )
        return value.isoformat()

    if isinstance(value, (list, tuple)):
        return [
            safe_json_value(item)
            for item in value
        ]

    if isinstance(value, dict):
        return {
            str(key): safe_json_value(item)
            for key, item in value.items()
        }

    if isinstance(
        value,
        (
            str,
            int,
            float,
            bool,
            type(None),
        ),
    ):
        return value

    return str(value)


# =============================================================================
# OPC handler
# =============================================================================


class ChangeHandler:
    def __init__(
        self,
        source: str,
        scalar_nodes: dict[str, str],
        chart_nodes: dict[str, str] | None = None,
        event_nodes: dict[str, str] | None = None,
    ) -> None:

        self.source = source

        self.scalar_nodes = scalar_nodes
        self.event_nodes = event_nodes or {}
        self.events: list[dict] = []
        self.chart_nodes = (
            chart_nodes or {}
        )

        self.values: dict[str, float] = {}

        self.curves: list[dict] = []

        self.curve_keys: set[tuple[str, datetime, int, float]] = set()

        self.lock = threading.Lock()

    # -------------------------------------------------------------------------
    # OPC data-change callback
    # -------------------------------------------------------------------------

    def datachange_notification(
        self,
        node,
        value,
        _data,
    ) -> None:

        node_id = node.nodeid.to_string()

        # ---------------------------------------------------------------------
        # Structured Messgrafik
        # ---------------------------------------------------------------------

        chart_name = self.chart_nodes.get(
            node_id
        )

        if chart_name is not None:

            curve = self._parse_structured_curves(
                chart_name,
                value,
            )

            if curve is not None and self.queue_curve(curve):

                LOG.info(
                    "[%s] %s received: "
                    "%s samples at %.4fs | fields=%s | internal_ids=%s",
                    self.source,
                    chart_name,
                    curve["sample_count"],
                    curve["sample_interval_s"],
                    list(
                        curve["curves"].keys()
                    ),
                    curve["internal_ids"],
                )

            return

        # ---------------------------------------------------------------------
        # Meldungen, Alarme, Wartungsprotokolle
        # ---------------------------------------------------------------------

        event_name = self.event_nodes.get(node_id)
        if event_name is not None:
            with self.lock:
                self.events.append({
                    "source": self.source,
                    "event_type": event_name,
                    "node_id": node_id,
                    "time": datetime.now(timezone.utc),
                    "value": safe_json_value(value),
                })
            LOG.info("[%s] Event received: %s", self.source, event_name)
            return

        # ---------------------------------------------------------------------
        # Normal scalar node
        # ---------------------------------------------------------------------

        field = self.scalar_nodes.get(
            node_id
        )

        if field is None:
            return

        try:
            numeric = float(value)

        except (
            TypeError,
            ValueError,
        ):
            return

        bounds = VALUE_RANGES.get(
            field
        )

        if (
            bounds
            and not (
                bounds[0]
                <= numeric
                <= bounds[1]
            )
        ):
            return

        with self.lock:
            self.values[field] = round(
                numeric,
                4,
            )

    # -------------------------------------------------------------------------
    # Snapshot scalar values
    # -------------------------------------------------------------------------

    def snapshot(
        self,
    ) -> dict[str, float]:

        with self.lock:
            return dict(
                self.values
            )

    # -------------------------------------------------------------------------
    # Pop charts
    # -------------------------------------------------------------------------

    def pop_events(self) -> list[dict]:
        with self.lock:
            events, self.events = self.events, []
        return events

    def queue_curve(self, curve: dict) -> bool:
        """Queue one structured chart packet unless it was already observed."""

        key = (
            curve["chart_name"],
            curve["cycle_start"],
            int(curve["sample_count"]),
            float(curve["sample_interval_s"]),
        )
        with self.lock:
            if key in self.curve_keys:
                return False
            self.curve_keys.add(key)
            self.curves.append(curve)
            if len(self.curve_keys) > 300:
                retained = sorted(
                    self.curve_keys,
                    key=lambda item: item[1],
                    reverse=True,
                )[:150]
                self.curve_keys = set(retained)
        return True

    def pop_curves(
        self,
    ) -> list[dict]:

        with self.lock:

            curves = self.curves

            self.curves = []

        return curves

    # -------------------------------------------------------------------------
    # OPC variant unwrap
    # -------------------------------------------------------------------------

    @staticmethod
    def _unwrap(
        value,
    ):

        return (
            value.Value
            if hasattr(
                value,
                "Value",
            )
            else value
        )

    # -------------------------------------------------------------------------
    # Parse ARBURG structured Messgrafik
    # -------------------------------------------------------------------------

    def _parse_structured_curves(
        self,
        chart_name: str,
        payload,
    ) -> dict | None:

    # Subscription notifications return OPC UA Variant objects.
    # Unwrap them before parsing the structured Messgrafik packet.
        if not isinstance(payload, (list, tuple)):
            LOG.warning(
                "[%s] %s returned unsupported payload",
                self.source,
                chart_name,
            )
            return None

        values = [
            self._unwrap(item)
            for item in payload
        ]

        # A structured Messgrafik packet needs at least its 8 header fields.
        if len(values) < 8:
            LOG.warning(
                "[%s] %s returned unsupported payload",
                self.source,
                chart_name,
            )
            return None

        try:
            chart_complete = bool(values[1])
            trigger_delay_s = float(values[2])
            sample_interval_s = float(values[3])
            curve_count = int(values[4])
            sample_count = int(values[5])
            cycle_start = values[6]

        except (TypeError, ValueError, IndexError):
            LOG.warning(
                "[%s] %s header could not be parsed",
                self.source,
                chart_name,
            )
            return None

        # Ignore incomplete or empty cached Messgrafik packets.
        if (
            not chart_complete
            or not isinstance(cycle_start, datetime)
            or sample_interval_s <= 0
            or curve_count <= 0
            or sample_count <= 0
        ):
            return None

        if cycle_start.tzinfo is None:
            cycle_start = (
                cycle_start.replace(
                    tzinfo=timezone(
                        timedelta(
                            hours=MESSGRAFIK_CLOCK_UTC_OFFSET_HOURS
                        )
                    )
                )
                .astimezone(timezone.utc)
            )

        event_codes_raw = values[7]
        event_codes: list[int] = []
        if isinstance(event_codes_raw, (list, tuple)):
            for event_code in event_codes_raw:
                try:
                    event_codes.append(int(self._unwrap(event_code)))
                except (TypeError, ValueError):
                    LOG.warning(
                        "[%s] %s contains an invalid Messgrafik event code",
                        self.source,
                        chart_name,
                    )

        # ARBURG gives:
        #
        # 0 version
        # 1 complete
        # 2 trigger delay
        # 3 sampling interval
        # 4 number curves
        # 5 number plotting points
        # 6 cycle timestamp
        # 7 events
        #
        # Then for each curve:
        # designation
        # internal NodeID
        # Float[] samples

        curves: dict[
            str,
            list[float | None],
        ] = {}

        internal_ids: list[int] = []

        configured_fields = (
            CHART_POSITION_FIELDS.get(
                chart_name,
                [],
            )
        )

        cursor = 8

        curve_position = 0

        while (
            cursor + 2
            < len(values)
            and curve_position < curve_count
        ):

            designation = values[
                cursor
            ]

            internal_raw = values[
                cursor + 1
            ]

            samples = values[
                cursor + 2
            ]

            cursor += 3

            try:
                internal_id = int(
                    internal_raw
                )

            except (
                TypeError,
                ValueError,
            ):
                curve_position += 1
                continue

            if not isinstance(
                samples,
                (
                    list,
                    tuple,
                ),
            ):
                curve_position += 1
                continue

            internal_ids.append(
                internal_id
            )

            # -------------------------------------------------------------
            # First preference:
            # identify curve from the internal NodeID.
            # -------------------------------------------------------------

            field = (
                CURVE_FIELD_BY_INTERNAL_ID.get(
                    internal_id
                )
            )

            # -------------------------------------------------------------
            # Second preference:
            # known fixed chart configuration / curve position.
            # -------------------------------------------------------------

            if (
                field is None
                and curve_position
                < len(
                    configured_fields
                )
            ):
                field = configured_fields[
                    curve_position
                ]

            # -------------------------------------------------------------
            # Unknown curve:
            # keep it rather than throwing information away.
            # -------------------------------------------------------------

            if field is None:
                field = (
                    f"{chart_name}"
                    f"_node_{internal_id}"
                )

            numeric_samples: list[
                float | None
            ] = []

            for sample in samples[
                :sample_count
            ]:

                try:
                    numeric = float(
                        self._unwrap(
                            sample
                        )
                    )

                except (
                    TypeError,
                    ValueError,
                ):
                    numeric = None

                bounds = VALUE_RANGES.get(
                    field
                )

                if (
                    numeric is not None
                    and bounds
                    and not (
                        bounds[0]
                        <= numeric
                        <= bounds[1]
                    )
                ):
                    numeric = None

                numeric_samples.append(
                    numeric
                )

            curves[field] = (
                numeric_samples
            )

            LOG.debug(
                "[%s] %s curve %s: "
                "designation=%s internal_node=%s field=%s",
                self.source,
                chart_name,
                curve_position + 1,
                designation,
                internal_id,
                field,
            )

            curve_position += 1

        if not curves:
            return None

        return {
            "chart_name": chart_name,
            "chart_complete": chart_complete,
            "trigger_delay_s": (
                trigger_delay_s
            ),
            "cycle_start": cycle_start,
            "sample_interval_s": (
                sample_interval_s
            ),
            "sample_count": (
                sample_count
            ),
            "internal_ids": (
                internal_ids
            ),
            "event_codes": event_codes,
            "curves": curves,
        }


# =============================================================================
# FastAPI notification
# =============================================================================


def notify_completed_cycle(
    machine_cycle: int,
    observed_at: datetime | None = None,
    source: str = "expert",
) -> dict:
    """Abgeschlossenen Zyklus an die API melden; wiederholt, solange die Daten noch nicht lesbar sind."""

    url = os.getenv("PDM_PROCESS_URL", "http://api:8000/api/cycles/process")
    payload = {
        "machine_cycle": int(machine_cycle),
        "observed_at": (observed_at or datetime.now(timezone.utc)).isoformat(),
        "source": source,
    }
    response = None
    for attempt in range(10):
        headers = {"x-api-key": os.environ["PDM_API_KEY"]} if os.getenv("PDM_API_KEY") else {}
        response = requests.post(url, json=payload, headers=headers, timeout=600)
        if response.status_code not in {422, 503}:
            break
        if attempt < 9:
            LOG.warning("API rejected cycle %s temporarily: status=%s; retrying in 2 s", machine_cycle, response.status_code)
            time.sleep(2)
    assert response is not None
    if not response.ok:
        LOG.error("API rejected cycle %s: status=%s body=%s", machine_cycle, response.status_code, response.text)
    response.raise_for_status()
    LOG.info("Completed cycle %s sent to API", machine_cycle)
    return response.json()


# =============================================================================
# Influx helpers
# =============================================================================


def create_influx_client(
) -> InfluxDBClient:

    return InfluxDBClient(
        url=os.environ[
            "INFLUXDB_URL"
        ],
        token=os.environ[
            "INFLUXDB_TOKEN"
        ],
        org=os.environ[
            "INFLUXDB_ORG"
        ],
    )


def write_scalar_snapshot(
    writer,
    bucket: str,
    fields: dict[str, float],
    source: str,
    at: datetime | None = None,
) -> None:

    if not fields:
        return

    point = (
        Point(MEASUREMENT)
        .tag(
            "opc_source",
            source,
        )
        .time(
            at or datetime.now(
                timezone.utc
            )
        )
    )

    for field, value in (
        fields.items()
    ):

        point = point.field(
            field,
            float(value),
        )

    writer.write(
        bucket=bucket,
        org=os.environ[
            "INFLUXDB_ORG"
        ],
        record=point,
    )


def write_events(writer, bucket: str, events: list[dict]) -> None:
    """Meldungen und Alarme als JSON-Ereignisse speichern (Messung arburg_machine_events)."""
    for event in events:
        point = (
            Point(EVENT_MEASUREMENT)
            .tag("opc_source", event["source"])
            .tag("event_type", event["event_type"])
            .tag("node_id", event["node_id"])
            .field("payload_json", json.dumps(event["value"], ensure_ascii=False, default=str))
            .time(event["time"])
        )
        writer.write(bucket=bucket, org=os.environ["INFLUXDB_ORG"], record=point)


def write_cycle_setpoints(
    writer,
    bucket: str,
    machine_cycle: int,
    values: dict[str, float],
    at: datetime,
    source: str,
) -> None:
    """Einstellwerte im Moment des Zyklusstarts (Zählerwechsel) für genau diesen Zyklus speichern."""

    point = (
        Point(SETPOINT_MEASUREMENT)
        .tag("opc_source", source)
        .tag("machine_cycle", str(machine_cycle))
        .time(at)
    )
    for field in SETPOINT_FIELDS:
        if values.get(field) is not None:
            point = point.field(field, float(values[field]))
    writer.write(bucket=bucket, org=os.environ["INFLUXDB_ORG"], record=point)


def curve_end(curve: dict) -> datetime:
    """Zeitpunkt des letzten Abtastwerts nach der Maschinenuhr."""
    return (
        curve["cycle_start"]
        + timedelta(seconds=curve["trigger_delay_s"])
        + timedelta(seconds=(curve["sample_count"] - 1) * curve["sample_interval_s"])
    )


def align_to_receiver_clock(machine_cycle: int, curves: dict[str, dict]) -> dict[str, dict]:
    """Kurven auf die Uhr des Rechners verschieben, wenn die Maschinenuhr falsch geht.

    Die Kurven tragen den Zeitstempel der Maschinenuhr, Einstellwerte und Prozessgrößen den des Rechners. Weicht die
    Maschinenuhr um mehr als MACHINE_CLOCK_TOLERANCE_S ab, findet die API sonst Kurven und Einstellwerte nicht im selben
    Zeitfenster. Alle Kurven des Zyklus werden um denselben Betrag verschoben (Abstände untereinander bleiben gleich);
    Bezug: Empfang des letzten Pakets = letzter Abtastwert.
    """
    received = [c["received_at"] for c in curves.values() if c.get("received_at")]
    if not received:
        return curves
    offset = max(received) - max(curve_end(c) for c in curves.values())
    if abs(offset.total_seconds()) <= MACHINE_CLOCK_TOLERANCE_S:
        return curves
    LOG.warning(
        "Maschinenuhr weicht um %.0f s ab: Kurven von Zyklus %s auf die Rechneruhr verschoben",
        offset.total_seconds(), machine_cycle,
    )
    return {name: {**c, "cycle_start": c["cycle_start"] + offset} for name, c in curves.items()}


def write_curve(
    writer,
    bucket: str,
    machine_cycle: int,
    curve: dict,
    source: str,
) -> int:

    points = []

    # Prefer the timestamp contained in the ARBURG chart itself.
    #
    # ARBURG documentation explicitly provides:
    # cycle start + trigger delay + sampling interval.

    first_sample_time = (
        curve["cycle_start"]
        + timedelta(
            seconds=curve[
                "trigger_delay_s"
            ]
        )
    )

    event_codes = curve.get("event_codes", [])
    metadata_point = (
        Point(MESSGRAFIK_METADATA_MEASUREMENT)
        .tag("opc_source", source)
        .tag("chart", curve["chart_name"])
        .tag("machine_cycle", str(machine_cycle))
        .time(first_sample_time)
        .field("Zyklenzaehler_Maschine", float(machine_cycle))
        .field("trigger_delay_s", float(curve["trigger_delay_s"]))
        .field("sample_interval_s", float(curve["sample_interval_s"]))
        .field("sample_count", int(curve["sample_count"]))
        .field("event_code_count", len(event_codes))
        .field("event_codes_json", json.dumps(event_codes))
    )
    writer.write(
        bucket=bucket,
        org=os.environ["INFLUXDB_ORG"],
        record=metadata_point,
    )

    for index in range(
        curve["sample_count"]
    ):

        point = (
            Point(
                MEASUREMENT
            )
            .tag(
                "opc_source",
                source,
            )
            .tag(
                "chart",
                curve[
                    "chart_name"
                ],
            )
            .tag(
                "machine_cycle",
                str(machine_cycle),
            )
            .time(
                first_sample_time
                + timedelta(
                    seconds=(
                        index
                        * curve[
                            "sample_interval_s"
                        ]
                    )
                )
            )
            .field(
                "Zyklenzaehler_Maschine",
                float(
                    machine_cycle
                ),
            )
        )

        has_value = False

        for (
            field,
            samples,
        ) in curve[
            "curves"
        ].items():

            value = (
                samples[index]
                if index
                < len(samples)
                else None
            )

            if value is None:
                continue

            point = point.field(
                field,
                float(value),
            )

            has_value = True

        if has_value:
            points.append(
                point
            )

    if points:

        writer.write(
            bucket=bucket,
            org=os.environ[
                "INFLUXDB_ORG"
            ],
            record=points,
        )

    return len(points)


# =============================================================================
# OPC connection helpers
# =============================================================================


def create_opc_client(
    endpoint: str,
    username: str,
    password: str,
) -> Client:

    client = Client(
        endpoint,
        timeout=10,
    )

    if username:
        client.set_user(
            username
        )

    if password:
        client.set_password(
            password
        )

    return client


# =============================================================================
# Main acquisition
# =============================================================================


def run() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    logging.getLogger("opcua").setLevel(logging.WARNING)

    endpoint = os.getenv(
        "OPCUA_ENDPOINT",
        "opc.tcp://<machine-ip>:4880/Arburg",
    )
    username = os.getenv("OPCUA_USERNAME", "expert")
    password = os.getenv("OPCUA_PASSWORD", "")
    bucket = os.getenv("INFLUXDB_BUCKET_EXPERT", "arburg_expert")

    while True:
        client = None
        scalar_subscription = None
        messgrafik_subscription = None
        influx = None
        writer = None
        messgrafik_writer = None

        try:
            influx = create_influx_client()
            writer = influx.write_api(
                write_options=WriteOptions(
                    batch_size=100,
                    flush_interval=500,
                )
            )
            # Messgrafik packets are finite cycle records. Write them
            # synchronously so scoring starts only after InfluxDB has
            # acknowledged every sample instead of merely queueing batches.
            messgrafik_writer = influx.write_api(
                write_options=SYNCHRONOUS
            )

            LOG.info(
                "Connecting single OPC UA session: user=%s endpoint=%s bucket=%s",
                username,
                endpoint,
                bucket,
            )
            client = create_opc_client(endpoint, username, password)
            client.connect()

            handler = ChangeHandler(
                source="expert",
                scalar_nodes=CURRENT_SCALAR_NODES,
                event_nodes=HOST_EVENT_NODES,
                chart_nodes=MEASUREMENT_CHART_NODES,
            )
            scalar_subscription = client.create_subscription(INTERVAL_MS, handler)
            scalar_subscribed = 0
            scalar_poll_fallback: list[tuple[str, str]] = []
            for node_id in CURRENT_SCALAR_NODES:
                try:
                    scalar_subscription.subscribe_data_change(client.get_node(node_id))
                    scalar_subscribed += 1
                except Exception as error:
                    LOG.warning("Scalar/state node %s unavailable: %s", node_id, error)
                    scalar_poll_fallback.append(
                        (node_id, CURRENT_SCALAR_NODES[node_id])
                    )

            LOG.info(
                "Scalar/state subscription: %s/%s nodes at %s ms",
                scalar_subscribed,
                len(CURRENT_SCALAR_NODES),
                INTERVAL_MS,
            )
            if scalar_poll_fallback:
                LOG.warning(
                    "Using batch-read fallback for %s scalar/state nodes",
                    len(scalar_poll_fallback),
                )

            messgrafik_subscribed = 0
            try:
                messgrafik_subscription = client.create_subscription(
                    MESSGRAFIK_SUBSCRIPTION_INTERVAL_MS,
                    handler,
                )
                for node_id in MEASUREMENT_CHART_NODES:
                    try:
                        messgrafik_subscription.subscribe_data_change(
                            client.get_node(node_id)
                        )
                        messgrafik_subscribed += 1
                    except Exception as error:
                        LOG.error("Messgrafik node %s unavailable: %s", node_id, error)
            except Exception as error:
                LOG.error("Dedicated Messgrafik subscription failed: %s", error)

            LOG.info(
                "Messgrafik subscription: %s/%s nodes at %s ms",
                messgrafik_subscribed,
                len(MEASUREMENT_CHART_NODES),
                MESSGRAFIK_SUBSCRIPTION_INTERVAL_MS,
            )

            # Meldungen und Alarme (optional; nicht jede Maschine liefert alle Knoten)
            event_subscribed = 0
            try:
                event_subscription = client.create_subscription(INTERVAL_MS, handler)
                for node_id in HOST_EVENT_NODES:
                    try:
                        event_subscription.subscribe_data_change(client.get_node(node_id))
                        event_subscribed += 1
                    except Exception as error:
                        LOG.warning("Optional message node %s unavailable: %s", node_id, error)
            except Exception as error:
                LOG.warning("Optional message subscription failed: %s", error)
            LOG.info("Message/alarm subscription: %s/%s nodes", event_subscribed, len(HOST_EVENT_NODES))

            # -----------------------------------------------------------------
            # Cycle bookkeeping.
            #
            # Cycle start/end is driven exclusively by Zyklenzaehler_Maschine.
            # Betriebsart is still collected and written as a normal scalar
            # field (see write_scalar_snapshot below) but no longer takes
            # part in cycle boundary decisions.
            # -----------------------------------------------------------------

            pending: list[tuple[float, int, datetime]] = []
            scheduled_cycles: set[int] = set()

            # Last machine cycle counter observed from OPC UA.
            # The first value after startup is only remembered;
            # it must not be treated as a newly completed cycle, and any
            # Messgrafik packets cached from before startup must not be
            # attributed to it.
            last_seen_cycle: int | None = None
            counter_intervals: list[dict[str, Any]] = []
            curves_by_cycle: dict[int, dict[str, dict]] = {}
            last_curve_by_cycle: dict[int, float] = {}
            required_chart_names = set(MEASUREMENT_CHART_NODES.values())

            def finalize_cycle(
                completed_cycle: int,
                curves: dict[str, dict],
            ) -> int:
                """Write out the retained Messgrafik packets for a cycle.

                Only fills in charts that are missing entirely via a
                direct fallback read; an already-stored (possibly newer)
                packet for a chart is never overwritten here.
                """

                for node_id, chart_name in MEASUREMENT_CHART_NODES.items():
                    if chart_name in curves:
                        continue
                    try:
                        raw_value = client.get_node(node_id).get_value()
                        fallback = handler._parse_structured_curves(
                            chart_name,
                            raw_value,
                        )
                        if fallback is not None:
                            curves[chart_name] = fallback
                            LOG.info("%s recovered by fallback read", chart_name)
                    except Exception as error:
                        LOG.warning(
                            "%s fallback read failed: %s", chart_name, error
                        )

                curves = align_to_receiver_clock(completed_cycle, curves)

                total_curve_points = 0
                for curve in curves.values():
                    total_curve_points += write_curve(
                        messgrafik_writer,
                        bucket,
                        completed_cycle,
                        curve,
                        "expert",
                    )
                LOG.info(
                    "Cycle %s stored in %s: %s chart(s), %s points",
                    completed_cycle,
                    bucket,
                    len(curves),
                    total_curve_points,
                )

                if (
                    total_curve_points > 0
                    and completed_cycle not in scheduled_cycles
                ):
                    latest_sample_time = max(
                        curve["cycle_start"]
                        + timedelta(seconds=curve["trigger_delay_s"])
                        + timedelta(
                            seconds=(
                                (curve["sample_count"] - 1)
                                * curve["sample_interval_s"]
                            )
                        )
                        for curve in curves.values()
                    )
                    query_visibility_delay_s = (
                        MESSGRAFIK_INFLUX_VISIBILITY_BUFFER_S
                    )

                    pending.append((
                        time.monotonic() + query_visibility_delay_s,
                        completed_cycle,
                        latest_sample_time,
                    ))
                    scheduled_cycles.add(completed_cycle)
                    LOG.info(
                        "Cycle %s scoring scheduled in %.2fs after latest "
                        "Messgrafik timestamp %s",
                        completed_cycle,
                        query_visibility_delay_s,
                        latest_sample_time.isoformat(),
                    )
                elif total_curve_points == 0:
                    LOG.warning(
                        "Cycle %s was not submitted for scoring because "
                        "no structured Messgrafik samples were stored",
                        completed_cycle,
                    )

                return total_curve_points

            next_tick = time.perf_counter()
            next_messgrafik_recovery_read = time.monotonic()
            recovery_failures = 0

            while True:
                # Scalars (including influx_betriebsart_maschine) are collected
                # continuously, independent of cycle state.
                if scalar_poll_fallback:
                    try:
                        fallback_values = client.get_values([
                            client.get_node(node_id)
                            for node_id, _ in scalar_poll_fallback
                        ])
                    except Exception as error:
                        LOG.warning("Scalar fallback read failed: %s", error)
                    else:
                        updates: dict[str, float] = {}
                        for (_, field), value in zip(
                            scalar_poll_fallback,
                            fallback_values,
                        ):
                            try:
                                numeric = float(value)
                            except (TypeError, ValueError):
                                continue
                            bounds = VALUE_RANGES.get(field)
                            if bounds and not bounds[0] <= numeric <= bounds[1]:
                                continue
                            updates[field] = round(numeric, 4)
                        if updates:
                            with handler.lock:
                                handler.values.update(updates)

                fields = handler.snapshot()
                write_scalar_snapshot(writer, bucket, fields, "expert")
                write_events(writer, bucket, handler.pop_events())

                now_monotonic = time.monotonic()
                if now_monotonic >= next_messgrafik_recovery_read:
                    next_messgrafik_recovery_read = (
                        now_monotonic + MESSGRAFIK_RECOVERY_READ_INTERVAL_S
                    )
                    chart_items = list(MEASUREMENT_CHART_NODES.items())
                    try:
                        chart_values = client.get_values([
                            client.get_node(node_id)
                            for node_id, _ in chart_items
                        ])
                    except Exception as error:
                        LOG.warning("Messgrafik recovery read failed: %s", error)
                        # Verbindung verloren (z. B. Maschine aus, Netz weg): nach 3 Fehlversuchen in Folge (≈ 3 s)
                        # neu verbinden, statt mit der toten Sitzung weiterzulaufen und veraltete Werte zu schreiben
                        recovery_failures += 1
                        if recovery_failures >= MAX_RECOVERY_FAILURES:
                            raise ConnectionError(
                                f"OPC-UA-Verbindung verloren ({recovery_failures} Lesefehler in Folge)"
                            ) from error
                    else:
                        recovery_failures = 0
                        for (_, chart_name), raw_value in zip(
                            chart_items,
                            chart_values,
                        ):
                            recovered = handler._parse_structured_curves(
                                chart_name,
                                raw_value,
                            )
                            if recovered is not None and handler.queue_curve(recovered):
                                LOG.info(
                                    "Messgrafik packet recovered by direct read: "
                                    "chart=%s cycle_start=%s",
                                    chart_name,
                                    recovered["cycle_start"].isoformat(),
                                )

                cycle_value = fields.get("Zyklenzaehler_Maschine")
                current_cycle = (
                    int(cycle_value) if cycle_value is not None else None
                )

                if current_cycle is not None:

                    if last_seen_cycle is None:
                        # First counter value after startup: remember only.
                        last_seen_cycle = current_cycle

                    elif current_cycle != last_seen_cycle:
                        observed_at = datetime.now(timezone.utc)
                        if (
                            counter_intervals
                            and counter_intervals[-1]["end"] is None
                        ):
                            counter_intervals[-1]["end"] = observed_at
                        counter_intervals.append({
                            "cycle": current_cycle,
                            "start": observed_at,
                            "end": None,
                        })
                        counter_intervals = counter_intervals[-20:]

                        LOG.info(
                            "Machine cycle started from counter: cycle=%s previous_cycle=%s",
                            current_cycle,
                            last_seen_cycle,
                        )
                        # Einstellwerte beim Zyklusstart festhalten (nicht später im Zyklus)
                        write_cycle_setpoints(
                            messgrafik_writer, bucket, current_cycle, fields, observed_at, "expert"
                        )

                        last_seen_cycle = current_cycle

                received_curves = handler.pop_curves()

                for curve in received_curves:
                    # Empfangszeit (Uhr des Rechners) für den Abgleich mit der Maschinenuhr
                    curve.setdefault("received_at", datetime.now(timezone.utc))
                    curve_start = curve["cycle_start"]
                    # The ARBURG counter changes when the completed chart is
                    # published. Its embedded chart timestamp can precede
                    # that transition, so timestamp-only matching can assign
                    # a new packet to the preceding cycle. After startup has
                    # observed a real counter transition, the current counter
                    # is the authoritative cycle identity.
                    assigned_cycle = (
                        int(current_cycle)
                        if current_cycle is not None and counter_intervals
                        else None
                    )

                    if assigned_cycle is None:
                        LOG.warning(
                            "Messgrafik packet could not be associated with a "
                            "known counter interval: chart=%s cycle_start=%s",
                            curve["chart_name"],
                            curve_start.isoformat(),
                        )
                        continue

                    if assigned_cycle in scheduled_cycles:
                        LOG.info(
                            "Ignoring late Messgrafik packet for finalized "
                            "cycle=%s chart=%s",
                            assigned_cycle,
                            curve["chart_name"],
                        )
                        continue

                    curves_by_cycle.setdefault(assigned_cycle, {})[
                        curve["chart_name"]
                    ] = curve
                    last_curve_by_cycle[assigned_cycle] = time.monotonic()
                    LOG.info(
                        "Messgrafik packet associated by embedded timestamp: "
                        "cycle=%s chart=%s cycle_start=%s",
                        assigned_cycle,
                        curve["chart_name"],
                        curve_start.isoformat(),
                    )

                now = time.monotonic()
                completed_curve_sets = [
                    cycle_id
                    for cycle_id, curves in curves_by_cycle.items()
                    if (
                        set(curves) == required_chart_names
                        and now - last_curve_by_cycle[cycle_id]
                        >= MESSGRAFIK_COMPLETION_WAIT_S
                    )
                ]

                for completed_cycle in sorted(completed_curve_sets):
                    curves = curves_by_cycle.pop(completed_cycle)
                    last_curve_by_cycle.pop(completed_cycle, None)
                    LOG.info(
                        "Complete Messgrafik set stable for %.1fs: "
                        "finalizing cycle=%s | charts=%s",
                        MESSGRAFIK_COMPLETION_WAIT_S,
                        completed_cycle,
                        list(curves),
                    )
                    finalize_cycle(completed_cycle, curves)

                now = time.monotonic()
                ready = [item for item in pending if item[0] <= now]
                pending = [item for item in pending if item[0] > now]
                for _, completed_cycle, latest_sample_time in ready:
                    writer.flush()

                    def notify_without_blocking_acquisition(
                        cycle_id: int = completed_cycle,
                        observed: datetime = latest_sample_time,
                    ) -> None:
                        try:
                            notify_completed_cycle(cycle_id, observed)
                        except Exception as error:
                            LOG.error(
                                "Cycle %s notification failed: %s",
                                cycle_id,
                                error,
                            )

                    threading.Thread(
                        target=notify_without_blocking_acquisition,
                        name=f"cycle-notification-{completed_cycle}",
                        daemon=True,
                    ).start()

                next_tick += INTERVAL_S
                time.sleep(max(0.0, next_tick - time.perf_counter()))

        except Exception as error:
            LOG.exception("Acquisition connection failed: %s", error)
        finally:
            if messgrafik_writer is not None:
                try:
                    messgrafik_writer.close()
                except Exception:
                    pass
            if writer is not None:
                try:
                    writer.close()   # schreibt gepufferte Punkte und beendet die Hintergrund-Threads (flush() ist leer)
                except Exception:
                    pass
            for subscription in (
                messgrafik_subscription,
                scalar_subscription,
            ):
                if subscription is not None:
                    try:
                        subscription.delete()
                    except Exception:
                        pass
            if client is not None:
                try:
                    client.disconnect()
                except Exception:
                    pass
            if influx is not None:
                try:
                    influx.close()
                except Exception:
                    pass

        LOG.info("Reconnecting in 10 seconds...")
        time.sleep(10)


if __name__ == "__main__":
    run()
