"""Extract the newest completed machine cycles from InfluxDB.

The largest observed machine-cycle counter is treated as active and held back.
It becomes eligible only after the counter advances on a later invocation.
"""

from __future__ import annotations

import ast
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from influxdb_client import InfluxDBClient


ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = (
    ROOT
    / "final_model_candidate15"
    / "artifacts"
    / "step_01_extraction"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

URL = os.getenv(
    "INFLUXDB_URL",
    "http://localhost:8086",
)

ORG = os.getenv(
    "INFLUXDB_ORG",
    "pdm",
)

# The new acquisition contract stores model input in the expert bucket.
# PDM_MODEL_INFLUX_BUCKET is an explicit deployment override. The legacy
# INFLUXDB_BUCKET variable is deliberately not used here because it still
# points at the historical cleaned-data bucket in existing deployments.
BUCKET = os.getenv(
    "PDM_MODEL_INFLUX_BUCKET",
    os.getenv(
        "INFLUXDB_BUCKET_EXPERT",
        "arburg_expert",
    ),
)

MEASUREMENT = os.getenv(
    "INFLUXDB_MEASUREMENT",
    "arburg_machine_data",
)

CYCLE_FIELD = "Zyklenzaehler_Maschine"

MODE_FIELD = "influx_betriebsart_maschine"

SCALAR_ALIGNMENT_LOOKBACK_S = 30
MESSGRAFIK_FUTURE_WINDOW_S = 30

LOOKBACK_HOURS = int(
    os.getenv(
        "PDM_INFLUX_LOOKBACK_HOURS",
        "24",
    )
)

COMPLETED_CYCLE_COUNT = int(
    os.getenv(
        "PDM_COMPLETED_CYCLE_COUNT",
        "1",
    )
)

TARGET_MACHINE_CYCLE = os.getenv(
    "PDM_TARGET_MACHINE_CYCLE"
)


FIELD_MAP = {
    "Dosierzeit":
        "influx_dosierzeit_s",

    "Oeltemperatur":
        "influx_oeltemperatur_degc",

    "Werkzeugsicherungszeit":
        "influx_werkzeugsicherungszeit_s",

    "Zykluszeit_Istwert":
        "influx_zykluszeit_istwert_s",
}


FROZEN_MODEL_MESSGRAFIK_FIELDS = [
    "einspritzdruck_ist_bar",
    "schneckenvolumen_ist_cm3",
    "auswerferweg_ist_mm",
    "einspritzstrom_ist_cm3_per_s",
    "werkzeuggeschwindigkeit_ist_mm_per_s",
    "werkzeugkraft_ist_kn",
    "werkzeugweg_ist_mm",
    "druckmesssystem_3_ist_bar",
]

ACQUISITION_ONLY_MESSGRAFIK_FIELDS = [
    "auswerfergeschwindigkeit_ist_mm_per_s",
    "temperaturmesssystem_5_ist_degc",
]

REQUIRED_MESSGRAFIK_CHART_FIELDS = {
    "messgrafik_1": FROZEN_MODEL_MESSGRAFIK_FIELDS[0:4],
    "messgrafik_2": FROZEN_MODEL_MESSGRAFIK_FIELDS[4:7],
    "messgrafik_3": FROZEN_MODEL_MESSGRAFIK_FIELDS[7:8],
}

MESSGRAFIK_FIELDS = (
    FROZEN_MODEL_MESSGRAFIK_FIELDS
    + ACQUISITION_ONLY_MESSGRAFIK_FIELDS
)

SCALAR_MODEL_FIELDS = [
    "influx_zykluszeit_istwert_s",
    "influx_dosierzeit_s",
    "influx_werkzeugsicherungszeit_s",
    "influx_oeltemperatur_degc",
    "influx_einspritzstrom_2_cm3_per_s",
    "influx_nachdruckhoehe_1_bar",
    "influx_nachdruckhoehe_2_bar",
    "influx_nachdruckzeit_s",
    "influx_restkuehlzeit_s",
    "influx_temperaturen_heizzone_5_degc",
    MODE_FIELD,
    CYCLE_FIELD,
]

FROZEN_MODEL_REQUIRED_FIELDS = (
    FROZEN_MODEL_MESSGRAFIK_FIELDS
    + SCALAR_MODEL_FIELDS
)


def add_canonical_field_aliases(
    data: pd.DataFrame,
) -> pd.DataFrame:

    """Expose frozen-model field names without changing Influx fields."""

    data = data.copy()

    for source, canonical in FIELD_MAP.items():

        if source not in data.columns:
            continue

        if canonical not in data.columns:

            data[canonical] = data[source]

        else:

            data[canonical] = (
                data[canonical]
                .combine_first(
                    data[source]
                )
            )

    return data


def influx_token() -> str:

    token = os.getenv(
        "INFLUXDB_TOKEN"
    )

    if token:
        return token

    legacy_source = (
        ROOT
        / "influxdb_data_update.py"
    )

    if legacy_source.is_file():

        tree = ast.parse(
            legacy_source.read_text(
                encoding="utf-8-sig"
            )
        )

        for node in tree.body:

            if (
                isinstance(
                    node,
                    ast.Assign,
                )
                and len(node.targets) == 1
                and isinstance(
                    node.targets[0],
                    ast.Name,
                )
                and node.targets[0].id
                == "TOKEN"
            ):

                value = ast.literal_eval(
                    node.value
                )

                if value:
                    return str(value)

    raise ValueError(
        "InfluxDB token missing. "
        "Set the INFLUXDB_TOKEN environment variable."
    )


def query_recent_rows() -> pd.DataFrame:

    range_clause = (
        f"range(start: -{LOOKBACK_HOURS}h, "
        f"stop: {MESSGRAFIK_FUTURE_WINDOW_S}s)"
    )

    if TARGET_MACHINE_CYCLE is not None:

        target = int(
            TARGET_MACHINE_CYCLE
        )

        bounds_flux = f'''
target = from(bucket: "{BUCKET}")
  |> range(
      start: -{LOOKBACK_HOURS}h,
      stop: {MESSGRAFIK_FUTURE_WINDOW_S}s
  )
  |> filter(fn: (r) => r._measurement == "{MEASUREMENT}")
  |> filter(fn: (r) => r._field == "{CYCLE_FIELD}")
  |> filter(fn: (r) => exists r.chart)
  |> filter(fn: (r) => int(v: r._value) == {target})

union(
    tables: [
        target |> first(),
        target |> last()
    ]
)
  |> keep(columns: ["_time", "_value"])
'''

        with InfluxDBClient(
            url=URL,
            token=influx_token(),
            org=ORG,
            timeout=120_000,
        ) as client:

            bounds_frames = []

            for attempt in range(5):
                bounds_result = (
                    client
                    .query_api()
                    .query_data_frame(
                        bounds_flux
                    )
                )

                result_frames = (
                    bounds_result
                    if isinstance(
                        bounds_result,
                        list,
                    )
                    else [bounds_result]
                )

                bounds_frames = [
                    frame
                    for frame in result_frames
                    if (
                        frame is not None
                        and not frame.empty
                    )
                ]

                if bounds_frames:
                    break

                if attempt < 4:
                    time.sleep(1)

        if not bounds_frames:

            raise ValueError(
                f"Requested machine cycle "
                f"{target} is absent from the "
                f"{LOOKBACK_HOURS}-hour "
                "InfluxDB window."
            )

        bounds = pd.concat(
            bounds_frames,
            ignore_index=True,
        )

        times = (
            pd.to_datetime(
                bounds["_time"],
                utc=True,
            )
            .sort_values()
        )

        query_start = (
            times.iloc[0]
            - pd.Timedelta(seconds=SCALAR_ALIGNMENT_LOOKBACK_S)
        ).isoformat()

        query_stop = (
            times.iloc[-1]
            + pd.Timedelta(seconds=1)
        ).isoformat()

        range_clause = (
            f'range('
            f'start: time(v: "{query_start}"), '
            f'stop: time(v: "{query_stop}")'
            f')'
        )

    flux = f'''
from(bucket: "{BUCKET}")
  |> {range_clause}
  |> filter(fn: (r) => r._measurement == "{MEASUREMENT}")
  |> pivot(
      rowKey: ["_time"],
      columnKey: ["_field"],
      valueColumn: "_value"
  )
  |> sort(columns: ["_time"])
'''

    with InfluxDBClient(
        url=URL,
        token=influx_token(),
        org=ORG,
        timeout=600_000,
    ) as client:

        result = (
            client
            .query_api()
            .query_data_frame(
                flux
            )
        )

    frames = (
        result
        if isinstance(
            result,
            list,
        )
        else [result]
    )

    frames = [
        frame
        for frame in frames
        if (
            frame is not None
            and not frame.empty
        )
    ]

    if not frames:

        raise ValueError(
            f"No InfluxDB rows found "
            f"in the last "
            f"{LOOKBACK_HOURS} hours."
        )

    data = pd.concat(
        frames,
        ignore_index=True,
    )

    data = data.drop(
        columns=[
            "result",
            "table",
            "_start",
            "_stop",
        ],
        errors="ignore",
    )

    data["_time"] = pd.to_datetime(
        data["_time"],
        utc=True,
    )

    data = add_canonical_field_aliases(
        data
    )

    # Curve recordings can overlap in wall-clock time. New collector rows carry
    # machine_cycle as a tag so two physical cycles with the same timestamp are
    # distinct Influx points. Legacy rows fall back to their cycle-counter
    # field. Scalar rows use a separate sentinel group and are aligned later.
    chart_rows = (
        data["chart"].notna()
        if "chart" in data.columns
        else pd.Series(False, index=data.index)
    )
    tagged_cycle = (
        pd.to_numeric(data["machine_cycle"], errors="coerce")
        if "machine_cycle" in data.columns
        else pd.Series(np.nan, index=data.index)
    )
    field_cycle = pd.to_numeric(data[CYCLE_FIELD], errors="coerce")
    data["_series_cycle"] = np.where(
        chart_rows,
        tagged_cycle.fillna(field_cycle),
        -1,
    )
    data = data.drop(columns=["opc_source", "chart", "machine_cycle"], errors="ignore")

    data = (
        data
        .sort_values("_time", kind="stable")
        .groupby(["_time", "_series_cycle"], as_index=False, sort=True)
        .last()
    )

    missing_schema = [
        field
        for field in FROZEN_MODEL_REQUIRED_FIELDS
        if field not in data.columns
    ]

    if missing_schema:
        # Preserve the required schema with explicit missing values so Step 2
        # can reject affected cycles through its normal quality audit.
        for field in missing_schema:
            data[field] = pd.NA

        print(
            "Collector data is missing Candidate15 field(s); affected cycles "
            "will be rejected by Step 2: " + ", ".join(missing_schema)
        )

    return data


def select_completed_cycles(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, int, list[int]]:

    if CYCLE_FIELD not in data.columns:
        raise ValueError(
            f"InfluxDB data does not contain required field: {CYCLE_FIELD}"
        )

    if MODE_FIELD not in data.columns:
        raise ValueError(
            f"InfluxDB data does not contain required field: {MODE_FIELD}"
        )

    counter = pd.to_numeric(
        data[CYCLE_FIELD],
        errors="coerce",
    ).ffill()

    machine_mode = pd.to_numeric(
        data[MODE_FIELD],
        errors="coerce",
    ).ffill()

    available = sorted(
        counter.dropna().astype(int).unique().tolist()
    )

    allow_active_target = (
        os.getenv("PDM_ALLOW_ACTIVE_TARGET", "0") == "1"
    )

    requested_active_available = (
        allow_active_target
        and TARGET_MACHINE_CYCLE is not None
        and int(TARGET_MACHINE_CYCLE) in available
    )

    if len(available) < 2 and not requested_active_available:
        raise ValueError(
            "No completed cycle is available yet; "
            "wait until the cycle counter advances."
        )

    active_cycle = available[-1]
    completed = available[:-1]

    if TARGET_MACHINE_CYCLE is not None:
        target = int(TARGET_MACHINE_CYCLE)

        if target == active_cycle and not allow_active_target:
            raise ValueError(
                f"Requested machine cycle {target} is still active."
            )

        if target not in completed and not (
            allow_active_target and target == active_cycle
        ):
            raise ValueError(
                f"Requested completed machine cycle {target} "
                f"is absent from the {LOOKBACK_HOURS}-hour "
                "InfluxDB window."
            )

        selected = [target]

    else:
        selected = completed[-COMPLETED_CYCLE_COUNT:]

    # Messgrafik timestamps define the frozen model window. Scalar/context
    # samples are continuous and remain valid when the machine counter changes
    # inside that 25-second window, so select them by time rather than by their
    # instantaneous counter value. Explicitly exclude chart rows belonging to
    # neighboring cycles when windows overlap.
    chart_cycle = pd.to_numeric(
        data["_series_cycle"],
        errors="coerce",
    )
    any_chart_value = data[FROZEN_MODEL_MESSGRAFIK_FIELDS].notna().any(axis=1)
    extracted_parts = []
    for cycle_id in selected:
        owned_chart_rows = any_chart_value & chart_cycle.eq(cycle_id)
        owned_times = data.loc[owned_chart_rows, "_time"]
        if owned_times.empty:
            continue

        window_start = owned_times.min()
        window_end = owned_times.max()
        part = data.loc[
            data["_time"].between(
                window_start - pd.Timedelta(
                    seconds=SCALAR_ALIGNMENT_LOOKBACK_S
                ),
                window_end,
                inclusive="both",
            )
        ].copy()

        foreign_chart_rows = (
            part[FROZEN_MODEL_MESSGRAFIK_FIELDS].notna().any(axis=1)
            & pd.to_numeric(part["_series_cycle"], errors="coerce").ne(cycle_id)
        )
        part.loc[
            foreign_chart_rows,
            FROZEN_MODEL_MESSGRAFIK_FIELDS,
        ] = pd.NA
        part[CYCLE_FIELD] = cycle_id
        extracted_parts.append(part)

    extracted = (
        pd.concat(extracted_parts, ignore_index=True)
        if extracted_parts
        else pd.DataFrame(columns=data.columns)
    )

    if extracted.empty:
        raise ValueError(
            "Selected completed cycle contains no InfluxDB rows."
        )

    messgrafik_start_times = {}
    messgrafik_end_times = {}
    chart_timing_by_cycle = {}
    for cycle_id, group in extracted.groupby(CYCLE_FIELD, sort=True):
        curve_present = group[FROZEN_MODEL_MESSGRAFIK_FIELDS].notna().any(axis=1)
        curve_times = group.loc[curve_present, "_time"]
        messgrafik_start_times[cycle_id] = (
            curve_times.min() if not curve_times.empty else pd.NaT
        )
        messgrafik_end_times[cycle_id] = (
            curve_times.max() if not curve_times.empty else pd.NaT
        )

        chart_timing_by_cycle[cycle_id] = {}
        for chart_name, chart_fields in REQUIRED_MESSGRAFIK_CHART_FIELDS.items():
            chart_present = group[chart_fields].notna().any(axis=1)
            chart_times = group.loc[chart_present, "_time"]
            chart_timing_by_cycle[cycle_id][chart_name] = {
                "start": chart_times.min() if not chart_times.empty else pd.NaT,
                "end": chart_times.max() if not chart_times.empty else pd.NaT,
                "points": int(chart_present.sum()),
            }

    extracted["messgrafik_start_time"] = (
        extracted[CYCLE_FIELD].map(messgrafik_start_times)
    )
    extracted["messgrafik_end_time"] = (
        extracted[CYCLE_FIELD].map(messgrafik_end_times)
    )
    # Existing downstream names now explicitly carry Messgrafik boundaries.
    extracted["cycle_start_timestamp"] = extracted["messgrafik_start_time"]
    extracted["cycle_end_timestamp"] = extracted["messgrafik_end_time"]

    for chart_name in REQUIRED_MESSGRAFIK_CHART_FIELDS:
        extracted[f"{chart_name}_start_time"] = extracted[CYCLE_FIELD].map(
            lambda cycle_id: chart_timing_by_cycle[cycle_id][chart_name]["start"]
        )
        extracted[f"{chart_name}_end_time"] = extracted[CYCLE_FIELD].map(
            lambda cycle_id: chart_timing_by_cycle[cycle_id][chart_name]["end"]
        )
        extracted[f"{chart_name}_available_points"] = extracted[CYCLE_FIELD].map(
            lambda cycle_id: chart_timing_by_cycle[cycle_id][chart_name]["points"]
        )

    return extracted, active_cycle, selected

def main() -> None:

    if COMPLETED_CYCLE_COUNT <= 0:

        raise ValueError(
            "PDM_COMPLETED_CYCLE_COUNT "
            "must be positive."
        )

    recent = query_recent_rows()

    (
        extracted,
        active_cycle,
        selected,
    ) = select_completed_cycles(
        recent
    )

    output_path = (
        OUTPUT_DIR
        / "completed_cycles_raw.parquet"
    )

    extracted.to_parquet(
        output_path,
        index=False,
    )

    audit = pd.DataFrame(
        {
            "machine_cycle":
                selected,

            "rows":
                [
                    int(
                        (
                            extracted[
                                CYCLE_FIELD
                            ]
                            == cycle
                        ).sum()
                    )
                    for cycle
                    in selected
                ],

            "cycle_start_timestamp":
                [
                    extracted.loc[
                        extracted[
                            CYCLE_FIELD
                        ].eq(cycle),
                        "cycle_start_timestamp",
                    ].iloc[0]
                    for cycle
                    in selected
                ],

            "cycle_end_timestamp":
                [
                    extracted.loc[
                        extracted[
                            CYCLE_FIELD
                        ].eq(cycle),
                        "cycle_end_timestamp",
                    ].iloc[0]
                    for cycle
                    in selected
                ],

            "first_model_sample_utc":
                [
                    extracted.loc[
                        extracted[
                            CYCLE_FIELD
                        ].eq(cycle),
                        "_time",
                    ].min()
                    for cycle
                    in selected
                ],

            "last_model_sample_utc":
                [
                    extracted.loc[
                        extracted[
                            CYCLE_FIELD
                        ].eq(cycle),
                        "_time",
                    ].max()
                    for cycle
                    in selected
                ],
        }
    )

    for chart_name in REQUIRED_MESSGRAFIK_CHART_FIELDS:
        for suffix in ["start_time", "end_time", "available_points"]:
            column = f"{chart_name}_{suffix}"
            audit[column] = [
                extracted.loc[
                    extracted[CYCLE_FIELD].eq(cycle),
                    column,
                ].iloc[0]
                for cycle in selected
            ]

    for index, row in audit.iterrows():
        starts = pd.to_datetime(
            [row[f"{name}_start_time"] for name in REQUIRED_MESSGRAFIK_CHART_FIELDS],
            utc=True,
            errors="coerce",
        ).dropna()
        ends = pd.to_datetime(
            [row[f"{name}_end_time"] for name in REQUIRED_MESSGRAFIK_CHART_FIELDS],
            utc=True,
            errors="coerce",
        ).dropna()
        audit.loc[index, "messgrafik_start_spread_s"] = (
            (starts.max() - starts.min()).total_seconds() if len(starts) > 1 else pd.NA
        )
        audit.loc[index, "messgrafik_end_spread_s"] = (
            (ends.max() - ends.min()).total_seconds() if len(ends) > 1 else pd.NA
        )

    audit.to_csv(
        OUTPUT_DIR
        / "extraction_audit.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print(
        "STEP 1 - INFLUXDB "
        "COMPLETED-CYCLE EXTRACTION"
    )

    print(
        f"Source            : "
        f"{BUCKET} / {MEASUREMENT}"
    )

    print(
        f"Completed cycle(s): "
        f"{selected}"
    )

    print(
        f"Rows extracted    : "
        f"{len(extracted):,}"
    )

    print(
        f"Active cycle held : "
        f"{active_cycle}"
    )

    for row in audit.itertuples(index=False):
        print(f"Messgrafik timing for cycle {row.machine_cycle}:")
        for chart_name in REQUIRED_MESSGRAFIK_CHART_FIELDS:
            print(
                f"  {chart_name}: "
                f"{getattr(row, chart_name + '_start_time')} -> "
                f"{getattr(row, chart_name + '_end_time')}; "
                f"points={getattr(row, chart_name + '_available_points')}"
            )
        print(
            "  observed boundary spread: "
            f"start={row.messgrafik_start_spread_s}s, "
            f"end={row.messgrafik_end_spread_s}s "
            "(reported only; acceptance tolerance requires machine validation)"
        )

    print(
        f"Output            : "
        f"{output_path}"
    )


if __name__ == "__main__":
    main()
