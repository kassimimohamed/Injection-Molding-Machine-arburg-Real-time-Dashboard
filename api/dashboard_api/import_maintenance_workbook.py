"""One-time importer for additional documented maintenance definitions."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from dashboard_api.maintenance import _db, initialize_maintenance


def normalized_basis(row) -> str:
    basis = str(row.get("counter_basis") or "unknown")
    wording = f'{row.get("interval_raw") or ""} {row.get("supporting_excerpt") or ""}'.lower()
    if "robot-system" in wording or "robot system" in wording:
        return "robot_operating_hours"
    if "betriebsstunden automatik" in wording or "operating hours in automatic" in wording:
        return "automatic_operating_hours"
    aliases = {
        "automatic_operation_hours": "automatic_operating_hours",
        "automatic_hours": "automatic_operating_hours",
        "robot_operation_hours": "robot_operating_hours",
        "calendar_months": "calendar_months",
        "months": "calendar_months",
    }
    if basis in aliases:
        return aliases[basis]
    return basis


def import_workbook(path: Path, machine_id: str = "arburg_01") -> int:
    initialize_maintenance()
    rows = pd.read_excel(path, sheet_name="Master").fillna("")
    inserted = 0
    with _db() as con, con.cursor() as cur:
        for _, row in rows.iterrows():
            wording = f'{row.get("supporting_excerpt")} {row.get("interval_raw")}'.lower()
            classification = "PLANNING_RECOMMENDATION" if "planning" in wording and "not found" in wording else "ADDITIONAL_DOCUMENTED"
            basis = normalized_basis(row)
            interval = float(row["interval_value"]) if row.get("interval_value") != "" else None
            cur.execute("""INSERT INTO maintenance_task_definitions
                (machine_id,task_name,component_subsystem,description,source_classification,
                 interval_value,interval_unit,counter_basis,condition_code,document_name,
                 document_page,supporting_excerpt)
                SELECT %s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s
                WHERE NOT EXISTS (SELECT 1 FROM maintenance_task_definitions
                    WHERE machine_id=%s AND task_name=%s AND counter_basis=%s
                      AND interval_value IS NOT DISTINCT FROM %s)
                RETURNING id""", (machine_id,row["task"],row["component_subsystem"],row["task"],classification,
                    interval,row["interval_unit"],basis,row.get("condition_prerequisite") or None,
                    row["document_name"],str(row["page_number"]),row["supporting_excerpt"],
                    machine_id,row["task"],basis,interval))
            result=cur.fetchone()
            if result:
                cur.execute("INSERT INTO maintenance_task_state(task_id) VALUES (%s)",(result[0],)); inserted += 1
    return inserted


if __name__ == "__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("workbook",type=Path); parser.add_argument("--machine-id",default="arburg_01")
    args=parser.parse_args(); print(f"Imported {import_workbook(args.workbook,args.machine_id)} maintenance definitions.")
