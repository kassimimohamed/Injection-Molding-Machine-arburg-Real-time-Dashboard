import unittest
from datetime import date, datetime, timezone
from unittest.mock import MagicMock, patch

from fastapi import HTTPException

from dashboard_api.maintenance import (
    SUPERSEDED_NAMES, calculate_due, is_completion_transition,
    included_in_period, instruction_file_response, instruction_manifest,
    resolve_instruction_path, summary_distributions, task_instruction,
    valid_completion_transition, valid_status_transition,
)


def counter(value=4200, *, available=True, stale=False, reset=False):
    return {"value": value, "available": available, "stale": stale, "reset": reset}


class MaintenanceSchedulingTests(unittest.TestCase):
    def test_first_5000_hour_interval_has_800_remaining(self):
        result = calculate_due({"counter_basis":"automatic_operating_hours","interval_value":5000,
                                "last_completed_counter":None,"next_due_counter":None}, counter(4200))
        self.assertEqual(result["remaining"], 800)

    def test_completion_anchor_is_not_modulo(self):
        result = calculate_due({"counter_basis":"automatic_operating_hours","interval_value":5000,
                                "last_completed_counter":5143,"next_due_counter":10143}, counter(6000))
        self.assertEqual(result["next_due_counter"], 10143)
        self.assertEqual(result["remaining"], 4143)

    def test_overdue_by_357(self):
        result = calculate_due({"counter_basis":"automatic_operating_hours","interval_value":5000,
                                "last_completed_counter":5143,"next_due_counter":10143}, counter(10500))
        self.assertEqual(result["due_status"], "OVERDUE")
        self.assertEqual(result["remaining"], 0)
        self.assertEqual(result["overdue_by"], 357)

    def test_calendar_72_months(self):
        result = calculate_due({"counter_basis":"calendar_months","interval_value":72,
                                "last_completed_at":datetime(2026,9,5,tzinfo=timezone.utc),
                                "next_due_date":None}, None, date(2026,9,5))
        self.assertEqual(result["next_due_date"], "2032-09-05")

    def test_missing_and_stale_counters(self):
        task={"counter_basis":"automatic_operating_hours","interval_value":5000,
              "last_completed_counter":None,"next_due_counter":None}
        self.assertEqual(calculate_due(task,counter(available=False))["due_status"],"COUNTER_UNAVAILABLE")
        self.assertEqual(calculate_due(task,counter(stale=True))["due_status"],"COUNTER_STALE")
        self.assertEqual(calculate_due(task,counter(reset=True))["due_status"],"COUNTER_STALE")

    def test_due_and_workflow_are_independent(self):
        task={"counter_basis":"automatic_operating_hours","interval_value":5000,
              "last_completed_counter":0,"next_due_counter":5000,"workflow_status":"PREPARATION"}
        self.assertEqual(calculate_due(task,counter(5100))["due_status"],"OVERDUE")
        self.assertEqual(task["workflow_status"],"PREPARATION")

    def test_closing_does_not_create_second_completion(self):
        self.assertTrue(is_completion_transition("IN_PROGRESS"))
        self.assertFalse(is_completion_transition("COMPLETED"))
        self.assertFalse(is_completion_transition("CLOSED"))

    def test_workflow_transitions(self):
        self.assertFalse(valid_status_transition("NOT_STARTED", "CLOSED"))
        self.assertFalse(valid_status_transition("PREPARATION", "CLOSED"))
        self.assertTrue(valid_status_transition("NOT_STARTED", "PLANNED"))
        self.assertTrue(valid_status_transition("PLANNED", "IN_PROGRESS"))
        self.assertTrue(valid_completion_transition("NOT_STARTED"))
        self.assertTrue(valid_completion_transition("PREPARATION"))
        self.assertTrue(valid_completion_transition("IN_PROGRESS"))
        self.assertTrue(valid_completion_transition("PLANNED"))
        self.assertTrue(valid_status_transition("COMPLETED", "CLOSED"))
        self.assertFalse(valid_completion_transition("COMPLETED"))

    def test_practical_workflow_states(self):
        self.assertTrue(valid_status_transition("NOT_STARTED", "SCHEDULED"))
        self.assertTrue(valid_status_transition("PREPARATION", "RELEASED"))
        self.assertTrue(valid_status_transition("RELEASED", "ON_HOLD"))
        self.assertTrue(valid_status_transition("ON_HOLD", "IN_PROGRESS"))
        self.assertTrue(valid_status_transition("IN_PROGRESS", "CANCELLED"))
        self.assertFalse(valid_status_transition("CLOSED", "IN_PROGRESS"))
        self.assertFalse(valid_status_transition("CANCELLED", "NOT_STARTED"))

    def test_overdue_remaining_is_never_negative(self):
        result = calculate_due({"counter_basis":"automatic_operating_hours","interval_value":5000,
                                "last_completed_counter":0,"next_due_counter":5000}, counter(5200))
        self.assertEqual(result["remaining"], 0)
        self.assertEqual(result["overdue_by"], 200)

    def test_summary_counts_only_operational_tasks(self):
        rows = [
            {"operational":True,"due_status":"DUE","workflow_status":"PLANNED","counter_basis":"automatic_operating_hours","remaining":20},
            {"operational":True,"due_status":"OVERDUE","workflow_status":"ON_HOLD","counter_basis":"automatic_operating_hours","remaining":0},
            {"operational":False,"due_status":"DUE","workflow_status":"PLANNED","counter_basis":"automatic_operating_hours","remaining":10},
        ]
        due, workflow, buckets = summary_distributions(rows)
        self.assertEqual(sum(due.values()), 2)
        self.assertEqual(sum(workflow.values()), 2)
        self.assertEqual(buckets["OVERDUE"], 1)
        self.assertEqual(buckets["0_100"], 1)

    def test_oil_cooler_duplicates_share_one_authority(self):
        names = SUPERSEDED_NAMES[4]
        self.assertIn("Hydraulik: Ölkühler reinigen, entkalken", names)
        self.assertIn("clean and decalcify oil cooler", names)
        self.assertIn("Hydraulics: clean and decalcify oil cooler", names)

    def test_hydraulic_oil_change_has_machine_authority(self):
        self.assertIn("Wechseln Sie alle 20000 Betriebsstunden das Hydrauliköl.", SUPERSEDED_NAMES[15])

    def test_jobs_92_and_93_remain_distinct(self):
        self.assertIn(92, SUPERSEDED_NAMES)
        self.assertIn(93, SUPERSEDED_NAMES)
        self.assertNotEqual(SUPERSEDED_NAMES[92], SUPERSEDED_NAMES[93])

    def test_counter_reset_prevents_due_calculation(self):
        task={"counter_basis":"automatic_operating_hours","interval_value":5000,
              "last_completed_counter":5143,"next_due_counter":10143}
        result=calculate_due(task,counter(100))
        self.assertEqual(result["due_status"],"COUNTER_RESET")
        self.assertIsNone(result["remaining"])

    def test_period_does_not_invent_counter_calendar_date(self):
        task={"counter_basis":"automatic_operating_hours","planned_date":None,"next_due_date":None}
        self.assertFalse(included_in_period(task,date(2026,9,1),date(2026,9,30)))
        self.assertTrue(included_in_period(task,date(2026,9,1),date(2026,9,30),True))

    def test_actual_calendar_due_date_is_included(self):
        task={"counter_basis":"calendar_months","planned_date":None,"next_due_date":date(2026,9,15)}
        self.assertTrue(included_in_period(task,date(2026,9,1),date(2026,9,30)))

    def test_all_verified_jobs_have_one_valid_pdf(self):
        manifest = instruction_manifest()
        self.assertEqual(len(manifest), 28)
        paths = [resolve_instruction_path(item["instruction_document"]) for item in manifest.values()]
        self.assertEqual(len(set(paths)), 28)
        for path in paths:
            self.assertTrue(path.is_file())
            self.assertEqual(path.read_bytes()[:4], b"%PDF")

    def test_jobs_92_and_93_use_different_sheets(self):
        manifest = instruction_manifest()
        self.assertNotEqual(manifest[92]["instruction_document"], manifest[93]["instruction_document"])

    def test_instruction_response_is_pdf(self):
        path = resolve_instruction_path(instruction_manifest()[6]["instruction_document"])
        response = instruction_file_response(path)
        self.assertEqual(response.media_type, "application/pdf")
        self.assertIn("inline", response.headers["content-disposition"])

    def test_instruction_path_traversal_is_rejected(self):
        with self.assertRaises(HTTPException) as error:
            resolve_instruction_path("maintenance_documents/../../maintenance.py")
        self.assertEqual(error.exception.status_code, 404)

    def test_task_without_verified_sheet_returns_404(self):
        connection = MagicMock()
        cursor = connection.__enter__.return_value.cursor.return_value.__enter__.return_value
        cursor.fetchone.return_value = None
        with patch("dashboard_api.maintenance._db", return_value=connection):
            with self.assertRaises(HTTPException) as error:
                task_instruction(999999)
        self.assertEqual(error.exception.status_code, 404)


if __name__ == "__main__":
    unittest.main()
