import unittest
from datetime import datetime, timedelta, timezone

from dashboard_api.kpi_calculations import (
    calculate_summary_metrics,
    overlap_hours,
    production_window_state_hours,
    state_hours,
)


UTC = timezone.utc


class KpiCalculationTests(unittest.TestCase):
    def metrics(self, **overrides):
        values = dict(
            total_cycles=100,
            ready_cycles=90,
            normal_cycles=80,
            flagged_cycles=20,
            operating_time_h=20.0,
            available_time_h=48.0,
            downtime_h=3.0,
            downtime_events=1,
        )
        values.update(overrides)
        return calculate_summary_metrics(**values)

    def test_no_downtime_events(self):
        result = self.metrics(downtime_h=0.0, downtime_events=0)
        self.assertIsNone(result["mtbf_h"])
        self.assertIsNone(result["mttr_h"])
        self.assertEqual(result["availability_percent"], 100.0)

    def test_one_downtime_event(self):
        result = self.metrics()
        self.assertEqual(result["mtbf_h"], 20.0)
        self.assertEqual(result["mttr_h"], 3.0)

    def test_multiple_downtime_events(self):
        result = self.metrics(downtime_h=6.0, downtime_events=3)
        self.assertAlmostEqual(result["mtbf_h"], 20.0 / 3.0)
        self.assertEqual(result["mttr_h"], 2.0)

    def test_partial_overlap(self):
        start = datetime(2026, 1, 2, tzinfo=UTC)
        end = start + timedelta(hours=24)
        self.assertEqual(
            overlap_hours(start - timedelta(hours=2), start + timedelta(hours=3), start, end),
            3.0,
        )

    def test_empty_period(self):
        result = self.metrics(available_time_h=None)
        self.assertIsNone(result["availability_percent"])

    def test_zero_completed_cycles(self):
        result = self.metrics(total_cycles=0, ready_cycles=0)
        self.assertIsNone(result["data_quality_ready_percent"])
        self.assertIsNone(result["cycles_per_operating_hour"])

    def test_zero_scored_cycles(self):
        result = self.metrics(normal_cycles=0, flagged_cycles=0)
        self.assertIsNone(result["anomaly_rate_percent"])

    def test_idle_and_operating_timeline(self):
        start = datetime(2026, 1, 1, tzinfo=UTC)
        samples = [
            (start, 1),
            (start + timedelta(seconds=1), 3),
            (start + timedelta(seconds=2), 3),
        ]
        idle, operating = state_hours(samples, start, start + timedelta(hours=3))
        self.assertAlmostEqual(idle, 1.0 / 3600.0)
        self.assertAlmostEqual(operating, 1.0 / 3600.0)

    def test_machine_off_gap_is_not_counted_as_idle(self):
        start = datetime(2026, 1, 1, tzinfo=UTC)
        samples = [(start, 1), (start + timedelta(hours=20), 1)]
        self.assertEqual(state_hours(samples, start, start + timedelta(hours=24)), (0.0, 0.0))

    def test_idle_requires_mode_three_production_window(self):
        start = datetime(2026, 1, 1, tzinfo=UTC)
        stopped_day = [(start, 1), (start + timedelta(hours=20), 1)]
        self.assertEqual(production_window_state_hours(stopped_day), (0.0, 0.0))

        production = [
            (start, 1),
            (start + timedelta(seconds=5), 3),
            (start + timedelta(seconds=10), 1),
            (start + timedelta(seconds=15), 3),
            (start + timedelta(seconds=20), 1),
        ]
        idle, running = production_window_state_hours(production)
        self.assertAlmostEqual(idle, 5.0 / 3600.0)
        self.assertAlmostEqual(running, 10.0 / 3600.0)

    def test_mtbf_mttr_zero_event_handling(self):
        result = self.metrics(downtime_events=0)
        self.assertIsNone(result["mtbf_h"])
        self.assertIsNone(result["mttr_h"])

    def test_availability_example(self):
        self.assertEqual(self.metrics()["availability_percent"], 93.75)

    def test_utilization_uses_operating_over_available_time(self):
        self.assertAlmostEqual(self.metrics()["utilization_percent"], 100.0 * 20.0 / 48.0)


if __name__ == "__main__":
    unittest.main()
