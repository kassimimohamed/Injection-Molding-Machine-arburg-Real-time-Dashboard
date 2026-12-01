import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from dashboard_api import energy


class EnergyCalculationTests(unittest.TestCase):
    def test_integrates_power_and_splits_operating_modes(self):
        start = datetime(2026, 1, 1, tzinfo=timezone.utc)
        rows = [
            {"time": start + timedelta(minutes=1), energy.POWER_FIELD: 3.0},
            {"time": start + timedelta(minutes=2), energy.POWER_FIELD: 1.0},
        ]
        fractions = {
            start + timedelta(minutes=1): 1.0,
            start + timedelta(minutes=2): 0.0,
        }
        with patch.object(energy, "_electrical_series", return_value=rows), patch.object(
            energy, "_production_fractions", return_value=fractions
        ):
            result = energy._integrate(start, start + timedelta(hours=1))
        self.assertAlmostEqual(result["energy_kwh"], 4.0 / 60.0)
        self.assertAlmostEqual(result["production_energy_kwh"], 3.0 / 60.0)
        self.assertAlmostEqual(result["idle_energy_kwh"], 1.0 / 60.0)

    def test_negative_power_is_not_counted_as_consumption(self):
        start = datetime(2026, 1, 1, tzinfo=timezone.utc)
        rows = [{"time": start + timedelta(minutes=1), energy.POWER_FIELD: -0.07}]
        with patch.object(energy, "_electrical_series", return_value=rows), patch.object(
            energy, "_production_fractions", return_value={}
        ):
            result = energy._integrate(start, start + timedelta(hours=1))
        self.assertEqual(result["energy_kwh"], 0.0)
        self.assertIsNone(result["idle_energy_kwh"])

    def test_trend_window_limits_returned_points(self):
        self.assertEqual(energy._trend_window(3 * 3600), ("10s", 10))
        self.assertEqual(energy._trend_window(12 * 3600), ("1m", 60))
        self.assertEqual(energy._trend_window(2 * 86400), ("5m", 300))
        self.assertEqual(energy._trend_window(14 * 86400), ("30m", 1800))
        self.assertEqual(energy._trend_window(30 * 86400), ("2h", 7200))
        self.assertEqual(energy._trend_window(90 * 86400), ("12h", 43200))

    def test_cost_is_unavailable_without_saved_price(self):
        start = datetime(2026, 1, 1, tzinfo=timezone.utc)
        buckets = energy._bucket_points(
            [{"time": start, "energy_kwh": 2.0}], 3600, None
        )
        self.assertIsNone(buckets[0]["cost_eur"])


if __name__ == "__main__":
    unittest.main()
