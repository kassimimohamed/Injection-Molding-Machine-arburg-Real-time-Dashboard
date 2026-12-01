import unittest

import pandas as pd

from dashboard_api.quality_diagnostics import compare_curves, good_reference_curves, recipe_key


class QualityDiagnosticTests(unittest.TestCase):
    def test_recipe_key_requires_complete_finite_context(self):
        self.assertEqual(recipe_key((210, 1, 2, 500, 20, 30)), (210.0, 1.0, 2.0, 500.0, 20.0, 30.0))
        self.assertIsNone(recipe_key((210, None, 2, 500, 20, 30)))

    def test_curve_comparison_ranks_largest_deviation_first(self):
        target = pd.DataFrame({
            "einspritzdruck_ist_bar": [20, 20], "schneckenvolumen_ist_cm3": [10, 10],
            "einspritzstrom_ist_cm3_per_s": [10, 10], "werkzeugkraft_ist_kn": [10, 10],
            "druckmesssystem_3_ist_bar": [10, 10], "temperaturmesssystem_5_ist_degc": [10, 10],
        })
        references = pd.concat([
            pd.DataFrame({"id": identifier, "time_s": [0, .05], **{field: [10, 10] for field in target}})
            for identifier in (1, 2, 3)
        ], ignore_index=True)
        result = compare_curves(target, references)
        self.assertEqual(result[0]["parameter"], "Einspritzdruck")
        self.assertEqual(len(result), 5)

    def test_cross_recipe_fallback_uses_only_measured_good_cycles(self):
        references, count = good_reference_curves(
            (210.0, 1.0, 11.0, 500.0, 20.0, 30.0),
            "same_melt_temperature",
        )
        self.assertGreater(count, 0)
        self.assertEqual(references["id"].nunique(), count)


if __name__ == "__main__":
    unittest.main()
