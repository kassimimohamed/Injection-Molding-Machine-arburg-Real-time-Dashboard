"""Eingefrorenes Modell → einmaliger Test (bekannte/neue Rezepturen, synthetische Abweichungen, Düse) → Kriterien."""
from kedro.pipeline import Pipeline, node, pipeline

from .nodes import criteria_per_set, evaluate_test


def create_pipeline(**kwargs) -> Pipeline:
    return pipeline([
        node(evaluate_test, ["dataset_t5", "cycle_split", "frozen_model", "validation_rows", "t3_raw_cycles", "pdm_config"],
             ["test_rows_scored", "detection_per_level", "test_results"], name="evaluate_test"),
        node(criteria_per_set, ["test_rows_scored", "test_results", "dataset_t5", "validation_core_criteria", "pdm_config"],
             "test_criteria", name="criteria_per_set"),
    ])
