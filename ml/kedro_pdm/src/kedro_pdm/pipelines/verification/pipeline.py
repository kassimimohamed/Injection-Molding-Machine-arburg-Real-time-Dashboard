"""Kedro-Ergebnisse ↔ dokumentierter Modelllauf T5 (Reproduzierbarkeitsprüfung)."""
from kedro.pipeline import Pipeline, node, pipeline

from .nodes import compare_with_reference


def create_pipeline(**kwargs) -> Pipeline:
    return pipeline([
        node(compare_with_reference, ["dataset_t5", "cycle_split", "frozen_model", "test_rows_scored", "test_results",
                                      "ref_dataset_t5", "ref_split", "ref_frozen_model", "ref_test_rows", "ref_test_results"],
             "verification_report", name="compare_with_reference"),
    ])
