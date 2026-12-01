"""Rohaufzeichnung eines Zyklus → Status und Score (Logik des Dashboard-Backends, eingefrorenes Modell)."""
from kedro.pipeline import Pipeline, node, pipeline

from .nodes import (build_cycle_features, check_phases, compare_with_test, compute_residuals, correct_windows, prepare_cycles,
                    score_cycles, select_raw_cycles)


def create_pipeline(**kwargs) -> Pipeline:
    return pipeline([
        node(select_raw_cycles, ["dataset_t4", "cycle_split", "params:inference"], "raw_cycles", name="select_raw_cycles"),
        node(correct_windows, "raw_cycles", "corrected_cycles", name="correct_windows"),
        node(prepare_cycles, ["corrected_cycles", "pdm_config"], ["cycle_samples", "cycles_missing_setpoints"], name="prepare_cycles"),
        node(check_phases, "cycle_samples", "phase_status", name="check_phases"),
        node(build_cycle_features, ["cycle_samples", "phase_status", "cycles_missing_setpoints", "dataset_t5", "cycle_split",
                                    "pdm_config"], ["cycle_features", "cycle_setpoints"], name="build_cycle_features"),
        node(compute_residuals, ["cycle_features", "cycle_setpoints", "frozen_model"], "inference_residuals",
             name="compute_residuals"),
        node(score_cycles, ["inference_residuals", "cycle_samples", "cycle_setpoints", "phase_status", "cycles_missing_setpoints",
                            "dataset_t5", "cycle_split", "frozen_model", "pdm_config"], "inference_results", name="score_cycles"),
        node(compare_with_test, ["inference_results", "test_rows_scored", "frozen_model"], "inference_check",
             name="compare_with_test"),
    ])
