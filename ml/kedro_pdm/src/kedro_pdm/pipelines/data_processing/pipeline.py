"""Rohdaten → korrigierte Aufzeichnungsfenster → Zyklustabelle mit Aufteilung."""
from kedro.pipeline import Pipeline, node, pipeline

from .nodes import assign_cycle_split, check_recording_windows, correct_recording_windows, summarize_split


def create_pipeline(**kwargs) -> Pipeline:
    return pipeline([
        node(correct_recording_windows, "dataset_t4", ["dataset_t5", "window_fix_log"], name="correct_recording_windows"),
        node(check_recording_windows, ["dataset_t5", "window_fix_log"], "window_fix_checks", name="check_recording_windows"),
        node(assign_cycle_split, ["dataset_t5", "pdm_config"], "cycle_split", name="assign_cycle_split"),
        node(summarize_split, "cycle_split", "split_summary", name="summarize_split"),
    ], namespace=None)
