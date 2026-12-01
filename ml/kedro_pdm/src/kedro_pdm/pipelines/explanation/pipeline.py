"""Bewertete Zyklen → Kernel-SHAP der Fehlalarme → Beiträge je Signal und Teilsystem."""
from kedro.pipeline import Pipeline, node, pipeline

from .nodes import aggregate_contributions, explain_cycles, select_false_alarms


def create_pipeline(**kwargs) -> Pipeline:
    return pipeline([
        node(select_false_alarms, ["inference_results", "inference_residuals"], "false_alarm_residuals", name="select_false_alarms"),
        node(explain_cycles, ["false_alarm_residuals", "frozen_model", "params:explanation"], ["shap_values", "shap_run_info"],
             name="explain_cycles"),
        node(aggregate_contributions, ["shap_values", "frozen_model"], ["shap_by_signal", "shap_by_subsystem"],
             name="aggregate_contributions"),
    ])
