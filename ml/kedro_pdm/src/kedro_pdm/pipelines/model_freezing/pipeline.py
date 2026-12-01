"""Auswahl → angepasste Modelle der Ränge 1–3 und Grenzwerte → eingefrorener Modellordner (vor dem Test)."""
from kedro.pipeline import Pipeline, node, pipeline

from .nodes import freeze_models


def create_pipeline(**kwargs) -> Pipeline:
    return pipeline([
        node(freeze_models, ["validation_core_criteria", "selected_configuration", "search_configurations",
                             "search_grid_results", "validation_rows", "validation_scores", "validation_features",
                             "validation_setpoints", "residuals_training", "scaler", "compressors", "recipe_regressor", "pca",
                             "c_variant_log_t2_spe_stats", "pdm_config"],
             ["frozen_model", "freeze_checks"], name="freeze_models"),
    ])
