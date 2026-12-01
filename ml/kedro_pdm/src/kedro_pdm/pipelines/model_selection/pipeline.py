"""Residuen → Modellsuche (4 Familien × Varianten A/B/C + T² + SPE) → Rangfolge nach den Kernkriterien."""
from kedro.pipeline import Pipeline, node, pipeline

from .nodes import rank_configurations, run_model_search


def create_pipeline(**kwargs) -> Pipeline:
    return pipeline([
        node(run_model_search, ["validation_rows", "validation_features", "validation_setpoints", "residuals_training",
                                "cycle_split", "scaler", "compressors", "recipe_regressor", "pca",
                                "c_variant_log_t2_spe_stats", "pdm_config"],
             ["search_grid_results", "search_configurations", "validation_scores"], name="run_model_search"),
        node(rank_configurations, ["search_configurations", "validation_scores", "validation_rows", "validation_setpoints",
                                   "pdm_config"],
             ["validation_core_criteria", "selected_configuration"], name="rank_configurations"),
    ])
