"""Merkmale → normierte Rezeptur-Residuen (103) → PCA (47 Komponenten); Regressorvergleich als Prüfung."""
from kedro.pipeline import Pipeline, node, pipeline

from .nodes import compare_regressors, describe_preparation, fit_pca, fit_residualization

TRAIN = ["features_train_validation", "setpoints_train_validation", "cycle_split"]


def create_pipeline(**kwargs) -> Pipeline:
    return pipeline([
        node(fit_residualization, [*TRAIN, "selected_features", "feature_manifest", "pdm_config"],
             ["scaler", "compressors", "recipe_regressor", "residuals_training", "residual_duplicates", "residualization_facts"],
             name="fit_residualization"),
        node(compare_regressors, [*TRAIN, "selected_features", "scaler", "compressors", "pdm_config"], "regressor_ranking",
             name="compare_regressors"),
        node(fit_pca, ["residuals_training", "compressors", "pdm_config"], ["pca", "c_variant_log_t2_spe_stats"], name="fit_pca"),
        node(describe_preparation, [*TRAIN, "selected_features", "scaler", "compressors", "pca", "residuals_training",
                                    "residualization_facts", "pdm_config"], "preparation_facts", name="describe_preparation"),
    ])
