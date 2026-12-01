"""Zyklen → Merkmale (Training/Validierung), Merkmalsfilter, Validierungssatz mit synthetischen Abweichungen."""
from kedro.pipeline import Pipeline, node, pipeline

from .nodes import build_training_features, build_validation_set, select_features


def create_pipeline(**kwargs) -> Pipeline:
    return pipeline([
        node(build_training_features, ["dataset_t5", "cycle_split", "pdm_config"],
             ["features_train_validation", "setpoints_train_validation", "feature_manifest"], name="build_training_features"),
        node(select_features, ["features_train_validation", "feature_manifest", "cycle_split", "pdm_config"],
             ["selected_features", "filter_removed"], name="select_features"),
        node(build_validation_set, ["dataset_t5", "cycle_split", "pdm_config"],
             ["validation_rows", "validation_features", "validation_setpoints"], name="build_validation_set"),
    ])
