"""Registrierte Pipelines.

__default__ (= training): Rohdaten → Fensterkorrektur → Aufteilung → Merkmale → Residuen/PCA → Modellsuche →
Einfrieren → Test → Kriterien → Abgleich mit dem Modelllauf T5. Dauer ≈ 1 h (Modellsuche ≈ 40 min).
inference: Bewertung neuer Zyklen mit dem eingefrorenen Modell (Logik des Dashboard-Backends).
explanation: Kernel-SHAP für die Fehlalarme des Tests.
"""
from kedro.pipeline import Pipeline

from kedro_pdm.pipelines import (data_processing, evaluation, explanation, feature_engineering, inference,
                                 model_freezing, model_selection, preprocessing, verification)


def register_pipelines() -> dict[str, Pipeline]:
    stages = {
        "data_processing": data_processing.create_pipeline(),
        "feature_engineering": feature_engineering.create_pipeline(),
        "preprocessing": preprocessing.create_pipeline(),
        "model_selection": model_selection.create_pipeline(),
        "model_freezing": model_freezing.create_pipeline(),
        "evaluation": evaluation.create_pipeline(),
        "verification": verification.create_pipeline(),
        "inference": inference.create_pipeline(),
        "explanation": explanation.create_pipeline(),
    }
    training = sum((stages[n] for n in ["data_processing", "feature_engineering", "preprocessing", "model_selection",
                                        "model_freezing", "evaluation", "verification"]), Pipeline([]))
    return {**stages, "training": training, "__default__": training}
