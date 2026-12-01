"""Einfrieren vor jeder Testauswertung.

- Modelle der Ränge 1–3 einmal auf den Trainingszyklen angepasst (gleiche Klassen und Einstellungen wie
  pdm.models.fit_score); Grenzwert = Quantil q der normalen Validierungsscores
- Prüfung: die angepassten Modelle reproduzieren die Validierungsscores der Modellsuche (max. |Δ| < 1e-9)
- Ablage im Format von models/frozen_t5 (FrozenModelDataset, mit SHA-256-Liste)
"""
import json
import logging

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.neural_network import MLPRegressor
from sklearn.svm import OneClassSVM

from pdm import models, residualize
from pdm.pca import model_inputs, t2_spe

from ...datasets.frozen_model_dataset import model_file

LOG = logging.getLogger(__name__)


def _fit(family, params, X, cfg):
    """Gleiche Modelle wie pdm.models.fit_score, aber das angepasste Objekt wird zurückgegeben."""
    if family == "LOF":
        return LocalOutlierFactor(novelty=True, contamination="auto", **params).fit(X)
    if family == "Isolation Forest":
        return IsolationForest(random_state=cfg["seed"], n_jobs=-1, **params).fit(X)
    if family == "OCSVM":
        return OneClassSVM(kernel="rbf", **params).fit(X)
    if family == "Autoencoder":
        return [MLPRegressor(hidden_layer_sizes=tuple(params["hidden_layer_sizes"]), alpha=params["alpha"], activation="relu",
                             solver="adam", early_stopping=True, validation_fraction=0.15, n_iter_no_change=10,
                             max_iter=cfg["models"]["autoencoder_max_iter"], random_state=seed).fit(X, X)
                for seed in cfg["models"]["autoencoder_seeds"]]
    return None                                                          # T² + SPE: nur PCA


def _score(family, model, inputs, Z, pca):
    if family in ("LOF", "Isolation Forest"):
        return -model.score_samples(inputs)
    if family == "OCSVM":
        return -model.decision_function(inputs)
    if family == "Autoencoder":
        return np.mean([np.mean(np.square(inputs - m.predict(inputs)), axis=1) for m in model], axis=0)
    return np.column_stack(t2_spe(pca, Z))


def freeze_models(validation_core_criteria, selected, search_configurations, search_grid_results, validation_rows,
                  validation_scores, validation_features, validation_setpoints, residuals_training, scaler, compressors,
                  recipe_regressor, pca, c_stats, cfg):
    """Ränge 1–3 anpassen, Grenzwerte setzen, Reproduktion prüfen; Rückgabe = Inhalt des Modellordners."""
    pca_model = pca["pca"]
    Z_train = residualize.standardized(residuals_training[[f"residual__{f}" for f in compressors["residual_features"]]], compressors)
    train_in = model_inputs(pca_model, Z_train, c_stats)
    resid = residualize.normalized_residuals(validation_features, validation_setpoints, scaler, compressors, recipe_regressor)
    Z_val = residualize.standardized(resid, compressors)
    val_in = model_inputs(pca_model, Z_val, c_stats)
    is_clean = validation_rows.deviation.eq("keine").to_numpy()
    configurations, thresholds, checks = {}, {}, {}
    for _, c in validation_core_criteria.head(3).iterrows():
        params = json.loads(c.params)
        name = f"{c.variant} / {c.family}"
        saved = {"model": _fit(c.family, params, train_in[c.variant], cfg), "variant": c.variant, "family": c.family,
                 "params": params, "n_train": len(residuals_training)}
        s = _score(c.family, saved["model"], val_in[c.variant], Z_val, pca_model)
        checks[name] = float(np.max(np.abs(s - validation_scores[models.score_key(c.variant, c.family, c.params)])))
        tau = np.atleast_1d(np.quantile(s[is_clean], c.q, axis=0))
        thresholds[name] = {"file": model_file(c.variant, c.family), "q": float(c.q), "threshold": tau.tolist(), "rank": int(c["rank"])}
        configurations[name] = {"file": thresholds[name]["file"], "saved": saved}
        LOG.info("%s: max |Δ| Validierungsscores %.2e, τ %s", name, checks[name], tau)
    assert all(v < 1e-9 for v in checks.values()), f"Validierungsscores nicht reproduziert: {checks}"
    frozen = {"scaler": scaler, "compressors": compressors, "recipe_regressor": recipe_regressor, "pca": pca,
              "c_variant_log_t2_spe_stats": c_stats, "residuals_training": residuals_training,
              "validation_scores": validation_scores, "validation_rows": validation_rows,
              "validation_core_criteria": validation_core_criteria, "search_configurations": search_configurations,
              "search_grid_results": search_grid_results, "selected": selected, "configurations": configurations,
              "thresholds": {"rule": "Score > τ (T² + SPE: eine der beiden Kennzahlen über ihrem Grenzwert); "
                                     "τ = Quantil q der normalen Validierungsscores",
                             "main_configuration": f"{selected['variant']} / {selected['family']}",
                             "configurations": thresholds, "validation_reproduction_max_abs_diff": checks}}
    return frozen, {"validation_reproduction_max_abs_diff": checks, "thresholds": thresholds}
