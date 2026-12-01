"""Modellsuche und Auswahl auf der Validierung.

- Eingänge A (standardisierte Residuen Z), B (PCA-Komponenten), C (B + log T², log SPE)
- pdm.models.run_search: 13 Konfigurationen, Gitter aus config.yaml; je Konfiguration höchster ehrlicher MCC über
  40 Richtungen bei q 0,95, innerhalb 0,02 die einfachste Einstellung
- Quantil gleicher Fehlalarmrate (pdm.thresholds), Kernkriterien K1–K6 (pdm.evaluation.core_criteria)
- Rangfolge: erfüllte Kriterien absteigend, dann MCC absteigend; Rang 1 = Hauptkonfiguration
"""
import json
import logging

import numpy as np
import pandas as pd

from pdm import evaluation as ev_mod
from pdm import models, residualize, thresholds
from pdm.pca import model_inputs

from ..common import ordered

LOG = logging.getLogger(__name__)


def run_model_search(validation_rows, validation_features, validation_setpoints, residuals_training, split, scaler,
                     compressors, recipe_regressor, pca, c_stats, cfg):
    """Alle Modellfamilien und Einstellungen auf Training anpassen, auf der Validierung bewerten (≈ 40 min)."""
    train_keys = ordered(split, "train").cycle_key.tolist()
    assert residuals_training.cycle_key.tolist() == train_keys, "Reihenfolge der Trainingszyklen weicht ab."
    resid = residualize.normalized_residuals(validation_features, validation_setpoints, scaler, compressors, recipe_regressor)
    Z_val = residualize.standardized(resid, compressors)
    Z_train = residualize.standardized(residuals_training[[f"residual__{f}" for f in compressors["residual_features"]]], compressors)
    train_in, val_in = model_inputs(pca["pca"], Z_train, c_stats), model_inputs(pca["pca"], Z_val, c_stats)
    evaluation = thresholds.Evaluation(validation_rows, [d["name"] for d in cfg["deviations"]["validation"]],
                                       cfg["thresholds"]["n_repeats"])
    grid_results, configurations, scores = models.run_search({v: (train_in[v], val_in[v]) for v in "ABC"}, evaluation, cfg,
                                                             pca["pca"], Z_val)
    LOG.info("Modellsuche: %d Gitterpunkte, %d Konfigurationen", len(grid_results), len(configurations))
    return grid_results, configurations, scores


def rank_configurations(configurations, validation_scores, validation_rows, validation_setpoints, cfg):
    """Quantil, Grenzwert τ und Kernkriterien K1–K6 je Konfiguration; Rangfolge und Auswahl."""
    evaluation = thresholds.Evaluation(validation_rows, [d["name"] for d in cfg["deviations"]["validation"]],
                                       cfg["thresholds"]["n_repeats"])
    boot = ev_mod.bootstrap_rows(validation_rows.loc[evaluation.is_clean, "recipe_id"].to_numpy(),
                                 cfg["thresholds"]["bootstrap_resamples"])
    rows = []
    for _, c in configurations.iterrows():
        s = validation_scores[models.score_key(c.variant, c.family, c.params)]
        q, by_q = evaluation.choose_quantile(s, cfg["thresholds"]["quantiles"], cfg["thresholds"]["target_fpr"])
        crit = ev_mod.core_criteria(evaluation, s, q, validation_setpoints, cfg, boot)
        tau = np.atleast_1d(evaluation.final_threshold(s, q))
        flags, _ = thresholds.ranked(s, tau)
        at_tau = {f"detection_at_tau__{d}": float(flags[evaluation.positive[d]].mean()) for d in evaluation.deviations}
        rows.append({"variant": c.variant, "family": c.family, "params": c.params, "q": q, "tau": json.dumps(tau.tolist()),
                     "FPR": crit["FPR"], "FPR_sd": crit["FPR_sd"], "MCC": crit["MCC"], "ROC_AUC": crit["ROC_AUC"],
                     "coverage": crit["coverage"], "covered": crit["covered"], "max_abs_rho": crit["max_abs_rho"],
                     "max_rho_setpoint": max((k for k in crit if k.startswith("rho__")), key=lambda k: abs(crit[k])).replace("rho__", ""),
                     "threshold_CV": crit["threshold_CV"], **{k: bool(v) for k, v in crit["criteria"].items()},
                     "passed": crit["passed"], "FPR_at_tau": float(flags[evaluation.is_clean].mean()),
                     **{k: v for k, v in crit.items() if k.startswith(("detection__", "rho__"))}, **at_tau,
                     **{f"FPR_by_q__{k}": v for k, v in by_q.items()}})
    table = pd.DataFrame(rows).sort_values(["passed", "MCC"], ascending=False).reset_index(drop=True)
    table.insert(0, "rank", range(1, len(table) + 1))
    best = table.iloc[0]
    selected = {"variant": best.variant, "family": best.family, "params": best.params, "q": float(best.q),
                "tau": json.loads(best.tau), "passed": int(best.passed), "MCC": float(best.MCC),
                "comparison": [f"{r.variant} / {r.family}" for _, r in table.iloc[1:3].iterrows()],
                "rule": "erfüllte Kriterien K1–K6 absteigend, dann MCC absteigend (wie T3)"}
    LOG.info("Auswahl: %s", selected)
    return table, selected
