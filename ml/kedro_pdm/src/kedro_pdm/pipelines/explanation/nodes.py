"""Erklärung der Fehlalarme mit Kernel-SHAP (Einstellungen wie im Bewertungsdienst).

f = 103 normierte Residuen → Score A / Autoencoder (pdm.explain.score_function); Hintergrund 100 Trainingszyklen
(Seed 0); nsamples 2 · M + 2048; l1_reg aus. Zusammenfassung je Signal und Teilsystem: Summe der |SHAP| (explain.aggregate).
Die Werte entsprechen dem Originallauf bis auf die Stichprobenstreuung von Kernel-SHAP (dort ein Zufallsstrom über alle Zyklen).
"""
import logging
import time

import pandas as pd

from pdm import explain

LOG = logging.getLogger(__name__)


def select_false_alarms(inference_results, inference_residuals):
    """Normale Testzyklen mit Status „Auffällig“ (Fehlalarme mit Score; Phasen-Alarme haben keine Residuen)."""
    keys = inference_results.loc[inference_results.status.eq("Auffällig"), "cycle_key"]
    return inference_residuals.loc[keys]


def explain_cycles(residuals, frozen, params):
    """Kernel-SHAP je Zyklus und Merkmal; Erwartungswert und Rechenzeit."""
    features = list(frozen["compressors"]["residual_features"])
    background = explain.background_sample(frozen, params["background_size"], seed=params["background_seed"])
    nsamples = 2 * len(features) + 2048
    t0 = time.perf_counter()
    values, expected = explain.shap_values(explain.score_function(frozen), residuals.to_numpy(float), background, nsamples,
                                           seed=params["seed"])
    seconds = time.perf_counter() - t0
    LOG.info("SHAP für %d Zyklen in %.0f s", len(residuals), seconds)
    table = pd.DataFrame(values, index=residuals.index, columns=features)
    return table, {"cycles": len(residuals), "nsamples": nsamples, "expected_value": expected, "seconds": seconds,
                   "seconds_per_cycle": seconds / max(len(residuals), 1)}


def aggregate_contributions(shap_table, frozen):
    """Summe der |SHAP| je Signal und je Teilsystem (Zuordnung explain.feature_map) sowie das Top-Teilsystem je Zyklus."""
    mapping = explain.feature_map(list(frozen["compressors"]["residual_features"]))
    signal = explain.aggregate(shap_table.to_numpy(), mapping, "signal").set_index(shap_table.index)
    subsystem = explain.aggregate(shap_table.to_numpy(), mapping, "subsystem").set_index(shap_table.index)
    subsystem["top_subsystem"] = subsystem.idxmax(axis=1)
    subsystem["top_signal"] = signal.idxmax(axis=1)
    return signal.reset_index(), subsystem.reset_index()
