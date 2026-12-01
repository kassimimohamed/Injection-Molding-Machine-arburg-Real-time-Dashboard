"""Abgleich der Kedro-Ergebnisse mit dem dokumentierten Modelllauf T5 (Reproduzierbarkeit).

Referenzen: data/derived/dataset_t5.parquet, results/t5/split_t5.csv, models/frozen_t5 (nach SHA-256-Prüfung),
results/t5/step6/test_rows_scored.csv und test_results.json. Ergebnis: Bericht je Prüfung (bestanden / Abweichung).
"""
import logging

import numpy as np
import pandas as pd

from ..common import config_tag

LOG = logging.getLogger(__name__)
TOL = 1e-9


def _max_diff(a, b) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape:
        return float("inf")
    return float(np.nanmax(np.abs(a - b))) if a.size else 0.0


def compare_with_reference(dataset_t5, cycle_split, frozen_model, test_rows_scored, test_results,
                           ref_dataset_t5, ref_split, ref_frozen_model, ref_test_rows, ref_test_results) -> dict:
    """Vergleicht Daten, Aufteilung, Vorverarbeitung, Validierungsscores, Grenzwerte und Testergebnisse."""
    checks = {}
    checks["dataset_t5_identisch"] = {"passed": bool(dataset_t5.equals(ref_dataset_t5)), "rows": len(dataset_t5)}
    split = cycle_split.set_index("cycle_key")
    ref = ref_split.set_index("cycle_key").reindex(split.index)
    checks["aufteilung_identisch"] = {"passed": bool(split.split.eq(ref.split).all() and split.recipe_id.eq(ref.recipe_id).all()),
                                      "counts": {k: int(v) for k, v in split.split.value_counts().items()}}
    new, old = frozen_model, ref_frozen_model
    same_features = list(new["compressors"]["residual_features"]) == list(old["compressors"]["residual_features"])
    checks["residuenmerkmale_identisch"] = {"passed": same_features, "n": len(new["compressors"]["residual_features"])}
    cols = [f"residual__{f}" for f in old["compressors"]["residual_features"]]
    d = _max_diff(new["residuals_training"][cols], old["residuals_training"][cols]) if same_features else float("inf")
    checks["trainingsresiduen"] = {"passed": d < TOL, "max_abs_diff": d}
    checks["pca_komponenten"] = {"passed": new["pca"]["n_components_95"] == old["pca"]["n_components_95"],
                                 "n": int(new["pca"]["n_components_95"])}
    keys = sorted(old["validation_scores"].files)
    diffs = {k: _max_diff(new["validation_scores"][k], old["validation_scores"][k]) for k in keys}
    worst = max(diffs.values()) if diffs else float("inf")
    checks["validierungsscores_alle_gitterpunkte"] = {"passed": set(new["validation_scores"].files) == set(keys) and worst < TOL,
                                                      "keys": len(keys), "max_abs_diff": worst}
    checks["hauptkonfiguration"] = {"passed": new["main"] == old["main"], "main": new["main"]}
    for name, c in old["configurations"].items():
        n = new["configurations"].get(name)
        dt = _max_diff(n["threshold"], c["threshold"]) if n else float("inf")
        checks[f"grenzwert {name}"] = {"passed": bool(n) and n["q"] == c["q"] and dt < TOL, "q": c["q"], "tau": n["threshold"] if n else None,
                                       "max_abs_diff": dt}
    rows = test_rows_scored.set_index("cycle_key")
    ref_rows = ref_test_rows.set_index("cycle_key").reindex(rows.index)
    for name in old["configurations"]:
        tag = config_tag(name)
        dr = _max_diff(rows[f"ratio__{tag}"], ref_rows[f"ratio__{tag}"])
        same_alarm = bool(rows[f"alarm__{tag}"].astype(bool).eq(ref_rows[f"alarm__{tag}"].astype(bool)).all())
        checks[f"testscores {name}"] = {"passed": dr < TOL and same_alarm, "rows": len(rows), "max_abs_diff_ratio": dr,
                                        "alarme_gleich": same_alarm}
        a, b = test_results["results"][name], ref_test_results["results"][name]
        metrics = ["FPR__test_seen", "FPR__test_unseen", "MCC", "ROC_AUC", "coverage", "max_abs_rho", "threshold_CV"]
        dm = max(abs(float(a[m]) - float(b[m])) for m in metrics)
        checks[f"kriterien {name}"] = {"passed": dm < TOL and a["passed"] == b["passed"], "passed_K1_K8": a["passed"],
                                       "max_abs_diff_metrics": dm}
    report = {"all_passed": all(c["passed"] for c in checks.values()), "checks": checks}
    LOG.info("Abgleich mit T5: %s", "bestanden" if report["all_passed"] else "ABWEICHUNG")
    return report
