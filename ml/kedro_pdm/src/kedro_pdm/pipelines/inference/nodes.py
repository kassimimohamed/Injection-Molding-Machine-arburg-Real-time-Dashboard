"""Bewertung neuer Zyklen mit dem eingefrorenen Modell – dieselbe Kette wie das Dashboard-Backend
(api/pdm_dashboard/model_service.py, ModelService.score_cycles):

Rohaufzeichnung → Fensterkorrektur → Phasenprüfung → 168 Merkmale (Auffüllwerte aus den Trainingszyklen) →
103 normierte Residuen → Score A / Autoencoder → Status (OK / Auffällig / Nicht bewertet).

Eingang im Beispiel: die normalen Testzyklen in ihrer Originalaufzeichnung (T4-Datensatz, unkorrigierte Fenster), also
so, wie der Collector sie aus der Messgrafik liefert. Prüfung: Ergebnis = eingefrorene Testscores der Pipeline evaluation.
"""
import logging

import numpy as np
import pandas as pd

from pdm import explain, phase_check, residualize, window
from pdm import features as pdm_features
from pdm.data import SETPOINT_COLUMNS, cycle_setpoints, prepare_samples

from ..common import config_tag

LOG = logging.getLogger(__name__)
RAW_SETPOINTS = ["heizzone_5_setpoint_cycle", "influx_nachdruckhoehe_1_bar", "influx_nachdruckzeit_s",
                 "influx_restkuehlzeit_s", "influx_einspritzstrom_2_cm3_per_s"]
STATUS_OK, STATUS_FLAGGED, STATUS_NOT_RATED = "OK", "Auffällig", "Nicht bewertet"


def recipe_key(values) -> str:
    """Rezeptur als Text T/p/t/tc/V (z. B. 235/450/0.5/2/15)."""
    return "/".join(f"{float(v):g}" for v in values)


def select_raw_cycles(dataset_t4, split, params):
    """Beispieleingang: Originalaufzeichnungen der gewählten Teildatensätze (ohne Fensterkorrektur)."""
    keys = split.loc[split.split.isin(params["splits"]), "cycle_key"]
    return dataset_t4[dataset_t4.cycle_key.isin(keys)].reset_index(drop=True)


def correct_windows(raw_cycles):
    """Aufzeichnungsfenster je Zyklus korrigieren (pdm.window), wie der T5-Datensatz."""
    return pd.concat([window.correct_cycle(c)[0] for _, c in raw_cycles.groupby("cycle_key", sort=False)], ignore_index=True)


def prepare_cycles(corrected, cfg):
    """Abtastwerte wie in der Merkmalsberechnung; Zyklen mit fehlenden Einstellwerten (vor dem Runden der Heizzone)."""
    missing = corrected.groupby("cycle_key")[RAW_SETPOINTS].median().isna().any(axis=1)
    samples = prepare_samples(corrected, cfg)
    return samples, sorted(missing.index[missing])


def check_phases(samples):
    """Phasenprüfung: fehlt eine Phase (z. B. Düse verstopft), wird der Zyklus nicht bewertet."""
    return phase_check.check_cycles(samples)


def build_cycle_features(samples, phase_status, missing, dataset_t5, split, cfg):
    """168 Merkmale der bewertbaren Zyklen; Auffüllwerte aus den 441 Trainingszyklen (wie pdm.features.build_features)."""
    values = cycle_setpoints(samples)
    rated = [k for k in samples.cycle_key.unique() if k not in set(missing) and not values.loc[k].isna().any()
             and phase_status.at[k, "status"] == phase_check.STATUS_OK]
    t5_samples = prepare_samples(dataset_t5, cfg)
    train_table = split.loc[split.split.eq("train"), ["cycle_key", "recipe_id", "split"]]     # wie ModelService
    train_frame = pdm_features.own_cycle_samples(t5_samples[t5_samples.cycle_key.isin(train_table.cycle_key)], train_table,
                                                 cfg["features"]["stroke_speed_limit"])
    t5_setpoints = cycle_setpoints(t5_samples)
    ids = split.set_index("cycle_key")["recipe_id"]
    recipe_ids = {recipe_key(row): int(ids[key]) for key, row in t5_setpoints.iterrows()}
    table = pd.DataFrame({"cycle_key": rated, "recipe_id": [recipe_ids.get(recipe_key(values.loc[k]), -1) for k in rated],
                          "split": "test_unseen_recipe"})
    new = table[~table.cycle_key.isin(train_table.cycle_key)]
    own = pdm_features.own_cycle_samples(samples[samples.cycle_key.isin(new.cycle_key)], new, cfg["features"]["stroke_speed_limit"])
    filled = pdm_features.fill_cycle_reported_values(pd.concat([train_frame, own]), pd.concat([train_table, new]),
                                                     cfg["features"]["cycle_time_after_ejection_s"])
    grouped = filled[filled.cycle_key.isin(table.cycle_key)].groupby("cycle_key", sort=False)
    families = [grouped.apply(lambda c: pdm_features.physical_features(c, cfg["data"]["high_frequency_signals"])),
                grouped.apply(pdm_features.cross_signal_features),
                grouped.apply(lambda c: pdm_features.scalar_features(c, cfg["data"]["process_signals"])),
                grouped.apply(pdm_features.core_features).replace([np.inf, -np.inf], np.nan)]
    features = pd.concat(families, axis=1).loc[rated]
    features.index.name = "cycle_key"
    return features, values


def compute_residuals(features, setpoints, frozen):
    """103 normierte Residuen (eingefrorene Skalierung, Kappung und Rezeptur-Regressor)."""
    residuals = residualize.normalized_residuals(features, setpoints.loc[features.index], frozen["scaler"], frozen["compressors"],
                                                 frozen["recipe_regressor"])
    return residuals.rename(columns=lambda c: f"residual__{c}")


def score_cycles(residuals, samples, setpoints, phase_status, missing, dataset_t5, split, frozen, cfg):
    """Score der Hauptkonfiguration; Status je Zyklus wie im Dashboard (Score > τ → Auffällig)."""
    f = explain.score_function(frozen)
    tau = float(frozen["configurations"][frozen["main"]]["threshold"][0])
    scores = dict(zip(residuals.index, f(residuals.to_numpy(float)))) if len(residuals) else {}
    t5_setpoints = cycle_setpoints(prepare_samples(dataset_t5, cfg))
    train_recipes = {recipe_key(t5_setpoints.loc[k]) for k in split.loc[split.split.eq("train"), "cycle_key"]}
    rows = []
    for key in samples.cycle_key.unique():
        rk = recipe_key(setpoints.loc[key])
        row = {"cycle_key": key, "recipe": rk, "recipe_known": rk in train_recipes, "score": scores.get(key), "tau": tau}
        if key in set(missing) or setpoints.loc[key].isna().any():
            row.update(status=STATUS_NOT_RATED, reason="Einstellwerte fehlen", recipe=None, recipe_known=None)
        elif phase_status.at[key, "status"] != phase_check.STATUS_OK:
            row.update(status=STATUS_NOT_RATED, reason=f"Phasenkontrolle: {phase_status.at[key, 'missing_phases']}")
        else:
            row.update(status=STATUS_FLAGGED if scores[key] > tau else STATUS_OK, reason="")
        rows.append(row)
    results = pd.DataFrame(rows)
    LOG.info("Bewertet: %s", results.status.value_counts().to_dict())
    return results


def compare_with_test(results, test_rows_scored, frozen):
    """Inferenzweg (Originalfenster → Korrektur → Score) = eingefrorene Testscores."""
    tag = config_tag(frozen["main"])
    ref = test_rows_scored[test_rows_scored.deviation.eq("keine")].set_index("cycle_key")
    r = results.set_index("cycle_key").reindex(ref.index)
    ratio = r.score / r.tau
    diff = float(np.nanmax(np.abs(ratio.to_numpy(float) - ref[f"ratio__{tag}"].to_numpy(float))))
    alarm = r.status.ne(STATUS_OK)
    same_alarm = bool(alarm.eq(ref[f"alarm__{tag}"].astype(bool)).all())
    return {"passed": diff < 1e-9 and same_alarm and not r.status.isna().any(), "cycles": len(ref), "max_abs_diff_ratio": diff,
            "alarme_gleich": same_alarm, "status": {k: int(v) for k, v in results.status.value_counts().items()}}
