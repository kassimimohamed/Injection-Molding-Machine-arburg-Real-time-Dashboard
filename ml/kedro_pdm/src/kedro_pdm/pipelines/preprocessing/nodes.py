"""Residualisierung und PCA, angepasst nur auf den Trainingszyklen.

1. Skalierung, Kappung, Rezeptur-Regressor mit Residuen außerhalb der Falte, Sprungregel, Duplikate, Standardisierung
   (pdm.residualize.fit_pipeline)
2. Regressorvergleich (6 Familien, 48 Einstellungen, GroupKFold(5) nach Rezeptur); der gewählte Regressor muss dem in
   config.yaml entsprechen, sonst Abbruch (wie Schritt 3)
3. PCA 95 % mit T² und SPE; Kennzahlen Einstellwert-R² und Anteil der Heizzone an HK 1 vor/nach
"""
import logging

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pdm import pca as pca_mod
from pdm import residualize
from pdm.data import SETPOINT_COLUMNS

from ..common import ordered

LOG = logging.getLogger(__name__)
SETPOINT_LABELS = ["Zylinderheizzone 5 Sollwert", "Nachdruckhöhe", "Nachdruckzeit", "Restkühlzeit", "Einspritzvolumenstrom"]


def _training(features, setpoints, split):
    train = ordered(split, "train")
    return train, features.loc[train.cycle_key], setpoints.loc[train.cycle_key]


def _scaled_compressed(train_f, selected, scaler, compressors):
    """Skalierte und gekappte Trainingsmerkmale Y (Zielgrößen des Rezeptur-Regressors)."""
    X = ((train_f[selected].fillna(scaler["median"]) - scaler["median"]) / scaler["scale"]).to_numpy(float)
    return compressors["feature_compressor"].transform(X), X


def fit_residualization(features, setpoints, split, selected, manifest, cfg):
    """Anpassung aller Vorverarbeitungsschritte auf den 441 Trainingszyklen (pdm.residualize.fit_pipeline)."""
    train, train_f, train_s = _training(features, setpoints, split)
    recipe = train.recipe_id.to_numpy()
    prepared = residualize.fit_pipeline(train_f, train_s, recipe, selected, manifest, cfg)
    fold_id = prepared["regressor"]["fold_assignment"]
    table = prepared["residuals_training"].add_prefix("residual__").assign(
        cycle_key=train.cycle_key.to_numpy(), recipe_id=recipe, fold=fold_id.to_numpy(),
        **{c: train_s[c].to_numpy() for c in SETPOINT_COLUMNS}).reset_index(drop=True)
    Y, X = _scaled_compressed(train_f, selected, prepared["scaler"], prepared["compressors"])
    facts = {"train_cycles": len(train), "train_recipes": int(train.recipe_id.nunique()),
             "features_after_filter": len(selected),
             "scaling_fallback_features": int((prepared["scaler"]["scale_source"] != "IQR").sum()),
             "compressed_cells_share": float(np.mean(np.abs(Y - X) > 1e-12)),
             "residual_jump_removed": len(prepared["residual_jump"]), "duplicates_removed": len(prepared["duplicates"]),
             "residual_features": len(prepared["compressors"]["residual_features"])}
    return prepared["scaler"], prepared["compressors"], prepared["regressor"], table, prepared["duplicates"], facts


def _regressor_candidates():
    """Gleiche 48 Einstellungen wie in Schritt 3."""
    for alpha in [0.01, 0.1, 1, 10, 100]:
        yield "Ridge", {"alpha": alpha}, make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    for n in [1, 2, 3, 4, 5]:
        yield "PLS", {"n_components": n}, make_pipeline(StandardScaler(), PLSRegression(n_components=n, scale=False, max_iter=1000))
    for k in [3, 5, 10, 20, 40]:
        for w in ["uniform", "distance"]:
            yield "kNN", {"k": k, "weights": w}, make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=k, weights=w))
    for cls, name in [(RandomForestRegressor, "Random Forest"), (ExtraTreesRegressor, "Extra Trees")]:
        for n in [200, 500]:
            for leaf in [2, 5, 10]:
                for mf in [0.6, 1.0]:
                    yield name, {"n_estimators": n, "min_samples_leaf": leaf, "max_features": mf}, cls(
                        n_estimators=n, min_samples_leaf=leaf, max_features=mf, random_state=42, n_jobs=-1)
    for lr in [0.05, 0.1]:
        for depth in [2, 3]:
            yield "HistGradientBoosting", {"learning_rate": lr, "max_depth": depth}, MultiOutputRegressor(
                HistGradientBoostingRegressor(learning_rate=lr, max_depth=depth, max_iter=200, early_stopping=False,
                                              random_state=42), n_jobs=-1)


def compare_regressors(features, setpoints, split, selected, scaler, compressors, cfg):
    """Median |Fehler| je zurückgehaltener Falte, Mittel ± Std über 5 Falten; kleinstes Mittel gewinnt."""
    train, train_f, train_s = _training(features, setpoints, split)
    S = train_s[SETPOINT_COLUMNS].to_numpy(float)
    Y, _ = _scaled_compressed(train_f, selected, scaler, compressors)
    folds = list(GroupKFold(n_splits=cfg["residualize"]["n_folds"]).split(S, groups=train.recipe_id.to_numpy()))
    rows = []
    for family, params, model in _regressor_candidates():
        scores = []
        for fit_rows, held_out in folds:
            prediction = np.asarray(clone(model).fit(S[fit_rows], Y[fit_rows]).predict(S[held_out])).reshape(len(held_out), -1)
            scores.append(float(np.median(np.abs(Y[held_out] - prediction))))
        rows.append({"family": family, "settings": ", ".join(f"{k}={v}" for k, v in params.items()), "params": params,
                     "mean": float(np.mean(scores)), "std": float(np.std(scores)), "fold_scores": scores})
        LOG.info("%s %s: %.4f ± %.4f", family, params, np.mean(scores), np.std(scores))
    ranking = pd.DataFrame(rows).sort_values(["mean", "std"]).reset_index(drop=True)
    best, config = ranking.iloc[0], cfg["residualize"]["regressor"]
    same = (best.family == config["family"] and best.params["learning_rate"] == config["learning_rate"]
            and best.params["max_depth"] == config["max_depth"])
    assert same, f"Gewählter Regressor {best.family} {best.params} weicht von config.yaml ab."
    return ranking.drop(columns="params").assign(rank=range(1, len(ranking) + 1))


def fit_pca(residuals_training, compressors, cfg):
    """PCA 95 % auf den standardisierten Trainingsresiduen Z; Statistik von log T² und log SPE (Variante C)."""
    Z = residualize.standardized(residuals_training[[f"residual__{f}" for f in compressors["residual_features"]]], compressors)
    fit = pca_mod.fit_pca(Z, cfg["pca"]["explained_variance"])
    pca_object = {"pca": fit["pca"], "features": compressors["residual_features"], "n_components_90": fit["n_components_90"],
                  "n_components_95": fit["n_components_95"], "explained_variance_ratio_full": fit["explained_variance_ratio_full"]}
    return pca_object, pca_mod.c_statistics(fit["pca"], Z)


def _eta_squared(values, groups):
    grand = values.mean()
    between = sum((groups == g).sum() * (values[groups == g].mean() - grand) ** 2 for g in np.unique(groups))
    return float(between / np.square(values - grand).sum())


def describe_preparation(features, setpoints, split, selected, scaler, compressors, pca_object, residuals_training,
                         residualization_facts, cfg):
    """Kennzahlen der Aufbereitung: Komponenten, T²/SPE, Einstellwert-R², Anteil der Heizzone an HK 1–3."""
    train, train_f, train_s = _training(features, setpoints, split)
    S = train_s[SETPOINT_COLUMNS].to_numpy(float)
    Y, _ = _scaled_compressed(train_f, selected, scaler, compressors)
    Z = residualize.standardized(residuals_training[[f"residual__{f}" for f in compressors["residual_features"]]], compressors)
    pca, ratio = pca_object["pca"], pca_object["explained_variance_ratio_full"]
    B = pca.transform(Z)
    t2, spe = pca_mod.t2_spe(pca, Z, B)
    folds = list(GroupKFold(n_splits=cfg["residualize"]["n_folds"]).split(S, groups=train.recipe_id.to_numpy()))
    probe = ExtraTreesRegressor(n_estimators=200, min_samples_leaf=2, max_features=1.0, random_state=42, n_jobs=-1)
    prediction = np.full_like(S, np.nan)
    for fit_rows, held_out in folds:
        prediction[held_out] = clone(probe).fit(B[fit_rows], S[fit_rows]).predict(B[held_out])
    r2 = {label: float(r2_score(S[:, j], prediction[:, j])) for j, label in enumerate(SETPOINT_LABELS)}
    r2["Mittelwert"] = float(np.mean(list(r2.values())))
    before_in = StandardScaler().fit_transform(Y)
    before = PCA(n_components=3, svd_solver="full").fit_transform(before_in)
    heater = S[:, 0]
    return {**residualization_facts,
            "components_90": int(pca_object["n_components_90"]), "components_95": int(pca_object["n_components_95"]),
            "explained_variance_95": float(ratio[:pca_object["n_components_95"]].sum()),
            "pc1_to_pc5_percent": [round(100 * float(v), 2) for v in ratio[:5]],
            "t2_spe_training": {"t2_max": float(t2.max()), "spe_max": float(spe.max()),
                                "t2_median": float(np.median(t2)), "spe_median": float(np.median(spe))},
            "setpoint_r2": r2,
            "heater_share_pc": {"vor": {f"PC{i + 1}": _eta_squared(before[:, i], heater) for i in range(3)},
                                "nach": {f"PC{i + 1}": _eta_squared(B[:, i], heater) for i in range(3)}}}
