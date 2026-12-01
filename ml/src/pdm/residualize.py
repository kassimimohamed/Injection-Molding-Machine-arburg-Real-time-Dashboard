"""Rezepturbereinigung: robuste Skalierung, Kappung, Rezeptur-Regressor, Residuen, Duplikate (final_features, Schritte 3–7).

Ablauf auf den Trainingszyklen:
  3. Skalierung (x − Median) / IQR; IQR ≈ 0 → (P95 − P5) / 3,29
  4. logarithmische Kappung außerhalb Q1 − 3·IQR / Q3 + 3·IQR (RobustTailCompressor)
  5. Rezeptur-Regressor (HistGradientBoosting je Merkmal) aus den fünf Einstellwerten; Residuen außerhalb der Falte
     (GroupKFold nach Rezeptur), normiert mit dem IQR der Residuen; finaler Regressor auf allen Trainingszyklen
  5b. Sprungregel auf den Residuen
  6. exakte Duplikate der Residuen (|ρ| ≥ 0,999); Phasenmerkmale haben Vorrang
  7. erneute Kappung und Standardisierung der Residuen → Eingang Z der Modelle
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler

from .data import SETPOINT_COLUMNS
from .selection import jump_ratio

PRIORITY = {"e) Phasenmerkmale": 0, "a) Statistische Kennwerte": 1, "d) Prozessgrößen": 2, "c) Kanalübergreifend": 3}


class TailCompressor(BaseEstimator, TransformerMixin):
    """Werte innerhalb der Trainingsgrenzen Q1 − k·IQR / Q3 + k·IQR bleiben unverändert; der Überschuss e jenseits
    einer Grenze wird zu IQR · log(1 + e / IQR). Die Abbildung bleibt stetig und streng monoton."""

    def __init__(self, fence_iqr=3.0):
        self.fence_iqr = fence_iqr

    def fit(self, X, y=None):
        values = np.asarray(X, dtype=float)
        q1, q3 = np.percentile(values, [25, 75], axis=0)
        iqr = q3 - q1
        fallback = np.std(values, axis=0)
        self.scale_ = np.where(iqr > 1e-12, iqr, np.where(fallback > 1e-12, fallback, 1.0))
        self.lower_ = q1 - self.fence_iqr * self.scale_
        self.upper_ = q3 + self.fence_iqr * self.scale_
        self.n_features_in_ = values.shape[1]
        return self

    def transform(self, X):
        values = np.array(X, dtype=float, copy=True)
        above = np.maximum(values - self.upper_, 0.0)
        below = np.maximum(self.lower_ - values, 0.0)
        values = np.clip(values, self.lower_, self.upper_)
        return values + self.scale_ * (np.log1p(above / self.scale_) - np.log1p(below / self.scale_))


class RobustTailCompressor(TailCompressor):
    """TailCompressor mit robustem Ersatzmaß (P95 − P5) / 3,29 statt der Standardabweichung, falls IQR ≈ 0."""

    def fit(self, X, y=None):
        values = np.asarray(X, dtype=float)
        q1, q3 = np.percentile(values, [25, 75], axis=0)
        p5, p95 = np.percentile(values, [5, 95], axis=0)
        iqr, spread = q3 - q1, (p95 - p5) / 3.29
        self.scale_ = np.where(iqr > 1e-12, iqr, np.where(spread > 1e-12, spread, 1.0))
        self.scale_source_ = np.where(iqr > 1e-12, "IQR", np.where(spread > 1e-12, "P95-P5 / 3,29", "1"))
        self.lower_ = q1 - self.fence_iqr * self.scale_
        self.upper_ = q3 + self.fence_iqr * self.scale_
        self.n_features_in_ = values.shape[1]
        return self


def regressor_template(cfg):
    """MultiOutputRegressor mit einem HistGradientBoosting-Modell je Merkmal (Einstellungen aus config.yaml)."""
    r = cfg["residualize"]["regressor"]
    return MultiOutputRegressor(HistGradientBoostingRegressor(
        learning_rate=r["learning_rate"], max_depth=r["max_depth"], max_iter=r["max_iter"],
        early_stopping=r["early_stopping"], random_state=r["random_state"]), n_jobs=-1)


def fit_pipeline(train_features, train_setpoints, recipe, selected, manifest, cfg):
    """Passt alle Schritte auf den Trainingszyklen an. Gibt die Objekte im Format der eingefrorenen T3-Dateien zurück.

    train_features/train_setpoints: Index = Trainingszyklen in der Reihenfolge der Aufteilungstabelle
    (nach Zyklusbeginn sortiert); recipe: Rezeptur-ID je Zeile.
    """
    rz = cfg["residualize"]
    X = train_features[selected]
    median = X.median()
    iqr = X.quantile(0.75) - X.quantile(0.25)
    fallback = (X.quantile(0.95) - X.quantile(0.05)) / rz["fallback_divisor"]
    eps = 1e-9 * np.maximum(1.0, median.abs())
    scale = iqr.where(iqr > eps, fallback.where(fallback > eps, 1.0))
    scale_source = pd.Series(np.where(iqr > eps, "IQR", np.where(fallback > eps, "P95-P5 / 3,29", "1")), index=selected)
    Y_scaled = ((X.fillna(median) - median) / scale).to_numpy(dtype=float)
    feature_compressor = RobustTailCompressor(fence_iqr=rz["clip_fence_iqr"]).fit(Y_scaled)
    Y = feature_compressor.transform(Y_scaled)

    # Rezeptur-Regressor: Residuen außerhalb der Falte (Rezeptur nie im Anpassungsteil).
    S = train_setpoints[SETPOINT_COLUMNS].to_numpy(dtype=float)
    folds = list(GroupKFold(n_splits=rz["n_folds"]).split(S, groups=recipe))
    fold_id = np.empty(len(S), dtype=int)
    for index, (_, held_out) in enumerate(folds):
        fold_id[held_out] = index + 1
    template = regressor_template(cfg)
    oof = np.full_like(Y, np.nan)
    for fit_rows, held_out in folds:
        oof[held_out] = clone(template).fit(S[fit_rows], Y[fit_rows]).predict(S[held_out])
    residual = Y - oof
    r_q1, r_q3 = np.percentile(residual, [25, 75], axis=0)
    r_p5, r_p95 = np.percentile(residual, [5, 95], axis=0)
    r_iqr, r_spread = r_q3 - r_q1, (r_p95 - r_p5) / rz["fallback_divisor"]
    residual_scale = np.where(r_iqr > 1e-9, r_iqr, np.where(r_spread > 1e-9, r_spread, 1.0))
    normalized = pd.DataFrame(residual / residual_scale, index=train_features.index, columns=selected)
    final_regressor = clone(template).fit(S, Y)

    # 5b. Sprungregel auf den Residuen
    ratio, spread = jump_ratio(normalized)
    residual_jump = [f for f in selected if spread[f] > 0 and ratio[f] < cfg["selection"]["residual_jump_ratio"]]
    residual_selected = [f for f in selected if f not in set(residual_jump)]

    # 6. exakte Duplikate: Reihenfolge nach Kategorie-Priorität, dann Name; das erste Merkmal eines Paares bleibt.
    order = sorted(residual_selected, key=lambda f: (PRIORITY[manifest.at[f, "category"]], f))
    rho = normalized[order].corr(method="spearman").abs()
    kept, duplicates = [], []
    for f in order:
        partner = next((k for k in kept if rho.at[f, k] >= cfg["selection"]["duplicate_abs_spearman"]), None)
        if partner is None:
            kept.append(f)
        else:
            duplicates.append({"removed": f, "kept": partner, "abs_spearman": float(rho.at[f, partner])})
    retained = [f for f in selected if f in set(kept)]

    # 7. Kappung und Standardisierung der Residuen
    R = normalized[retained].to_numpy()
    residual_compressor = RobustTailCompressor(fence_iqr=rz["clip_fence_iqr"]).fit(R)
    standardizer = StandardScaler().fit(residual_compressor.transform(R))
    return {
        "scaler": {"features": selected, "median": median, "iqr": iqr, "scale": scale, "scale_source": scale_source},
        "compressors": {"feature_compressor": feature_compressor, "residual_compressor": residual_compressor,
                        "residual_features": retained, "standardizer": standardizer},
        "regressor": {"setpoint_columns": list(SETPOINT_COLUMNS), "features": selected, "regressor": final_regressor,
                      "residual_scale": pd.Series(residual_scale, index=selected),
                      "fold_assignment": pd.Series(fold_id, index=train_features.index)},
        "residuals_training": normalized[retained],
        "residual_jump": residual_jump,
        "duplicates": pd.DataFrame(duplicates, columns=["removed", "kept", "abs_spearman"]),
    }


def normalized_residuals(features, setpoints, scaler, compressors, regressor):
    """Normierte Residuen der verbleibenden Merkmale für neue Zyklen (eingefrorene Objekte, keine Anpassung)."""
    selected = scaler["features"]
    X = features[selected]
    Y = compressors["feature_compressor"].transform(((X.fillna(scaler["median"]) - scaler["median"]) / scaler["scale"]).to_numpy(float))
    residual = Y - regressor["regressor"].predict(setpoints[regressor["setpoint_columns"]].to_numpy(float))
    residual = pd.DataFrame(residual / regressor["residual_scale"].loc[selected].to_numpy(), index=features.index, columns=selected)
    return residual[compressors["residual_features"]]


def standardized(residuals, compressors):
    """Eingang Z der Modelle: Kappung und Standardisierung der normierten Residuen."""
    return compressors["standardizer"].transform(compressors["residual_compressor"].transform(np.asarray(residuals)))
