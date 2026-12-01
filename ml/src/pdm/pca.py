"""Hauptkomponentenanalyse (95 % erklärte Varianz), Hotelling-T², SPE und die Eingangsvarianten A, B, C."""
import numpy as np
from sklearn.decomposition import PCA


def fit_pca(Z, explained_variance=0.95):
    """PCA auf den standardisierten Trainingsresiduen; Komponentenzahl = kleinste Zahl mit ≥ 95 % Varianz."""
    full = PCA(svd_solver="full").fit(Z)
    cumulative = np.cumsum(full.explained_variance_ratio_)
    n90 = int(np.searchsorted(cumulative, 0.90) + 1)
    n_components = int(np.searchsorted(cumulative, explained_variance) + 1)
    pca = PCA(n_components=n_components, svd_solver="full").fit(Z)
    return {"pca": pca, "n_components_90": n90, "n_components_95": n_components,
            "explained_variance_ratio_full": full.explained_variance_ratio_}


def t2_spe(pca, Z, B=None):
    """Hotelling-T² (Abstand im Komponentenraum) und SPE (Rekonstruktionsfehler außerhalb der Komponenten)."""
    B = pca.transform(Z) if B is None else B
    return np.square(B / np.sqrt(pca.explained_variance_)).sum(axis=1), np.square(Z - pca.inverse_transform(B)).sum(axis=1)


def c_statistics(pca, Z_train):
    """Mittelwert und Standardabweichung von log(1 + T²) und log(1 + SPE) auf den Trainingszyklen (Variante C)."""
    stats = np.log1p(np.column_stack(t2_spe(pca, Z_train)))
    return {"mean": stats.mean(axis=0), "std": stats.std(axis=0), "columns": ["log1p_T2", "log1p_SPE"]}


def model_inputs(pca, Z, c_stats):
    """Eingänge der Modelle: A = Residuen Z, B = Komponenten, C = B + standardisiertes log T², log SPE."""
    B = pca.transform(Z)
    stats = (np.log1p(np.column_stack(t2_spe(pca, Z, B))) - c_stats["mean"]) / c_stats["std"]
    return {"A": Z, "B": B, "C": np.column_stack([B, stats])}
