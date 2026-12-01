"""Ordner des eingefrorenen Modells im Format von models/frozen_t5.

save: schreibt Vorverarbeitung, Modelle, Grenzwerte, Validierungsergebnisse und frozen_objects.csv (SHA-256).
load: lädt den Ordner mit pdm.models.load_frozen (inklusive Hash-Prüfung) – dieselbe Funktion wie das Dashboard.
"""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from kedro.io import AbstractDataset

from pdm import models

PREPROCESSING = ["scaler", "compressors", "recipe_regressor", "pca", "c_variant_log_t2_spe_stats"]
TABLES = ["search_configurations", "validation_core_criteria", "search_grid_results", "validation_rows"]


def model_file(variant: str, family: str) -> str:
    """Dateiname wie step5_freeze.py, z. B. model_A_Autoencoder.joblib, model_B_T2_plus_SPE.joblib."""
    return f"model_{variant}_{family.replace(' ', '_').replace('²', '2').replace('+', 'plus')}.joblib"


class FrozenModelDataset(AbstractDataset):
    def __init__(self, filepath: str):
        self._folder = Path(filepath)

    def save(self, data: dict) -> None:
        folder = self._folder
        folder.mkdir(parents=True, exist_ok=True)
        for name in PREPROCESSING:
            joblib.dump(data[name], folder / f"{name}.joblib")
        data["residuals_training"].to_parquet(folder / "residuals_training.parquet", index=False)
        np.savez_compressed(folder / "validation_scores.npz", **data["validation_scores"])
        for name in TABLES:
            data[name].to_csv(folder / f"{name}.csv", index=False, encoding="utf-8-sig")
        (folder / "selected.json").write_text(json.dumps(data["selected"], indent=1, ensure_ascii=False), encoding="utf-8")
        for spec in data["configurations"].values():
            joblib.dump(spec["saved"], folder / spec["file"])
        (folder / "thresholds.json").write_text(json.dumps(data["thresholds"], indent=1, ensure_ascii=False), encoding="utf-8")
        inventory = [{"file": p.name, "bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                     for p in sorted(folder.iterdir()) if p.is_file() and p.name != "frozen_objects.csv"]
        pd.DataFrame(inventory).to_csv(folder / "frozen_objects.csv", index=False, encoding="utf-8-sig")

    def load(self) -> dict:
        return models.load_frozen({"paths": {"frozen_model": str(self._folder.resolve())}})

    def _describe(self) -> dict:
        return {"filepath": str(self._folder)}

    def _exists(self) -> bool:
        return (self._folder / "frozen_objects.csv").exists()
