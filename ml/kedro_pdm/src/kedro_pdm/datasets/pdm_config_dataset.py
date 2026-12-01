"""config.yaml des Projekts als Kedro-Datensatz (nur lesen) – einzige Quelle aller Modellparameter."""
from pathlib import Path

from kedro.io import AbstractDataset, DatasetError

from pdm.config import load_config


class PdmConfigDataset(AbstractDataset):
    def __init__(self, filepath: str):
        self._filepath = Path(filepath)

    def load(self) -> dict:
        return load_config(self._filepath)

    def save(self, data) -> None:
        raise DatasetError("config.yaml wird von der Pipeline nicht geschrieben.")

    def _describe(self) -> dict:
        return {"filepath": str(self._filepath)}

    def _exists(self) -> bool:
        return self._filepath.exists()
