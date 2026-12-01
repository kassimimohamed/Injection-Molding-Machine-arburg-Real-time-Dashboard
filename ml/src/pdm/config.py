"""Laden der zentralen Konfiguration (config.yaml) und Auflösen der Projektpfade."""
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(path=None):
    """Liest config.yaml und gibt ein Wörterbuch zurück; Pfade bleiben relativ zum Projektordner."""
    path = Path(path) if path else PROJECT_ROOT / "config.yaml"
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def project_path(relative):
    """Absoluter Pfad zu einer Angabe relativ zum Projektordner (z. B. aus config['paths'])."""
    return PROJECT_ROOT / relative
