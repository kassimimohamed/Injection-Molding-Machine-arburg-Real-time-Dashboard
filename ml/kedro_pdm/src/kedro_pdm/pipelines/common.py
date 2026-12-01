"""Gemeinsame Hilfen der Knoten."""
import pandas as pd


def ordered(split: pd.DataFrame, name: str) -> pd.DataFrame:
    """Zyklen eines Teildatensatzes nach Zyklusbeginn sortiert (Reihenfolge des Modelllaufs)."""
    return split[split.split.eq(name)].sort_values(["cycle_start", "cycle_key"])


def config_tag(name: str) -> str:
    """Spaltenkennung einer Konfiguration, z. B. 'A / Autoencoder' → 'A_Autoencoder'."""
    return name.replace(" / ", "_").replace(" ", "_").replace("²", "2").replace("+", "plus")
