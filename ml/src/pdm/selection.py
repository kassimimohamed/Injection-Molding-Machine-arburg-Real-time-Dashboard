"""Merkmalsauswahl auf den Trainingszyklen (Filter und Sprungregel), wie im T3-Lauf (final_features, Schritte 1–2).

Jedes Merkmal wird unter der ersten zutreffenden Regel gezählt:
  1. Signal von Druckmesssystem 3 oder Temperaturmesssystem 5 (Sensoren nicht durchgängig verfügbar)
  2. konstant
  3. höchstens 3 verschiedene Werte
  4. quasi-konstant (≥ 95 % gleicher Wert)
  5. Sprungregel: IQR / (P95 − P5) < 0,05 (Wert springt nur zwischen wenigen Niveaus)
"""
import pandas as pd

RULES = ["Druckmesssystem 3 / Temperaturmesssystem 5", "konstant", "höchstens 3 verschiedene Werte",
         "quasi-konstant (≥ 95 % gleicher Wert)", "Sprungregel (IQR / (P95 − P5) < 0,05)"]


def jump_ratio(frame):
    """IQR / (P95 − P5) je Spalte (NaN, wenn P95 − P5 = 0)."""
    spread = frame.quantile(0.95) - frame.quantile(0.05)
    return ((frame.quantile(0.75) - frame.quantile(0.25)) / spread).where(spread > 0), spread


def select_features(train_features, manifest, cfg):
    """Gibt (ausgewählte Merkmale in Spaltenreihenfolge, Entfernungsgrund je entferntem Merkmal) zurück."""
    rule = cfg["selection"]
    rounded = train_features.apply(lambda column: column.map(lambda v: round(float(f"{v:.10g}"), 12)))
    distinct = rounded.nunique(dropna=True)
    mode_share = rounded.apply(lambda column: column.value_counts(normalize=True, dropna=False).iloc[0])
    ratio, spread = jump_ratio(train_features)
    reason = {}
    for feature in train_features.columns:
        signals = manifest.at[feature, "signals"].split(", ")
        if any(sensor in signals for sensor in rule["excluded_sensors"]):
            reason[feature] = RULES[0]
        elif distinct[feature] <= 1:
            reason[feature] = RULES[1]
        elif distinct[feature] <= rule["max_distinct_values"]:
            reason[feature] = RULES[2]
        elif mode_share[feature] >= rule["quasi_constant_share"]:
            reason[feature] = RULES[3]
        elif spread[feature] > 0 and ratio[feature] < rule["jump_ratio"]:
            reason[feature] = RULES[4]
    selected = [f for f in train_features.columns if f not in reason]
    return selected, pd.Series(reason, name="reason", dtype=object)
