"""Synthetische Abweichungen auf Rohkurvenebene (Einstellwerte bleiben unverändert).

Sechs Typen: Einspritzdruck (Kurve × Faktor), Nachdruckhöhe (Druck im Nachdruckfenster × Faktor),
Einspritzvolumenstrom (Kurve × Faktor), Schneckenvolumen (Kurve + Versatz), Werkzeugöffnung (Bewegungskanäle um
Δt verzögert), Auswerferhub (Weg und Geschwindigkeit × Faktor). Validierung: 8 Stufen; Test: 6 Typen × 4 Stufen.
Wie in T3 sortiert die Testversion jeden Zyklus zuerst nach der Zeit (sort_first=True), die Validierungsversion nicht.
"""
import numpy as np
import pandas as pd

MOTION = ["werkzeugweg_ist_mm", "werkzeuggeschwindigkeit_ist_mm_per_s", "werkzeugkraft_ist_kn",
          "auswerferweg_ist_mm", "auswerfergeschwindigkeit_ist_mm_per_s"]


def delay_opening(cycle, delta, sort_first):
    """Werkzeugöffnung um delta Sekunden verzögern: Bewegungskanäle halten den Wert am Öffnungsbeginn, danach verschoben."""
    cycle = cycle.sort_values("time_s") if sort_first else cycle
    t = cycle["time_s"].to_numpy(float)
    speed = cycle["werkzeuggeschwindigkeit_ist_mm_per_s"].to_numpy(float)
    fast = np.flatnonzero(speed < -300)
    still = np.flatnonzero(speed[:fast[0]] > -5)
    onset = still[-1] if len(still) else fast[0]
    t_on = t[onset]
    out = cycle.copy()
    for channel in MOTION:
        v = cycle[channel].to_numpy(float)
        out[channel] = np.where(t < t_on, v, np.where(t < t_on + delta, v[onset], np.interp(t - delta, t, v)))
    return out


def lower_holding_pressure(cycle, factor, sort_first):
    """Druck im Nachdruckfenster (ab Umschaltpunkt für die Nachdruckzeit) mit factor multiplizieren."""
    cycle = cycle.sort_values("time_s") if sort_first else cycle
    t = cycle["time_s"].to_numpy(float)
    flow = cycle["einspritzstrom_ist_cm3_per_s"].to_numpy(float)
    flow_max = np.nanmax(flow[:80])
    above = np.flatnonzero(flow > 0.9 * flow_max)
    below = np.flatnonzero((np.arange(len(t)) > above[0]) & (flow < 0.8 * flow_max))
    t_switch = t[below[0]]
    window = (t >= t_switch) & (t < t_switch + float(cycle["influx_nachdruckzeit_s"].median()))
    pressure = cycle["einspritzdruck_ist_bar"].to_numpy(float)
    return cycle.assign(einspritzdruck_ist_bar=np.where(window, pressure * factor, pressure))


def make_deviation(kind, value, sort_first):
    """Funktion zyklus → abgewandelter Zyklus für einen Typ und einen Wert (Faktor, Versatz oder Δt)."""
    if kind == "pressure":
        return lambda c: c.assign(einspritzdruck_ist_bar=c.einspritzdruck_ist_bar * value)
    if kind == "holding_pressure":
        return lambda c: lower_holding_pressure(c, value, sort_first)
    if kind == "flow":
        return lambda c: c.assign(einspritzstrom_ist_cm3_per_s=c.einspritzstrom_ist_cm3_per_s * value)
    if kind == "screw_volume":
        return lambda c: c.assign(schneckenvolumen_ist_cm3=c.schneckenvolumen_ist_cm3 + value)
    if kind == "opening_delay":
        return lambda c: delay_opening(c, value, sort_first)
    if kind == "ejector":
        return lambda c: c.assign(auswerferweg_ist_mm=c.auswerferweg_ist_mm * value,
                                  auswerfergeschwindigkeit_ist_mm_per_s=c.auswerfergeschwindigkeit_ist_mm_per_s * value)
    raise ValueError(kind)


def apply_deviations(samples, source_keys, funcs, key_format):
    """Wendet jede Abweichung auf jeden Quellzyklus an.

    funcs: Liste (Bezeichnung, Funktion); key_format(quellschlüssel, index) → neuer cycle_key.
    Gibt (abgewandelte Abtastwerte, Metadaten cycle_key/source_key/label) zurück; nicht anwendbare Fälle entfallen.
    """
    parts, meta = [], []
    grouped = samples[samples["cycle_key"].isin(source_keys)].groupby("cycle_key", sort=False)
    for index, (label, func) in enumerate(funcs):
        for key, cycle in grouped:
            try:
                new = func(cycle)
            except (IndexError, ValueError):
                continue
            new_key = key_format(key, index)
            parts.append(new.assign(cycle_key=new_key))
            meta.append({"cycle_key": new_key, "source_key": key, "label": label})
    return pd.concat(parts, ignore_index=True), pd.DataFrame(meta)


def validation_deviations(cfg):
    """Die 8 Validierungsstufen: {Name: Funktion}."""
    return {d["name"]: make_deviation(d["type"], d["value"], sort_first=False) for d in cfg["deviations"]["validation"]}


def test_deviations(cfg):
    """Die 24 Teststufen: Liste (Typ, Stufe, Funktion, Referenzstufe ja/nein). Faktoren wie in T3: 1 ± v/100."""
    out = []
    for kind, spec in cfg["deviations"]["test"].items():
        for v in spec["values"]:
            sign = "+" if spec["sign"] > 0 else "−"
            label = f"{sign}{v} {spec['unit']}"
            if spec["unit"] == "%":
                value = 1 + v / 100 if spec["sign"] > 0 else 1 - v / 100
            else:
                value = v
            out.append((kind, label, make_deviation(spec["type"], value, sort_first=True), label == spec["ref"]))
    return out
