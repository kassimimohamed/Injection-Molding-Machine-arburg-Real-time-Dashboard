"""Phasenprüfung vor der Bewertung (gleiche Logik wie die beim Einfrieren von T3 verwendete Version).

Ein Zyklus wird nur bewertet, wenn alle Phasenmarken in seinen eigenen Kurven gefunden werden (Definitionen wie
bei den Phasenmerkmalen). Sonst erhält er den Status „Nicht bewertet – Phase fehlt“, die Liste der fehlenden Phasen,
keinen Score und gilt als Alarm.
  Einspritzbeginn  erster Abtastwert mit Q(t) > 0,1 · max Q der ersten 80 Abtastwerte (max Q > 0)
  Umschaltpunkt    erster Abtastwert mit Q(t) < 0,8 · max Q, nachdem Q(t) erstmals 0,9 · max Q überschritten hat
  Dosierbeginn     erster Abtastwert nach der Schneckenvorderlage (min V in 120 Abtastwerten nach dem
                   Umschaltpunkt) mit V > V_min + 0,3
  Dosierende       erster Abtastwert nach dem Dosierbeginn mit V ≥ V_min + 0,98 · (V_max − V_min)
  Werkzeugöffnung  Werkzeuggeschwindigkeit < −300 mm/s und Werkzeughub ≥ 50 mm
  Auswerfen        Auswerferweg > 1 mm und danach wieder < 1 mm
"""
import numpy as np
import pandas as pd

STATUS_OK = "Bewertet"
STATUS_MISSING = "Nicht bewertet – Phase fehlt"
PHASES = ["Einspritzbeginn", "Umschaltpunkt", "Dosierbeginn", "Dosierende", "Werkzeugöffnung", "Auswerfen"]
STROKE_SPEED_LIMIT = 300.0
MIN_MOLD_STROKE_MM = 50.0
EJECTOR_LIMIT_MM = 1.0


def first_time(t, mask):
    """Zeitpunkt des ersten True in mask (NaN, falls keiner)."""
    hits = np.flatnonzero(mask)
    return float(t[hits[0]]) if len(hits) else np.nan


def own_cycle(cycle):
    """Abtastwerte des eigenen Maschinenzyklus (Schnitt am Schließhub des Folgezyklus)."""
    cycle = cycle.sort_values("time_s")
    speed = cycle["werkzeuggeschwindigkeit_ist_mm_per_s"].to_numpy(float)
    opening = np.flatnonzero(speed < -STROKE_SPEED_LIMIT)
    if len(opening):
        closing = np.flatnonzero(speed[opening[0]:] > STROKE_SPEED_LIMIT)
        if len(closing):
            cycle = cycle.iloc[: opening[0] + closing[0]]
    return cycle


def landmarks(cycle):
    """Zeitpunkte der Phasenmarken in Sekunden (NaN = nicht gefunden)."""
    cycle = own_cycle(cycle)
    t = cycle["time_s"].to_numpy(float)
    flow = cycle["einspritzstrom_ist_cm3_per_s"].to_numpy(float)
    screw = cycle["schneckenvolumen_ist_cm3"].to_numpy(float)
    mold_speed = cycle["werkzeuggeschwindigkeit_ist_mm_per_s"].to_numpy(float)
    mold_position = cycle["werkzeugweg_ist_mm"].to_numpy(float)
    ejector = cycle["auswerferweg_ist_mm"].to_numpy(float)
    found = dict.fromkeys(PHASES, np.nan)
    flow_max = np.nanmax(flow[:80]) if np.isfinite(flow[:80]).any() else np.nan
    if np.isfinite(flow_max) and flow_max > 0:
        found["Einspritzbeginn"] = first_time(t, flow > 0.1 * flow_max)
        found["Umschaltpunkt"] = first_time(t, (t > first_time(t, flow > 0.9 * flow_max)) & (flow < 0.8 * flow_max))
    if np.isfinite(found["Umschaltpunkt"]) and np.isfinite(screw).any():
        start = int(np.flatnonzero(t >= found["Umschaltpunkt"])[0])
        front = start + int(np.nanargmin(screw[start:start + 120]))
        low, high = screw[front], np.nanmax(screw[front:])
        found["Dosierbeginn"] = first_time(t, (t > t[front]) & (screw > low + 0.3))
        if np.isfinite(found["Dosierbeginn"]):
            found["Dosierende"] = first_time(t, (t > found["Dosierbeginn"]) & (screw >= low + 0.98 * (high - low)))
    fast_opening = np.flatnonzero(mold_speed < -STROKE_SPEED_LIMIT)
    if len(fast_opening) and np.nanmax(mold_position) - np.nanmin(mold_position) >= MIN_MOLD_STROKE_MM:
        still = np.flatnonzero(mold_speed[:fast_opening[0]] > -5)
        found["Werkzeugöffnung"] = float(t[still[-1] if len(still) else fast_opening[0]])
    ejection_start = first_time(t, ejector > EJECTOR_LIMIT_MM)
    if np.isfinite(first_time(t, (t > ejection_start) & (ejector < EJECTOR_LIMIT_MM))):
        found["Auswerfen"] = ejection_start
    return found


def check_cycle(cycle):
    """Status, fehlende Phasen und Phasenmarken eines Zyklus."""
    found = landmarks(cycle)
    missing = [p for p in PHASES if not np.isfinite(found[p])]
    return {"status": STATUS_MISSING if missing else STATUS_OK, "missing_phases": "; ".join(missing),
            **{f"t__{p}": found[p] for p in PHASES}}


def check_cycles(samples):
    """Prüftabelle (Index cycle_key) für die Abtastwerte mehrerer Zyklen."""
    return pd.DataFrame({key: check_cycle(cycle) for key, cycle in samples.groupby("cycle_key", sort=False)}).T
