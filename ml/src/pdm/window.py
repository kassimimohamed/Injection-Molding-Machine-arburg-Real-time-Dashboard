"""Korrektur des Aufzeichnungsfensters (T5): Folgezyklus einfrieren, kurze Aufzeichnungen auf 25 s auffüllen.

Die Messgrafik wird als festes Paket von 25 s (501 Werte, 0,05 s) ab Einspritzbeginn aufgezeichnet. Ist die Wartezeit
nach dem Auswerfen kurz, enthält das Ende die Schließbewegung (und ggf. die Einspritzung) des Folgezyklus.
- Beginn Folgezyklus = erster Abtastwert nach dem Rückzug des Auswerfers mit Werkzeugkraft > 5 kN oder
  Werkzeuggeschwindigkeit > 5 mm/s (die Kraft steigt erst nach dem Schließen). Ab dort erhalten alle Kanäle den Wert
  des Abtastwerts davor (Werkzeug bleibt offen, wie bei normaler Wartezeit).
- Weniger als 501 Werte: Raster 0–25 s, fehlende Werte (Lücken und Ende) mit dem vorherigen Abtastwert gefüllt;
  time_s, sample_index und timestamp laufen im Raster weiter.
Erzeugt data/derived/dataset_t5.parquet (scripts/t5/step1_window_fix.py) und wird im Dashboard auf jeden Live-Zyklus
angewandt. Auf bereits korrigierte Zyklen angewandt, ändert sie nichts.
"""
import numpy as np
import pandas as pd

DT, N_SAMPLES = 0.05, 501
FORCE_KN, SPEED_MM_S, EJECT_MM = 5.0, 5.0, 1.0
FIXED_COLUMNS = ["cycle_key", "id", "timestamp", "time_s", "sample_index", "source_group", "known_anomaly", "actual_quality_label"]


def retract_end(cycle):
    """Index des ersten Abtastwerts nach dem Rückzug des Auswerfers (None, wenn kein Auswerfen)."""
    ejector = cycle["auswerferweg_ist_mm"].to_numpy(float)
    out = np.flatnonzero(ejector > EJECT_MM)
    if not len(out):
        return None
    back = np.flatnonzero(ejector[out[0]:] < EJECT_MM)
    return out[0] + int(back[0]) if len(back) else None


def next_cycle_start(cycle):
    """(Index Beginn Folgezyklus, Index Kraftanstieg, Index Schließbewegung) nach dem Auswerferrückzug; sonst None."""
    end = retract_end(cycle)
    if end is None:
        return None, None, None
    force = np.flatnonzero(cycle["werkzeugkraft_ist_kn"].to_numpy(float)[end:] > FORCE_KN)
    speed = np.flatnonzero(cycle["werkzeuggeschwindigkeit_ist_mm_per_s"].to_numpy(float)[end:] > SPEED_MM_S)
    fi = end + int(force[0]) if len(force) else None
    vi = end + int(speed[0]) if len(speed) else None
    hits = [i for i in (fi, vi) if i is not None]
    return (min(hits) if hits else None), fi, vi


def correct_cycle(cycle):
    """Korrigiert einen Zyklus (Abtastwerte einer Aufzeichnung). Rückgabe: (Abtastwerte, Aktion, Beginn-Index)."""
    columns = list(cycle.columns)
    channels = [c for c in columns if c not in FIXED_COLUMNS]
    cycle = cycle.sort_values("time_s").reset_index(drop=True)
    start, _, _ = next_cycle_start(cycle)
    action = []
    if start is not None:
        cycle.loc[start:, channels] = cycle.loc[start - 1, channels].to_numpy()[None, :].repeat(len(cycle) - start, axis=0)
        action.append("eingefroren")
    if len(cycle) < N_SAMPLES:
        t0 = cycle["timestamp"].iloc[0] if "timestamp" in cycle else None
        i0 = int(cycle["sample_index"].iloc[0]) if "sample_index" in cycle else 0
        grid = np.round(np.arange(N_SAMPLES) * DT, 2)
        cycle = cycle.assign(_t=np.round(cycle["time_s"], 2)).set_index("_t").reindex(grid).ffill()
        cycle["time_s"] = grid
        if "sample_index" in cycle:
            cycle["sample_index"] = i0 + np.arange(N_SAMPLES)
        if t0 is not None:
            cycle["timestamp"] = t0 + pd.to_timedelta(grid, unit="s")
        cycle = cycle.reset_index(drop=True)
        action.append("aufgefüllt")
    return cycle[columns], " + ".join(action) or "unverändert", start
