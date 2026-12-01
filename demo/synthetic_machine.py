"""Synthetische Spritzgießmaschine für die Demo (keine Maschinendaten).

Erzeugt Zyklen im Format des Projektdatensatzes (501 Abtastwerte, 0,05 s, 10 Messkurven, Prozessgrößen, Einstellwerte)
aus einfachen physikalisch motivierten Kurvenformen: Einspritzen mit dem eingestellten Volumenstrom, Nachdruck mit
eingestellter Höhe und Zeit, Dosieren, Restkühlzeit, Werkzeugöffnung, Auswerfen. Die Kurven hängen von der Rezeptur ab,
streuen von Zyklus zu Zyklus und tragen Messrauschen. Optional werden Abweichungen eingebaut (z. B. geringerer
Nachdruck, verkürzter Auswerferhub), damit die Demo auffällige Zyklen zeigt.

Alle Werte sind erfunden. Sie bilden weder Kurven noch Kennwerte einer realen Maschine nach.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DT, N = 0.05, 501
T = np.round(np.arange(N) * DT, 2)

# Einstellbereiche der Demo (Rezeptur = Heizzone, Nachdruckhöhe, Nachdruckzeit, Restkühlzeit, Einspritzvolumenstrom)
LEVELS = {
    "heizzone_5_setpoint_cycle": [210.0, 235.0, 260.0],
    "influx_nachdruckhoehe_1_bar": [375.0, 450.0, 500.0],
    "influx_nachdruckzeit_s": [0.5, 1.0, 2.0],
    "influx_restkuehlzeit_s": [2.0, 5.0, 8.0, 11.0],
    "influx_einspritzstrom_2_cm3_per_s": [10.0, 15.0, 20.0],
}
RECIPE_COLUMNS = list(LEVELS)

# Abweichungen für die Live-Demo: Name → Wirkung auf die Kurvenparameter
DEVIATIONS = {
    "Einspritzdruck erhöht": {"pressure": 1.15},
    "Nachdruck zu gering": {"holding": 0.85},
    "Einspritzvolumenstrom zu gering": {"flow": 0.85},
    "Auswerferhub verkürzt": {"ejector": 0.85},
    "Werkzeugöffnung verzögert": {"opening_delay": 0.6},
}

# Abweichungen, die das Formteil verschlechtern (Grat, Einfallstellen, unvollständige Füllung)
QUALITY_DEVIATIONS = {"Einspritzdruck erhöht", "Nachdruck zu gering", "Einspritzvolumenstrom zu gering"}


def true_quality(recipe: dict, deviation: str | None, rng: np.random.Generator | None = None) -> int:
    """Simuliertes Prüfergebnis des Formteils (0 = gut, 1 = schlecht), erfundene Regel der Demo.

    Schlecht bei qualitätsrelevanter Abweichung, bei zu schwachem Nachdruck (Höhe · Zeit < 200 bar·s, Einfallstellen)
    oder bei kalter, langsamer Füllung (210 °C und 10 cm³/s, unvollständige Füllung). 3 % Prüfstreuung.
    """
    bad = (deviation in QUALITY_DEVIATIONS
           or recipe["influx_nachdruckhoehe_1_bar"] * recipe["influx_nachdruckzeit_s"] < 200
           or (recipe["heizzone_5_setpoint_cycle"] <= 210 and recipe["influx_einspritzstrom_2_cm3_per_s"] <= 10))
    if rng is not None and rng.random() < 0.03:
        bad = not bad
    return int(bad)


def ramp(t, t0, t1, a, b):
    """Linearer Übergang von a (vor t0) nach b (nach t1)."""
    x = np.clip((t - t0) / max(t1 - t0, 1e-6), 0.0, 1.0)
    return a + (b - a) * x


def smooth(t, t0, duration, a, b):
    """Weicher Übergang (Kosinus) von a nach b zwischen t0 und t0 + duration."""
    x = np.clip((t - t0) / duration, 0.0, 1.0)
    return a + (b - a) * (1 - np.cos(np.pi * x)) / 2


def cycle_curves(recipe: dict, rng: np.random.Generator, deviation: str | None = None, drift: float = 0.0) -> dict:
    """Messkurven und Prozessgrößen eines Zyklus. recipe: Einstellwerte; drift: Zykluszähler für die langsame Schwankung der Öltemperatur."""
    eff = {"pressure": 1.0, "holding": 1.0, "flow": 1.0, "ejector": 1.0, "opening_delay": 0.0}
    eff.update(DEVIATIONS.get(deviation, {}))
    melt = recipe["heizzone_5_setpoint_cycle"]
    p_hold = recipe["influx_nachdruckhoehe_1_bar"] * eff["holding"]
    t_hold = recipe["influx_nachdruckzeit_s"]
    t_cool = recipe["influx_restkuehlzeit_s"]
    flow = recipe["influx_einspritzstrom_2_cm3_per_s"] * eff["flow"] * (1 + rng.normal(0, 0.006))
    viscosity = 1 + (260 - melt) / 160                       # kältere Schmelze → höherer Druck, längeres Dosieren
    shot = 14.6 * (1 + rng.normal(0, 0.004))                   # Einspritzvolumen cm³
    start_volume, cushion = 18.5, 18.5 - shot

    t0 = 0.15 + rng.normal(0, 0.01)                            # Einspritzbeginn
    t_switch = t0 + 0.12 + shot / flow                         # Umschaltpunkt
    t_hold_end = t_switch + t_hold
    t_dos0 = t_hold_end + 0.25
    t_dos = 4.2 * viscosity * (1 + rng.normal(0, 0.02))
    t_dos1 = t_dos0 + t_dos
    t_open = t_hold_end + t_cool + 1.0 + eff["opening_delay"] + rng.normal(0, 0.01)
    t_eject = t_open + 0.85

    q = np.zeros(N)                                            # Einspritzvolumenstrom
    q += np.where((T >= t0) & (T < t_switch), ramp(T, t0, t0 + 0.12, 0, flow), 0)
    q += np.where((T >= t_switch) & (T < t_hold_end), 0.4 * np.exp(-(T - t_switch) / 0.3), 0)
    q += np.where((T >= t_dos0) & (T < t_dos1), -shot / t_dos, 0)

    v = np.full(N, start_volume)                               # Schneckenvolumen
    v = np.where(T >= t0, ramp(T, t0 + 0.06, t_switch, start_volume, cushion), v)
    v = np.where(T >= t_switch, cushion - 0.4 * ramp(T, t_switch, t_hold_end, 0, 1), v)
    v = np.where(T >= t_dos0, ramp(T, t_dos0, t_dos1, cushion - 0.4, start_volume), v)

    p_peak = (360 + 9 * flow) * viscosity * eff["pressure"] * (1 + rng.normal(0, 0.01))
    p = np.zeros(N)                                            # Einspritzdruck
    p = np.where((T >= t0) & (T < t_switch), ramp(T, t0, t_switch, 30, p_peak), p)
    p = np.where((T >= t_switch) & (T < t_hold_end), smooth(T, t_switch, 0.15, p_peak, p_hold), p)
    p = np.where((T >= t_hold_end) & (T < t_dos0), ramp(T, t_hold_end, t_dos0, p_hold, 20), p)
    p = np.where((T >= t_dos0) & (T < t_dos1), 25 + 3 * viscosity, p)

    cav = np.zeros(N)                                          # Druckmesssystem 3 (Werkzeuginnendruck)
    cav = np.where((T >= t0 + 0.3) & (T < t_switch), ramp(T, t0 + 0.3, t_switch, 0, 0.45 * p_peak), cav)
    cav = np.where(T >= t_switch, 0.45 * p_peak * np.exp(-np.clip(T - t_switch, 0, None) / (0.6 + 0.5 * t_hold)), cav)

    temp = 30 + (14 + (melt - 210) / 10) * (1 - np.exp(-np.clip(T - t0 - 0.4, 0, None) / 0.25)) \
        * np.exp(-np.clip(T - t_switch - 0.5, 0, None) / 3.5) * (T > t0 + 0.4)   # Temperaturmesssystem 5

    pos = smooth(T, t_open, 0.75, 0.0, 300.0)                  # Werkzeugweg (Öffnen)
    speed = -np.gradient(pos, DT)                              # Werkzeuggeschwindigkeit (Öffnen negativ)
    force = np.where(T < t_open - 0.1, 124 + 3 * (T > t0) * (T < t_hold_end), 0.0)
    force = np.where((T >= t_open - 0.1) & (T < t_open + 0.05), ramp(T, t_open - 0.1, t_open + 0.05, 124, 0), force)

    stroke = 21.0 * eff["ejector"]                              # Auswerferweg
    ej = smooth(T, t_eject, 0.15, 0, stroke) - smooth(T, t_eject + 0.4, 0.15, 0, stroke)
    ej_speed = np.gradient(ej, DT)

    noise = lambda s: rng.normal(0, s, N)
    curves = {
        "einspritzdruck_ist_bar": p + noise(1.5),
        "schneckenvolumen_ist_cm3": v + noise(0.01),
        "auswerferweg_ist_mm": ej + noise(0.02),
        "einspritzstrom_ist_cm3_per_s": q + noise(0.05),
        "werkzeuggeschwindigkeit_ist_mm_per_s": speed + noise(1.0),
        "auswerfergeschwindigkeit_ist_mm_per_s": ej_speed + noise(1.0),
        "werkzeugkraft_ist_kn": force + noise(0.3),
        "werkzeugweg_ist_mm": pos + noise(0.05),
        "druckmesssystem_3_ist_bar": cav + noise(0.8),
        "temperaturmesssystem_5_ist_degc": temp + noise(0.15),
    }
    process = {
        "influx_zykluszeit_istwert_s": round(t_eject + 0.55 + 1.6 + rng.normal(0, 0.02), 3),
        "influx_dosierzeit_s": round(t_dos, 3),
        "influx_oeltemperatur_degc": round(31 + 1.5 * np.sin(drift / 40) + rng.normal(0, 0.05), 2),
        "influx_temperaturen_heizzone_5_degc": round(melt - 3 + rng.normal(0, 0.25), 1),
        "influx_spannung_v": round(421 + rng.normal(0, 0.6)),
        "influx_werkzeugsicherungszeit_s": round(1.22 + rng.normal(0, 0.01), 3),
        "influx_betriebsart_maschine": 3.0,
    }
    curves = {k: np.round(v, 2) for k, v in curves.items()}            # Auflösung wie die Messgrafik (2 Nachkommastellen)
    return {"curves": curves, "process": process}


def recipe_plan(n_recipes: int, rng: np.random.Generator) -> list[dict]:
    """Zufällige Auswahl von Rezepturen aus dem Einstellraster; jede Stufe jedes Einstellwerts kommt vor."""
    grid = pd.MultiIndex.from_product(LEVELS.values(), names=RECIPE_COLUMNS).to_frame(index=False)
    while True:
        pick = grid.sample(n_recipes, random_state=int(rng.integers(1 << 30))).reset_index(drop=True)
        if all(pick[c].nunique() == len(LEVELS[c]) for c in RECIPE_COLUMNS):
            return pick.to_dict("records")


def build_dataset(seed: int = 7, n_recipes: int = 90) -> pd.DataFrame:
    """Synthetischer Datensatz im Format von dataset_t4/dataset_t5 (Zyklen je Rezeptur in Läufen, zwei Perioden)."""
    rng = np.random.default_rng(seed)
    recipes = recipe_plan(n_recipes, rng)
    rows, cycle_id, now = [], 1, pd.Timestamp("2026-01-12 07:00:00", tz="UTC")
    for i, recipe in enumerate(recipes):
        period = "historical" if i < int(0.7 * n_recipes) else "prospective"
        if i == int(0.7 * n_recipes):
            now += pd.Timedelta(days=7)
        for k in range(int(rng.choice([5, 5, 6, 7]))):
            c = cycle_curves(recipe, rng, drift=cycle_id)
            frame = pd.DataFrame(c["curves"])
            frame.insert(0, "cycle_key", f"{period}:{cycle_id}")
            frame.insert(1, "id", np.int32(cycle_id))
            frame.insert(2, "timestamp", now + pd.to_timedelta(T, unit="s"))
            frame.insert(3, "time_s", T)
            frame.insert(4, "sample_index", np.arange(N, dtype=np.int64))
            frame.insert(5, "source_group", period)
            frame.insert(6, "known_anomaly", False)
            frame.insert(7, "actual_quality_label", pd.array([1] * N, dtype="Int64"))
            for key, value in c["process"].items():
                frame[key] = float(value)
            for key in RECIPE_COLUMNS:
                frame[key] = float(recipe[key])
            frame["influx_nachdruckhoehe_2_bar"] = float(recipe["influx_nachdruckhoehe_1_bar"])
            rows.append(frame)
            now += pd.Timedelta(seconds=float(c["process"]["influx_zykluszeit_istwert_s"]) + float(rng.uniform(1, 4)))
            cycle_id += 1
        now += pd.Timedelta(minutes=float(rng.uniform(8, 40)))      # Rüsten zwischen Rezepturen
        if now.hour >= 16:
            now = (now + pd.Timedelta(days=1)).replace(hour=7, minute=0, second=0)
    data = pd.concat(rows, ignore_index=True)
    order = ["cycle_key", "id", "timestamp", "time_s", "sample_index", "source_group", "known_anomaly", "actual_quality_label",
             "einspritzdruck_ist_bar", "schneckenvolumen_ist_cm3", "auswerferweg_ist_mm", "einspritzstrom_ist_cm3_per_s",
             "werkzeuggeschwindigkeit_ist_mm_per_s", "auswerfergeschwindigkeit_ist_mm_per_s", "werkzeugkraft_ist_kn",
             "werkzeugweg_ist_mm", "druckmesssystem_3_ist_bar", "temperaturmesssystem_5_ist_degc",
             "influx_betriebsart_maschine", "influx_dosierzeit_s", "influx_einspritzstrom_2_cm3_per_s",
             "influx_nachdruckhoehe_1_bar", "influx_nachdruckhoehe_2_bar", "influx_nachdruckzeit_s",
             "influx_oeltemperatur_degc", "influx_restkuehlzeit_s", "influx_temperaturen_heizzone_5_degc",
             "influx_werkzeugsicherungszeit_s", "influx_zykluszeit_istwert_s", "influx_spannung_v",
             "heizzone_5_setpoint_cycle"]
    return data[order]
