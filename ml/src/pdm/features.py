"""Merkmalsberechnung je Zyklus (Schritt 8 des Hauptnotebooks, ohne TSFresh): 168 Merkmale in vier Familien.

  a) Statistische Kennwerte   11 Kennwerte je Messgrafik-Signal + Zyklusdauer und Abtastintervall   (112)
  c) Kanalübergreifend        Korrelationen, Zeitversatz und Arbeit zwischen physikalisch verbundenen Signalen (10)
  d) Prozessgrößen            Median, IQR, Spannweite, Standardabweichung der Prozessgrößen          (24)
  e) Phasenmerkmale           physikalisch interpretierbare Werte je Prozessphase                     (22)

Die Logik ist unverändert aus dem T3-Lauf übernommen; nur die Gliederung in Funktionen ist neu. Die nur einmal je
Zyklus gemeldeten Prozessgrößen (Zykluszeit, Dosierzeit, Werkzeugsicherungszeit) werden mit Werten aus dem
Training aufgefüllt; deshalb muss die Aufteilungstabelle die Trainingszyklen kennzeichnen.
"""
import numpy as np
import pandas as pd

FEATURE_SPLITS = {"train", "validation", "test_seen_recipe", "test_unseen_recipe", "isolated_known_anomaly"}
CYCLE_REPORTED = ["influx_zykluszeit_istwert_s", "influx_dosierzeit_s", "influx_werkzeugsicherungszeit_s"]
STAT_SUFFIXES = ["mean", "std", "min", "max", "range", "median", "iqr", "rms", "area", "mean_abs_change", "peak_time_ratio"]

# Phasenmerkmale: Name, Signal, Phase, Definition (Zeiten ab Einspritzbeginn).
CORE_DEFINITIONS = pd.DataFrame([
    ("core__einspritzdruck_max_bar", "Einspritzdruck", "Einspritzen", "max p(t)"),
    ("core__zeit_bis_druckspitze_s", "Einspritzdruck", "Einspritzen", "t(max p) - t_Einspritzbeginn"),
    ("core__einspritzstrom_mittel_cm3_per_s", "Einspritzvolumenstrom", "Einspritzen", "mean Q(t), t_Einspritzbeginn <= t < t_Umschaltpunkt"),
    ("core__einspritzdauer_s", "Einspritzvolumenstrom", "Einspritzen", "t_Umschaltpunkt - t_Einspritzbeginn"),
    ("core__nachdruck_plateau_bar", "Einspritzdruck", "Nachdruck", "median p(t), t_Umschaltpunkt <= t < t_Dosierbeginn"),
    ("core__nachdruckdauer_s", "Einspritzdruck", "Nachdruck", "t_Dosierbeginn - t_Umschaltpunkt"),
    ("core__dosierzeit_s", "Schneckenvolumen", "Dosieren", "t_Dosierende - t_Dosierbeginn"),
    ("core__dosiervolumen_cm3", "Schneckenvolumen", "Dosieren", "max V(t) - min V(t) after the Umschaltpunkt"),
    ("core__massepolster_cm3", "Schneckenvolumen", "Dosieren", "min V(t) within 120 samples after the Umschaltpunkt"),
    ("core__staudruck_bar", "Einspritzdruck", "Dosieren", "median p(t), t_Dosierbeginn <= t <= t_Dosierende"),
    ("core__schliesskraft_kn", "Werkzeugkraft", "Werkzeug", "median F(t), t_Einspritzbeginn <= t < t_Dosierbeginn"),
    ("core__kraftabbau_zeit_s", "Werkzeugkraft", "Werkzeug", "first t > t_Umschaltpunkt with F(t) < 0.5 Schliesskraft, minus t_Einspritzbeginn"),
    ("core__werkzeugoeffnung_zeit_s", "Werkzeuggeschwindigkeit", "Werkzeug", "t_Oeffnungsbeginn - t_Einspritzbeginn"),
    ("core__oeffnungsgeschwindigkeit_max_mm_per_s", "Werkzeuggeschwindigkeit", "Werkzeug", "max(-v_Werkzeug(t))"),
    ("core__werkzeugweg_max_mm", "Werkzeugweg", "Werkzeug", "max s_Werkzeug(t)"),
    ("core__auswerferhub_mm", "Auswerferweg", "Auswerfen", "max s_Auswerfer(t)"),
    ("core__auswerfdauer_s", "Auswerferweg", "Auswerfen", "t(s_Auswerfer < 1 mm after ejection) - t(s_Auswerfer > 1 mm)"),
    ("core__auswerfergeschwindigkeit_max_mm_per_s", "Auswerfergeschwindigkeit", "Auswerfen", "max |v_Auswerfer(t)|"),
    ("core__zykluszeit_s", "Prozessgrößen", "Prozessgrößen", "Zykluszeit of the cycle (reported or filled)"),
    ("core__oeltemperatur_degc", "Prozessgrößen", "Prozessgrößen", "median Öltemperatur in the cycle"),
    ("core__netzspannung_v", "Prozessgrößen", "Prozessgrößen", "median Netzspannung in the cycle"),
    ("core__heizzone_5_ist_degc", "Prozessgrößen", "Prozessgrößen", "median Ist-Temperatur Zylinderheizzone 5 in the cycle"),
], columns=["feature", "signal", "phase", "formula"])


def first_time(time_values, mask):
    """Zeitpunkt des ersten True in mask (NaN, falls keiner)."""
    hits = np.flatnonzero(mask)
    return float(time_values[hits[0]]) if len(hits) else np.nan


# ---------------------------------------------------------------------------- Vorbereitung der Abtastwerte
def own_cycle_samples(samples, split_table, stroke_speed_limit):
    """Abtastwerte zugelassener Zyklen, beschnitten am Schließhub des Folgezyklus (sonst doppelte Bewegungsmerkmale)."""
    keys = set(split_table.loc[split_table["split"].isin(FEATURE_SPLITS), "cycle_key"])
    frame = samples.loc[samples["cycle_key"].isin(keys)].copy().sort_values(["cycle_key", "time_s", "sample_index"])
    keep = np.ones(len(frame), dtype=bool)
    speed_all = frame["werkzeuggeschwindigkeit_ist_mm_per_s"].to_numpy(dtype=float)
    for positions in frame.groupby("cycle_key", sort=False).indices.values():
        speed = speed_all[positions]
        opening = np.flatnonzero(speed < -stroke_speed_limit)
        if not len(opening):
            continue
        next_closing = np.flatnonzero(speed[opening[0]:] > stroke_speed_limit)
        if len(next_closing):
            keep[positions[opening[0] + next_closing[0]:]] = False
    return frame.loc[keep]


def _curve_cycle_times(cycle, cycle_time_after_ejection_s):
    """Zykluszeit (Auswerfende + 2,09 s) und Dosierdauer aus den Kurven, für Zyklen ohne gemeldeten Wert."""
    t = cycle["time_s"].to_numpy(dtype=float)
    flow = cycle["einspritzstrom_ist_cm3_per_s"].to_numpy(dtype=float)
    screw = cycle["schneckenvolumen_ist_cm3"].to_numpy(dtype=float)
    ejector = cycle["auswerferweg_ist_mm"].to_numpy(dtype=float)
    ejection_start = first_time(t, ejector > 1)
    ejection_end = first_time(t, (t > ejection_start) & (ejector < 1))
    dosing = np.nan
    flow_max = np.nanmax(flow[:80]) if np.isfinite(flow[:80]).any() else np.nan
    switchover = first_time(t, (t > first_time(t, flow > 0.9 * flow_max)) & (flow < 0.8 * flow_max))
    if np.isfinite(switchover):
        start = int(np.flatnonzero(t >= switchover)[0])
        front = start + int(np.nanargmin(screw[start:start + 120]))
        low, high = screw[front], np.nanmax(screw[front:])
        dosing_start = first_time(t, (t > t[front]) & (screw > low + 0.3))
        dosing_end = first_time(t, (t > dosing_start) & (screw >= low + 0.98 * (high - low)))
        dosing = dosing_end - dosing_start
    return pd.Series({"influx_zykluszeit_istwert_s": ejection_end + cycle_time_after_ejection_s,
                      "influx_dosierzeit_s": dosing, "influx_werkzeugsicherungszeit_s": np.nan})


def fill_cycle_reported_values(frame, split_table, cycle_time_after_ejection_s):
    """Je Zyklus gemeldete Werte vereinheitlichen: letzter Wert der Aufzeichnung; fehlend/0 → Kurve, dann
    Trainingsmedian der Rezeptur, dann Trainingsmedian (Werkzeugsicherungszeit direkt Trainingsmedian)."""
    reported = frame.groupby("cycle_key", sort=False)[CYCLE_REPORTED].last()
    curve = frame.groupby("cycle_key", sort=False).apply(lambda c: _curve_cycle_times(c, cycle_time_after_ejection_s))
    meta = split_table.set_index("cycle_key")
    recipe = meta["recipe_id"].reindex(reported.index)
    is_training = meta["split"].reindex(reported.index).eq("train")
    # Die Kurven-Dosierdauer ist systematisch länger als die gemeldete Dosierzeit: Trainingsmedian der Differenz abziehen.
    dosing_reported = reported["influx_dosierzeit_s"]
    offset = float((curve["influx_dosierzeit_s"] - dosing_reported).where(is_training & dosing_reported.gt(0)).median())
    curve["influx_dosierzeit_s"] = curve["influx_dosierzeit_s"] - offset
    for signal in CYCLE_REPORTED:
        values = reported[signal]
        missing = values.le(0) | values.isna()
        training_values = values.where(is_training & ~missing)
        recipe_median = training_values.groupby(recipe).transform("median")
        filled = curve[signal].where(missing)
        use_recipe = missing & filled.isna() & recipe_median.notna() & (signal != "influx_werkzeugsicherungszeit_s")
        filled = filled.fillna(recipe_median.where(use_recipe))
        use_global = missing & filled.isna()
        filled = filled.fillna(pd.Series(float(training_values.median()), index=values.index).where(use_global))
        reported[signal] = values.mask(missing, filled)
    frame = frame.copy()
    for signal in CYCLE_REPORTED:
        frame[signal] = frame["cycle_key"].map(reported[signal])
    return frame


# ---------------------------------------------------------------------------- Merkmalsfamilien
def physical_features(cycle, signals):
    """a) Statistische Kennwerte je Messgrafik-Signal (Verteilung, Form, Energie, Zeitpunkt)."""
    result = {}
    t = cycle["time_s"].to_numpy(dtype=float)
    duration = max(float(np.nanmax(t) - np.nanmin(t)), 1e-12)
    for signal in signals:
        values = cycle[signal].to_numpy(dtype=float)
        finite = np.isfinite(t) & np.isfinite(values)
        vt, vv = t[finite], values[finite]
        prefix = f"physical__{signal}"
        if len(vv) < 2:
            result.update({f"{prefix}__{s}": np.nan for s in STAT_SUFFIXES})
            continue
        baseline = np.median(vv[:min(3, len(vv))])
        peak = int(np.argmax(np.abs(vv - baseline)))
        result.update({
            f"{prefix}__mean": float(np.mean(vv)), f"{prefix}__std": float(np.std(vv, ddof=0)),
            f"{prefix}__min": float(np.min(vv)), f"{prefix}__max": float(np.max(vv)),
            f"{prefix}__range": float(np.ptp(vv)), f"{prefix}__median": float(np.median(vv)),
            f"{prefix}__iqr": float(np.percentile(vv, 75) - np.percentile(vv, 25)),
            f"{prefix}__rms": float(np.sqrt(np.mean(np.square(vv)))), f"{prefix}__area": float(np.trapz(vv, vt)),
            f"{prefix}__mean_abs_change": float(np.mean(np.abs(np.diff(vv)))),
            f"{prefix}__peak_time_ratio": float((vt[peak] - vt.min()) / duration),
        })
    result["physical__observed_cycle_duration_s"] = duration
    result["physical__sample_interval_median_s"] = float(np.nanmedian(np.diff(t)))
    return pd.Series(result)


def scalar_features(cycle, signals):
    """d) Prozessgrößen: Median, IQR, Spannweite und Standardabweichung je Zyklus."""
    result = {}
    for signal in signals:
        values = pd.to_numeric(cycle[signal], errors="coerce").to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        prefix = f"scalar__{signal}"
        if not len(values):
            result.update({f"{prefix}__{s}": np.nan for s in ["median", "iqr", "range", "std"]})
            continue
        result.update({f"{prefix}__median": float(np.median(values)),
                       f"{prefix}__iqr": float(np.percentile(values, 75) - np.percentile(values, 25)),
                       f"{prefix}__range": float(np.ptp(values)), f"{prefix}__std": float(np.std(values, ddof=0))})
    return pd.Series(result)


def _safe_correlation(left, right):
    valid = np.isfinite(left) & np.isfinite(right)
    if valid.sum() < 3 or np.std(left[valid]) == 0 or np.std(right[valid]) == 0:
        return np.nan
    return float(np.corrcoef(left[valid], right[valid])[0, 1])


def _peak_time(values, t):
    valid = np.isfinite(values) & np.isfinite(t)
    return float(t[valid][np.argmax(np.abs(values[valid]))]) if valid.any() else np.nan


def cross_signal_features(cycle):
    """c) Kanalübergreifende Merkmale: Richtung und Zeitbezug physikalisch verbundener Signale."""
    get = lambda name: cycle[name].to_numpy(dtype=float)
    t, pressure, cavity, flow = get("time_s"), get("einspritzdruck_ist_bar"), get("druckmesssystem_3_ist_bar"), get("einspritzstrom_ist_cm3_per_s")
    clamp, temperature = get("werkzeugkraft_ist_kn"), get("temperaturmesssystem_5_ist_degc")
    valid = np.isfinite(t) & np.isfinite(pressure) & np.isfinite(flow)
    return pd.Series({
        "cross__pressure_flow_work_proxy": float(np.trapz(pressure[valid] * flow[valid], t[valid])),
        "cross__injection_cavity_correlation": _safe_correlation(pressure, cavity),
        "cross__injection_cavity_peak_lag_s": _peak_time(cavity, t) - _peak_time(pressure, t),
        "cross__cavity_to_injection_peak_ratio": float(np.nanmax(np.abs(cavity)) / max(np.nanmax(np.abs(pressure)), 1e-12)),
        "cross__clamp_pressure_correlation": _safe_correlation(clamp, pressure),
        "cross__clamp_pressure_peak_lag_s": _peak_time(clamp, t) - _peak_time(pressure, t),
        "cross__mold_position_speed_correlation": _safe_correlation(get("werkzeugweg_ist_mm"), get("werkzeuggeschwindigkeit_ist_mm_per_s")),
        "cross__screw_position_flow_correlation": _safe_correlation(get("schneckenvolumen_ist_cm3"), flow),
        "cross__ejector_position_speed_correlation": _safe_correlation(get("auswerferweg_ist_mm"), get("auswerfergeschwindigkeit_ist_mm_per_s")),
        "cross__temperature_cycle_range_degc": float(np.nanmax(temperature) - np.nanmin(temperature)),
    })


def core_features(cycle):
    """e) Phasenmerkmale aus den Phasenmarken (Einspritzbeginn, Umschaltpunkt, Dosierbeginn/-ende, Öffnung, Auswerfen)."""
    values = dict.fromkeys(CORE_DEFINITIONS["feature"], np.nan)
    get = lambda name: cycle[name].to_numpy(dtype=float)
    t, pressure, flow, screw = get("time_s"), get("einspritzdruck_ist_bar"), get("einspritzstrom_ist_cm3_per_s"), get("schneckenvolumen_ist_cm3")
    force, mold_position, mold_speed = get("werkzeugkraft_ist_kn"), get("werkzeugweg_ist_mm"), get("werkzeuggeschwindigkeit_ist_mm_per_s")
    ejector, ejector_speed = get("auswerferweg_ist_mm"), get("auswerfergeschwindigkeit_ist_mm_per_s")
    flow_max = np.nanmax(flow[:80]) if np.isfinite(flow[:80]).any() else np.nan
    t_start = first_time(t, flow > 0.1 * flow_max)
    t_switch = first_time(t, (t > first_time(t, flow > 0.9 * flow_max)) & (flow < 0.8 * flow_max))
    if np.isfinite(pressure).any():
        values["core__einspritzdruck_max_bar"] = float(np.nanmax(pressure))
        values["core__zeit_bis_druckspitze_s"] = float(t[np.nanargmax(pressure)]) - t_start
    injection = (t >= t_start) & (t < t_switch)
    if injection.any():
        values["core__einspritzstrom_mittel_cm3_per_s"] = float(np.nanmean(flow[injection]))
    values["core__einspritzdauer_s"] = t_switch - t_start
    if np.isfinite(t_switch):
        start = int(np.flatnonzero(t >= t_switch)[0])
        front = start + int(np.nanargmin(screw[start:start + 120]))
        low, high = screw[front], np.nanmax(screw[front:])
        dosing_start = first_time(t, (t > t[front]) & (screw > low + 0.3))
        dosing_end = first_time(t, (t > dosing_start) & (screw >= low + 0.98 * (high - low)))
        holding = (t >= t_switch) & (t < dosing_start)
        if holding.any():
            values["core__nachdruck_plateau_bar"] = float(np.nanmedian(pressure[holding]))
        values["core__nachdruckdauer_s"] = dosing_start - t_switch
        values["core__dosierzeit_s"] = dosing_end - dosing_start
        values["core__dosiervolumen_cm3"] = float(high - low)
        values["core__massepolster_cm3"] = float(low)
        dosing = (t >= dosing_start) & (t <= dosing_end)
        if dosing.any():
            values["core__staudruck_bar"] = float(np.nanmedian(pressure[dosing]))
        closed = (t >= t_start) & (t < dosing_start)
        if closed.any():
            clamp_level = float(np.nanmedian(force[closed]))
            values["core__schliesskraft_kn"] = clamp_level
            values["core__kraftabbau_zeit_s"] = first_time(t, (t > t_switch) & (force < 0.5 * clamp_level)) - t_start
    fast_opening = np.flatnonzero(mold_speed < -300)
    if len(fast_opening):
        still = np.flatnonzero(mold_speed[:fast_opening[0]] > -5)
        onset = still[-1] if len(still) else fast_opening[0]
        values["core__werkzeugoeffnung_zeit_s"] = float(t[onset]) - t_start
    if np.isfinite(mold_speed).any():
        values["core__oeffnungsgeschwindigkeit_max_mm_per_s"] = float(np.nanmax(-mold_speed))
    if np.isfinite(mold_position).any():
        values["core__werkzeugweg_max_mm"] = float(np.nanmax(mold_position))
    if np.isfinite(ejector).any():
        values["core__auswerferhub_mm"] = float(np.nanmax(ejector))
        ejection_start = first_time(t, ejector > 1)
        values["core__auswerfdauer_s"] = first_time(t, (t > ejection_start) & (ejector < 1)) - ejection_start
    if np.isfinite(ejector_speed).any():
        values["core__auswerfergeschwindigkeit_max_mm_per_s"] = float(np.nanmax(np.abs(ejector_speed)))
    values["core__zykluszeit_s"] = float(cycle["influx_zykluszeit_istwert_s"].iloc[0])
    median_of = lambda name: float(np.nanmedian(pd.to_numeric(cycle[name], errors="coerce")))
    values["core__oeltemperatur_degc"] = median_of("influx_oeltemperatur_degc")
    values["core__netzspannung_v"] = median_of("influx_spannung_v")
    values["core__heizzone_5_ist_degc"] = median_of("influx_temperaturen_heizzone_5_degc")
    return pd.Series(values)


def build_features(samples, split_table, cfg):
    """168 Merkmale je Zyklus (Index cycle_key, sortiert), Reihenfolge: a), c), d), e).

    split_table: cycle_key, recipe_id, split; Trainingszyklen ('train') liefern die Auffüllwerte.
    """
    frame = own_cycle_samples(samples, split_table, cfg["features"]["stroke_speed_limit"])
    frame = fill_cycle_reported_values(frame, split_table, cfg["features"]["cycle_time_after_ejection_s"])
    grouped = frame.groupby("cycle_key", sort=False)
    families = [
        grouped.apply(lambda c: physical_features(c, cfg["data"]["high_frequency_signals"])),
        grouped.apply(cross_signal_features),
        grouped.apply(lambda c: scalar_features(c, cfg["data"]["process_signals"])),
        grouped.apply(core_features).replace([np.inf, -np.inf], np.nan),
    ]
    features = pd.concat(families, axis=1)
    features.index.name = "cycle_key"
    return features


# ---------------------------------------------------------------------------- Merkmalskatalog
SIGNAL_LABEL = {
    "einspritzdruck_ist_bar": "Einspritzdruck", "schneckenvolumen_ist_cm3": "Schneckenvolumen",
    "auswerferweg_ist_mm": "Auswerferweg", "einspritzstrom_ist_cm3_per_s": "Einspritzvolumenstrom",
    "werkzeuggeschwindigkeit_ist_mm_per_s": "Werkzeuggeschwindigkeit",
    "auswerfergeschwindigkeit_ist_mm_per_s": "Auswerfergeschwindigkeit", "werkzeugkraft_ist_kn": "Werkzeugkraft",
    "werkzeugweg_ist_mm": "Werkzeugweg", "druckmesssystem_3_ist_bar": "Druckmesssystem 3",
    "temperaturmesssystem_5_ist_degc": "Temperaturmesssystem 5",
    "influx_zykluszeit_istwert_s": "Zykluszeit", "influx_dosierzeit_s": "Dosierzeit",
    "influx_oeltemperatur_degc": "Öltemperatur", "influx_temperaturen_heizzone_5_degc": "Heizzone 5 Ist",
    "influx_spannung_v": "Netzspannung", "influx_werkzeugsicherungszeit_s": "Werkzeugsicherungszeit",
}
CROSS_SIGNALS = {
    "pressure_flow_work_proxy": ["Einspritzdruck", "Einspritzvolumenstrom"],
    "injection_cavity_correlation": ["Einspritzdruck", "Druckmesssystem 3"],
    "injection_cavity_peak_lag_s": ["Einspritzdruck", "Druckmesssystem 3"],
    "cavity_to_injection_peak_ratio": ["Einspritzdruck", "Druckmesssystem 3"],
    "clamp_pressure_correlation": ["Werkzeugkraft", "Einspritzdruck"],
    "clamp_pressure_peak_lag_s": ["Werkzeugkraft", "Einspritzdruck"],
    "mold_position_speed_correlation": ["Werkzeugweg", "Werkzeuggeschwindigkeit"],
    "screw_position_flow_correlation": ["Schneckenvolumen", "Einspritzvolumenstrom"],
    "ejector_position_speed_correlation": ["Auswerferweg", "Auswerfergeschwindigkeit"],
    "temperature_cycle_range_degc": ["Temperaturmesssystem 5"],
}
PHASES = ["Einspritzen", "Nachdruck", "Dosieren", "Werkzeug", "Auswerfen", "Prozessgrößen"]
PHASES_OF_SIGNAL = {
    "Einspritzdruck": ["Einspritzen", "Nachdruck", "Dosieren"], "Einspritzvolumenstrom": ["Einspritzen"],
    "Schneckenvolumen": ["Einspritzen", "Dosieren"], "Werkzeugkraft": ["Werkzeug"], "Werkzeugweg": ["Werkzeug"],
    "Werkzeuggeschwindigkeit": ["Werkzeug"], "Auswerferweg": ["Auswerfen"], "Auswerfergeschwindigkeit": ["Auswerfen"],
    "Druckmesssystem 3": ["Einspritzen", "Nachdruck"], "Temperaturmesssystem 5": [],
}
CATEGORY_OF_PREFIX = {"physical": "a) Statistische Kennwerte", "cross": "c) Kanalübergreifend",
                      "scalar": "d) Prozessgrößen", "core": "e) Phasenmerkmale"}


def _signals_of(feature):
    prefix, body = feature.split("__", 1)
    if prefix == "core":
        signal = CORE_DEFINITIONS.set_index("feature").at[feature, "signal"]
        if signal == "Prozessgrößen":
            return [{"zykluszeit_s": "Zykluszeit", "oeltemperatur_degc": "Öltemperatur",
                     "heizzone_5_ist_degc": "Heizzone 5 Ist", "netzspannung_v": "Netzspannung"}[body]]
        return [signal]
    if prefix == "cross":
        return CROSS_SIGNALS[body]
    for raw, label in sorted(SIGNAL_LABEL.items(), key=lambda kv: -len(kv[0])):
        if body.startswith(raw):
            return [label]
    return ["Zyklusdauer und Abtastung"]


def _phases_of(feature):
    if feature.startswith("core__"):
        return [CORE_DEFINITIONS.set_index("feature").at[feature, "phase"]]
    found = set()
    for signal in _signals_of(feature):
        found.update(PHASES_OF_SIGNAL.get(signal, ["Prozessgrößen"]))
    return sorted(found, key=PHASES.index)


def feature_manifest(columns):
    """Kategorie, Signale und Phasen je Merkmal (Grundlage der Filter und Abdeckungsprüfungen)."""
    return pd.DataFrame({
        "category": [CATEGORY_OF_PREFIX[c.split("__", 1)[0]] for c in columns],
        "signals": [", ".join(_signals_of(c)) for c in columns],
        "phases": [", ".join(_phases_of(c)) for c in columns],
    }, index=pd.Index(columns, name="feature"))
