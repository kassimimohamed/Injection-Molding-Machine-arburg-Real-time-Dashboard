"""Datenaufbereitung: Fensterkorrektur und Aufteilung (step2_split.py)."""
import numpy as np
import pandas as pd

from pdm import window
from pdm.data import cycle_table
from pdm.split import NORMAL_SPLITS, assign_split


def correct_recording_windows(dataset_t4: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Folgezyklus ab seinem Beginn einfrieren, kurze Aufzeichnungen auf 25 s (501 Werte) auffüllen (pdm.window)."""
    fixed, log = [], []
    for key, cycle in dataset_t4.groupby("cycle_key", sort=False):
        ordered_cycle = cycle.sort_values("time_s")
        corrected, action, start = window.correct_cycle(cycle)
        fixed.append(corrected)
        log.append({"cycle_key": key, "samples_before": len(cycle),
                    "duration_before_s": round(float(ordered_cycle.time_s.iloc[-1] - ordered_cycle.time_s.iloc[0]), 2),
                    "samples_after": len(corrected),
                    "duration_after_s": round(float(corrected.time_s.iloc[-1] - corrected.time_s.iloc[0]), 2),
                    "next_start_s": float(corrected.time_s.iloc[start]) if start is not None else None, "action": action})
    dataset_t5 = pd.concat(fixed, ignore_index=True).astype(dataset_t4.dtypes.to_dict())
    return dataset_t5, pd.DataFrame(log)


def check_recording_windows(dataset_t5: pd.DataFrame, window_log: pd.DataFrame) -> dict:
    """Prüfungen wie Schritt 1: kein zweiter Schließvorgang, 501 Werte, 25 s, Raster 0,05 s; sonst Abbruch."""
    second = sum(window.next_cycle_start(c.sort_values("time_s").reset_index(drop=True))[0] is not None
                 for _, c in dataset_t5.groupby("cycle_key", sort=False))
    sizes = dataset_t5.groupby("cycle_key").size()
    duration = dataset_t5.groupby("cycle_key").time_s.agg(lambda t: t.max() - t.min())
    grid = dataset_t5.groupby("cycle_key").time_s.apply(lambda t: np.allclose(np.diff(np.sort(t.to_numpy())), window.DT))
    checks = {"no_second_closing": int(second) == 0, "equal_length_501": bool(sizes.eq(window.N_SAMPLES).all()),
              "duration_25s": bool(np.allclose(duration, 25.0)), "grid_0_05": bool(grid.all())}
    report = {"cycles": int(sizes.size), "rows": len(dataset_t5), "actions": {k: int(v) for k, v in window_log.action.value_counts().items()},
              "checks": checks}
    assert all(checks.values()), f"Fensterkorrektur fehlerhaft: {checks}"
    return report


def assign_cycle_split(dataset_t5: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Zyklustabelle (Qualitätsprüfung, Rezeptur-ID) und Aufteilung nach der unveränderten Regel (pdm.split)."""
    setpoints = dataset_t5.groupby("cycle_key")[cfg["data"]["recipe_setpoints"]].median()
    return assign_split(cycle_table(dataset_t5, cfg), setpoints, cfg)


def summarize_split(split: pd.DataFrame) -> pd.DataFrame:
    """Zyklen und Rezepturen je Teildatensatz (Übersicht)."""
    rows = []
    for name in NORMAL_SPLITS + ["isolated_known_anomaly", "excluded_data_quality"]:
        part = split[split.split.eq(name)]
        rows.append({"split": name, "cycles": len(part), "recipes": int(part.recipe_id.nunique())})
    return pd.DataFrame(rows)
