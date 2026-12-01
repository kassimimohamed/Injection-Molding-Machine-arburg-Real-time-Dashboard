"""Aufteilung der Zyklen nach der T3-Regel (Schritt 2 des Hauptnotebooks, Stand des T3-Laufs).

1. Ausgeschlossene Aufzeichnungen → excluded_data_quality; bekannte Anomalien → isolated_known_anomaly.
2. Neue Rezepturen (test_unseen_recipe), geschichtet nach Aufnahmeperiode und Zeit: jede Periode gibt ≈ 15 % ihrer
   normalen Zyklen ab. Die Rezepturen einer Periode (nach erstem Auftreten geordnet) werden gleichmäßig über den
   Aufnahmezeitraum besucht (Positionen 1/2, 1/4, 3/4, 1/8, … – Van-der-Corput-Folge). Eine Rezeptur wird nur
   zurückgehalten, wenn jede Stufe jedes Einstellwerts in den übrigen Zyklen erhalten bleibt und das Kontingent der
   Periode um höchstens ein Viertel (mindestens 2 Zyklen) überschritten wird. Deterministisch, ohne Zufallszahl.
3. Übrige Rezepturen chronologisch innerhalb der Rezeptur: < 5 Zyklen → nur Training; sonst früh = Training
   (max(3, ⌊0,6·n⌋)), Mitte = Validierung (max(1, ⌊0,2·n⌋)), spät = test_seen_recipe.
"""
import numpy as np
import pandas as pd

NORMAL_SPLITS = ["train", "validation", "test_seen_recipe", "test_unseen_recipe"]


def van_der_corput(index):
    """Van-der-Corput-Zahl zur Basis 2: 1 → 1/2, 2 → 1/4, 3 → 3/4, 4 → 1/8, …"""
    value, denominator = 0.0, 1.0
    while index:
        denominator *= 2
        value += (index % 2) / denominator
        index //= 2
    return value


def time_spread_order(recipe_ids):
    """Besuchsreihenfolge: je Van-der-Corput-Position die nächstgelegene noch freie Rezeptur (nach erstem Auftreten)."""
    remaining, order, step = list(recipe_ids), [], 1
    while remaining:
        position = van_der_corput(step) * len(recipe_ids)
        ranks = np.array([recipe_ids.index(r) + 0.5 for r in remaining])
        order.append(remaining.pop(int(np.argmin(np.abs(ranks - position)))))
        step += 1
    return order


def select_unseen_recipes(normal_cycles, setpoints, cfg):
    """Rezepturen des Tests mit neuen Rezepturen (gleiche Auswahl wie T3)."""
    rule = cfg["split"]
    levels = {c: set(setpoints[c]) for c in setpoints.columns}
    summary = normal_cycles.groupby("recipe_id").agg(
        cycles=("cycle_key", "size"), first_seen=("cycle_start", "min"),
        main_source=("source_group", lambda v: v.value_counts().idxmax()))
    targets = (normal_cycles["source_group"].value_counts().sort_index() * rule["unseen_recipe_share"]).round().astype(int)

    def keeps_all_levels(held_out):
        kept = setpoints.loc[~normal_cycles["recipe_id"].isin(held_out).to_numpy()]
        return all(set(kept[c]) == levels[c] for c in setpoints.columns)

    unseen = []
    for source, target in targets.items():
        recipes = summary.loc[summary["main_source"].eq(source)].sort_index().sort_values("first_seen", kind="stable").index.tolist()
        taken = 0
        for recipe_id in time_spread_order(recipes):
            if taken >= target:
                break
            size = int(summary.at[recipe_id, "cycles"])
            # Eine große Rezeptur darf das Kontingent um höchstens ein Viertel (mindestens 2 Zyklen) überschreiten.
            if taken + size > target + max(rule["overshoot_min_cycles"], round(rule["overshoot_share"] * target)):
                continue
            if not keeps_all_levels(unseen + [recipe_id]):
                continue
            unseen.append(recipe_id)
            taken += size
        if taken == 0:  # Periode ohne passende Rezeptur: kleinste zulässige Rezeptur, damit jede Periode vertreten ist
            for recipe_id in summary.loc[recipes].sort_values("cycles", kind="stable").index:
                if keeps_all_levels(unseen + [recipe_id]):
                    unseen.append(recipe_id)
                    break
    return unseen


def assign_split(cycles, setpoints, cfg):
    """Gibt die Zyklustabelle mit der Spalte 'split' zurück.

    setpoints: Zyklusmediane der fünf Rezeptur-Einstellwerte (Index cycle_key), für die Stufenprüfung.
    """
    rule = cfg["split"]
    table = cycles.copy()
    table["split"] = ""
    excluded = table["cycle_eligibility"].eq("EXCLUDE_DATA_QUALITY")
    table.loc[excluded, "split"] = "excluded_data_quality"
    anomaly = table["known_anomaly"].astype(bool) & ~excluded
    table.loc[anomaly, "split"] = "isolated_known_anomaly"
    normal = ~table["known_anomaly"].astype(bool) & ~excluded
    normal_cycles = table.loc[normal]
    normal_setpoints = setpoints.loc[normal_cycles["cycle_key"]].round(6)

    unseen = select_unseen_recipes(normal_cycles, normal_setpoints, cfg)
    unseen_mask = normal & table["recipe_id"].isin(unseen)
    table.loc[unseen_mask, "split"] = "test_unseen_recipe"

    # Bekannte Rezepturen chronologisch: früh = Training, Mitte = Validierung, spät = Test.
    for _, recipe_cycles in table.loc[normal & ~unseen_mask].groupby("recipe_id", sort=True):
        keys = recipe_cycles.sort_values(["cycle_start", "cycle_key"])["cycle_key"].tolist()
        n = len(keys)
        if n < rule["min_cycles_known_recipe"]:
            table.loc[table["cycle_key"].isin(keys), "split"] = "train"
            continue
        n_train = max(rule["min_train_cycles"], int(np.floor(rule["train_share"] * n)))
        n_val = max(rule["min_validation_cycles"], int(np.floor(rule["validation_share"] * n)))
        if n_train + n_val >= n:
            n_val, n_train = 1, n - 2
        table.loc[table["cycle_key"].isin(keys[:n_train]), "split"] = "train"
        table.loc[table["cycle_key"].isin(keys[n_train:n_train + n_val]), "split"] = "validation"
        table.loc[table["cycle_key"].isin(keys[n_train + n_val:]), "split"] = "test_seen_recipe"

    assert table["split"].ne("").all(), "Mindestens ein Zyklus ohne Zuordnung."
    assert not set(unseen) & set(table.loc[table["split"].eq("train"), "recipe_id"])
    return table


def split_summary(table):
    """Zyklen, Rezepturen und Perioden je Datensatz."""
    rows = []
    for name, group in table.groupby("split"):
        periods = group["source_group"].value_counts()
        rows.append({"split": name, "cycles": len(group), "recipes": group["recipe_id"].nunique(),
                     **{p: int(periods.get(p, 0)) for p in ["historical", "prospective", "live_pipeline"]}})
    return pd.DataFrame(rows).set_index("split")
