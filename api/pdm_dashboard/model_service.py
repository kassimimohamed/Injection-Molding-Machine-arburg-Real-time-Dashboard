"""Bewertung einzelner Zyklen mit dem eingefrorenen Modell T5 (models/frozen_t5 laut config.yaml, Hauptkonfiguration
A / Autoencoder).

Die gesamte Fachlogik kommt aus src/pdm (einzige Quelle): Fensterkorrektur (T5), Phasenprüfung, Merkmale, Auffüllwerte aus den
Trainingszyklen, Rezeptur-Regressor-Residuen, Score der Hauptkonfiguration, Merkmalszuordnung und SHAP. Dieses Modul setzt die
Funktionen nur für einen einzelnen Zyklus zusammen; es wird nichts angepasst oder neu trainiert.
"""
from __future__ import annotations

import os

# Ohne feste Angabe zählt joblib unter Windows bei jedem Aufruf die physischen Kerne (≈ 3 s).
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))

import numpy as np
import pandas as pd

from pdm import data as pdm_data
from pdm import deviations, explain, models, phase_check, residualize, window
from pdm import features as pdm_features
from pdm.config import load_config, project_path
from pdm.pca import t2_spe
from pdm.split import assign_split

# Einstellwert-Spalten der Rohdaten (Eingang) und der Merkmalsberechnung (nach prepare_samples)
RAW_SETPOINTS = ["heizzone_5_setpoint_cycle", "influx_nachdruckhoehe_1_bar", "influx_nachdruckzeit_s",
                 "influx_restkuehlzeit_s", "influx_einspritzstrom_2_cm3_per_s"]
SETPOINTS = pdm_data.SETPOINT_COLUMNS
BACKGROUND_SIZE, BACKGROUND_SEED, SHAP_SEED = 100, 0, 0

STATUS_OK, STATUS_FLAGGED, STATUS_NOT_RATED = "OK", "Auffällig", "Nicht bewertet"


def recipe_key(values) -> str:
    """Rezeptur als Text T/p/t/tc/V (z. B. 235/450/0.5/2/15)."""
    return "/".join(f"{float(v):g}" for v in values)


class ModelService:
    """Hält das eingefrorene Modell und die Trainingszyklen (für die Auffüllwerte) im Speicher."""

    def __init__(self):
        cfg = self.cfg = load_config()
        self.frozen = models.load_frozen(cfg)                       # prüft die SHA-256-Werte
        # Nur Ausführung: Vorhersage für einen Zyklus ohne Prozess-Parallelisierung (Ergebnis identisch, Datei unverändert)
        self.frozen["recipe_regressor"]["regressor"].n_jobs = 1
        self.f = explain.score_function(self.frozen)
        self.main = self.frozen["main"]
        self.tau = float(self.frozen["configurations"][self.main]["threshold"][0])
        self.residual_features = list(self.frozen["compressors"]["residual_features"])
        self.nsamples = 2 * len(self.residual_features) + 2048       # (shap-Voreinstellung 2·M + 2048)
        self.mapping = explain.feature_map(self.residual_features)
        self.levels = np.array(cfg["data"]["melt_temperature_levels"])

        raw = pdm_data.load_raw(cfg)
        table = pdm_data.cycle_table(raw, cfg)
        self.split = assign_split(table, raw.groupby("cycle_key")[cfg["data"]["recipe_setpoints"]].median(), cfg)
        samples = pdm_data.prepare_samples(raw, cfg)
        self.train_table = self.split.loc[self.split.split.eq("train"), ["cycle_key", "recipe_id", "split"]]
        train_samples = samples[samples.cycle_key.isin(self.train_table.cycle_key)]
        self.train_frame = pdm_features.own_cycle_samples(train_samples, self.train_table, cfg["features"]["stroke_speed_limit"])

        # Rezeptur-ID je Einstellwert-Tupel (wie pdm.data.recipe_ids) und die Rezepturen der Trainingsdaten
        setpoints = pdm_data.cycle_setpoints(samples)
        ids = self.split.set_index("cycle_key")["recipe_id"]
        self.recipe_ids = {recipe_key(row): int(ids[key]) for key, row in setpoints.iterrows()}
        self.train_recipes = {recipe_key(setpoints.loc[k]) for k in self.train_table.cycle_key}
        # Anzahl Trainingszyklen je Rezeptur (Aussage zur Verlässlichkeit des Rezepturmodells)
        self.recipe_train_cycles = pd.Series([recipe_key(setpoints.loc[k]) for k in self.train_table.cycle_key]).value_counts().to_dict()

        # Vergleichsverfahren z: Median und IQR der Trainingsresiduen (wie explain.comparison_contributions)
        train_res = self.frozen["residuals_training"][[f"residual__{f}" for f in self.residual_features]].to_numpy()
        self.residual_median = np.median(train_res, axis=0)
        self.background = explain.background_sample(self.frozen, BACKGROUND_SIZE, seed=BACKGROUND_SEED)
        self._raw, self._samples = raw, samples
        self.t2_spe_limits = self._t2_spe_limits()
        # Vergleichspunkte für das T²/SPE-Diagramm: Trainingszyklen (eingefrorene Kette) und normale Validierungszyklen
        # (gespeicherte Werte des Modelllaufs)
        n_clean = int(self.split.split.eq("validation").sum())
        validation = self.frozen["validation_scores"][models.score_key("B", "T² + SPE", "{}")][:n_clean]
        self.t2_spe_reference = {
            "training": [[round(v["t2"], 4), round(v["spe"], 4)] for v in self.t2_spe(train_res)],
            "validation": np.round(validation, 4).tolist(),
        }

    def _t2_spe_limits(self) -> dict:
        """Grenzwerte von T² und SPE: eingefrorene Konfiguration B / T² + SPE (nur Zusatzinformation, kein Alarm).

        Abgleich: Quantil q der gespeicherten Scores der normalen Validierungszyklen (erste Zeilen von validation_scores.npz).
        """
        n_clean = int(self.split.split.eq("validation").sum())
        clean = self.frozen["validation_scores"][models.score_key("B", "T² + SPE", "{}")][:n_clean]
        spec = self.frozen["configurations"].get("B / T² + SPE")
        if spec is None:   # nicht eingefroren (z. B. Demomodell): gleiches Quantil wie die Hauptkonfiguration
            spec = {"q": self.frozen["configurations"][self.frozen["main"]]["q"]}
        limits = np.quantile(clean, spec["q"], axis=0)
        if "threshold" in spec:
            assert np.allclose(limits, spec["threshold"], atol=1e-9), "T²/SPE-Grenzwerte weichen vom eingefrorenen Modell ab"
        return {"q": float(spec["q"]), "t2": float(limits[0]), "spe": float(limits[1])}

    def t2_spe(self, X) -> list[dict]:
        """T² und SPE je Zyklus aus den normierten Residuen (eingefrorene Kappung, Standardisierung und PCA)."""
        Z = residualize.standardized(np.atleast_2d(np.asarray(X, dtype=float)), self.frozen["compressors"])
        t2, spe = t2_spe(self.frozen["pca"]["pca"], Z)
        lim = self.t2_spe_limits
        return [{"t2": float(a), "spe": float(b), "t2_limit": lim["t2"], "spe_limit": lim["spe"], "q": lim["q"],
                 "t2_over": bool(a > lim["t2"]), "spe_over": bool(b > lim["spe"])} for a, b in zip(t2, spe)]

    # ------------------------------------------------------------------------ Einzelzyklus
    def _prepare(self, raw_rows: pd.DataFrame, setpoints: dict | None, correct_window: bool = True) -> tuple[pd.DataFrame, set]:
        """Rohzeilen (Spalte cycle_key) → Abtastwerte wie in der Merkmalsberechnung; optional Einstellwerte je Zyklus ersetzen.

        correct_window: Aufzeichnungsfenster wie der T5-Datensatz korrigieren (pdm.window; Folgezyklus einfrieren, auf 25 s
        auffüllen). Auf Zyklen des T5-Datensatzes ändert das nichts; für Live-Zyklen ist es nötig. Aus nur für die
        synthetischen Abweichungen, die im Modelllauf ebenfalls ohne erneute Korrektur bewertet wurden.
        Gibt zusätzlich die Zyklen mit fehlenden Einstellwerten zurück – vor dem Runden der Heizzone auf die Stufen, das
        einen fehlenden Wert sonst zur ersten Stufe (210 °C) machen würde.
        """
        frame = raw_rows.copy()
        if correct_window:
            frame = pd.concat([window.correct_cycle(c)[0] for _, c in frame.groupby("cycle_key", sort=False)], ignore_index=True)
        if setpoints:
            for column, name in zip(RAW_SETPOINTS, SETPOINTS):
                frame[column] = frame["cycle_key"].map({k: float(v[name]) for k, v in setpoints.items()}).fillna(frame[column])
        missing = frame.groupby("cycle_key")[RAW_SETPOINTS].median().isna().any(axis=1)
        return pdm_data.prepare_samples(frame, self.cfg), set(missing.index[missing])

    def _features(self, samples: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
        """168 Merkmale je Zyklus; Auffüllwerte aus den Trainingszyklen wie in pdm.features.build_features."""
        cfg = self.cfg
        # Trainingszyklen sind bereits im Trainingsrahmen enthalten (wie im Modelllauf) und werden nicht doppelt angehängt
        new = table[~table.cycle_key.isin(self.train_table.cycle_key)]
        own = pdm_features.own_cycle_samples(samples[samples.cycle_key.isin(new.cycle_key)], new, cfg["features"]["stroke_speed_limit"])
        filled = pdm_features.fill_cycle_reported_values(pd.concat([self.train_frame, own]), pd.concat([self.train_table, new]),
                                                         cfg["features"]["cycle_time_after_ejection_s"])
        grouped = filled[filled.cycle_key.isin(table.cycle_key)].groupby("cycle_key", sort=False)
        families = [
            grouped.apply(lambda c: pdm_features.physical_features(c, cfg["data"]["high_frequency_signals"])),
            grouped.apply(pdm_features.cross_signal_features),
            grouped.apply(lambda c: pdm_features.scalar_features(c, cfg["data"]["process_signals"])),
            grouped.apply(pdm_features.core_features).replace([np.inf, -np.inf], np.nan),
        ]
        feats = pd.concat(families, axis=1)
        feats.index.name = "cycle_key"
        return feats

    def score_cycles(self, raw_rows: pd.DataFrame, setpoints: dict | None = None, correct_window: bool = True) -> list[dict]:
        """Fensterkorrektur → Phasenprüfung → Merkmale → Residuen → Score; jeder Zyklus nur aus seinen eigenen Kurven.

        raw_rows: Rohzeilen eines oder mehrerer Zyklen (Spalte cycle_key). setpoints: {cycle_key: {Einstellwert: Wert}}
        ersetzt die Einstellwerte der Rohzeilen (z. B. korrigierte Labels).
        """
        samples, missing = self._prepare(raw_rows, setpoints, correct_window)
        values = pdm_data.cycle_setpoints(samples)
        checks = phase_check.check_cycles(samples)
        results, rated = {}, []
        for key in samples.cycle_key.unique():
            rk = recipe_key(values.loc[key])
            res = {"cycle_key": key, "setpoints": {c: float(values.at[key, c]) for c in SETPOINTS}, "recipe": rk,
                   "recipe_known": rk in self.train_recipes, "tau": self.tau, "score": None, "residuals": None, "reason": ""}
            if key in missing or values.loc[key].isna().any():
                res.update(status=STATUS_NOT_RATED, reason="Einstellwerte fehlen", recipe=None, recipe_known=None)
            elif checks.at[key, "status"] != phase_check.STATUS_OK:
                res.update(status=STATUS_NOT_RATED, reason=f"Phasenkontrolle: {checks.at[key, 'missing_phases']}")
            else:
                rated.append(key)
            results[key] = res
        if rated:
            table = pd.DataFrame({"cycle_key": rated, "recipe_id": [self.recipe_ids.get(results[k]["recipe"], -1) for k in rated],
                                  "split": "test_unseen_recipe"})
            feats = self._features(samples[samples.cycle_key.isin(rated)], table).loc[rated]
            residuals = residualize.normalized_residuals(feats, values.loc[rated], self.frozen["scaler"],
                                                         self.frozen["compressors"], self.frozen["recipe_regressor"])
            X = residuals.to_numpy(float)
            scores = self.f(X)
            for key, x, score in zip(rated, X, scores):
                results[key].update(score=float(score), residuals=x.tolist(),
                                    status=STATUS_FLAGGED if score > self.tau else STATUS_OK)
        return list(results.values())

    def score_cycle(self, raw_rows: pd.DataFrame, cycle_key: str, setpoints: dict | None = None) -> dict:
        """Ein Zyklus (Live-Weg)."""
        rows = raw_rows.assign(cycle_key=cycle_key)
        return self.score_cycles(rows, {cycle_key: setpoints} if setpoints else None)[0]

    # ------------------------------------------------------------------------ Erklärung
    def z_values(self, x) -> np.ndarray:
        """Vorzeichenbehafteter z-Wert je Merkmal: (r − Median) / IQR der Trainingsresiduen; Betrag aus pdm.explain."""
        x = np.atleast_2d(np.asarray(x, dtype=float))
        return np.sign(x - self.residual_median) * explain.comparison_contributions(x, self.frozen)

    def shap(self, x) -> tuple[np.ndarray, float]:
        """Kernel-SHAP (100 Hintergrundzyklen Seed 0, nsamples 2·M + 2048, l1_reg aus); Seed 0 je Zyklus."""
        values, expected = explain.shap_values(self.f, np.atleast_2d(x), self.background, self.nsamples, seed=SHAP_SEED)
        return values[0], expected

    def breakdown(self, z, shap_values=None) -> list[dict]:
        """Beiträge je Teilsystem → Signal → Merkmal (Summen der Beträge; Merkmale mit Vorzeichen)."""
        frame = self.mapping[["feature", "signal", "subsystem"]].copy()
        frame["z"] = np.asarray(z, dtype=float)
        frame["shap"] = np.asarray(shap_values, dtype=float) if shap_values is not None else np.nan
        out = []
        for subsystem in explain.SUBSYSTEMS:
            part = frame[frame.subsystem.eq(subsystem)]
            signals = []
            for signal, rows in part.groupby("signal", sort=False):
                signals.append({"signal": signal, "shap": float(rows.shap.abs().sum()), "z": float(rows.z.abs().sum()),
                                "features": [{"feature": r.feature, "shap": None if np.isnan(r.shap) else float(r.shap),
                                              "z": float(r.z)} for r in rows.itertuples()]})
            out.append({"subsystem": subsystem, "n_features": int(len(part)), "shap": float(part.shap.abs().sum()),
                        "z": float(part.z.abs().sum()), "signals": signals})
        return out

    # ------------------------------------------------------------------------ historische Daten
    def historical_cycles(self):
        """Alle Zyklen der Projektdaten: (cycle_key, Rohzeilen, Zeile der Aufteilungstabelle)."""
        for key, cycle in self._raw.groupby("cycle_key", sort=False):
            yield key, cycle, self.split.set_index("cycle_key").loc[key]

    def synthetic_cycles(self):
        """Die 8 Validierungsabweichungen je Validierungszyklus (wie pdm.explain.build_inputs)."""
        val = self.split[self.split.split.eq("validation")].sort_values(["cycle_start", "cycle_key"])
        raw_val = self._raw[self._raw.cycle_key.isin(val.cycle_key)]
        dev_raw, meta = deviations.apply_deviations(raw_val, val.cycle_key, list(deviations.validation_deviations(self.cfg).items()),
                                                    lambda key, i: f"{key}__dev{i}")
        return dev_raw, meta
