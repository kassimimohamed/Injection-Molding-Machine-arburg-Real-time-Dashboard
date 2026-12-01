"""Einmaliger Test des eingefrorenen Modells und Kriterien je Testsatz (stepA).

- Testsätze: bekannte und neue Rezepturen; je normaler Testzyklus 24 synthetische Abweichungen (6 Typen × 4 Stufen)
- Alarm = Phasenprüfung „nicht bewertet“ oder Score > τ (T² + SPE: eine Kennzahl über ihrem Grenzwert)
- K1 FPR bekannt ≤ 5 %, K2 FPR neu ≤ 10 %, K3 MCC ≥ 0,30, K4 ROC-AUC ≥ 0,80, K5 Abdeckung ≥ 4/6, K6 max |ρ| ≤ 0,3,
  K7 VK Grenzwert ≤ 0,20 (Validierung, Bootstrap), K8 Recall Düse ≥ 0,90 (16 Düsenzyklen der T3-Rohdaten)
Die zusätzlichen Analysen der Modellentwicklung (Position im Rezepturlauf, η², Einzelmerkmal-Vergleich) bleiben in
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from pdm import deviations, evaluation, models, phase_check, residualize
from pdm.data import SETPOINT_COLUMNS, cycle_setpoints, cycle_table, prepare_samples
from pdm.features import build_features
from pdm.pca import model_inputs, t2_spe

from ..common import config_tag

CRITERIA = [("K1 FPR bekannte Rezepturen ≤ 5 %", lambda r: r["FPR__test_seen"] <= 0.05),
            ("K2 FPR neue Rezepturen ≤ 10 %", lambda r: r["FPR__test_unseen"] <= 0.10),
            ("K3 MCC ≥ 0,30", lambda r: r["MCC"] >= 0.30), ("K4 ROC-AUC ≥ 0,80", lambda r: r["ROC_AUC"] >= 0.80),
            ("K5 Abdeckung ≥ 4/6", lambda r: r["coverage"] >= 4), ("K6 max |ρ| ≤ 0,3", lambda r: r["max_abs_rho"] <= 0.3),
            ("K7 VK Grenzwert ≤ 0,20", lambda r: r["threshold_CV"] <= 0.20),
            ("K8 Recall Düse ≥ 0,90", lambda r: r["nozzle"]["recall"] >= 0.90)]


def ratio_scores(frozen, name, features, setpoints):
    """Score / τ je Zeile (T² + SPE: größeres Verhältnis); Alarm ⇔ Verhältnis > 1 (gleich der Regel Score > τ)."""
    c = frozen["configurations"][name]
    Z = residualize.standardized(residualize.normalized_residuals(features, setpoints, frozen["scaler"], frozen["compressors"],
                                                                  frozen["recipe_regressor"]), frozen["compressors"])
    pca = frozen["pca"]["pca"]
    X = model_inputs(pca, Z, frozen["c_variant_log_t2_spe_stats"])[c["variant"]]
    m = c["model"]
    if c["family"] in ("LOF", "Isolation Forest"):
        s = -m.score_samples(X)
    elif c["family"] == "OCSVM":
        s = -m.decision_function(X)
    elif c["family"] == "Autoencoder":
        s = np.mean([np.mean(np.square(X - a.predict(X)), axis=1) for a in m], axis=0)
    else:
        s = np.column_stack(t2_spe(pca, Z))
    tau = np.asarray(c["threshold"])
    return (np.max(s / tau, axis=1) if s.ndim == 2 else s / tau[0]), s


def evaluate_test(dataset_t5, split, frozen, validation_rows, t3_raw, cfg):
    """Testzyklen und Abweichungen bewerten; Kennzahlen K1–K8 je eingefrorener Konfiguration."""
    samples = prepare_samples(dataset_t5, cfg)
    train_keys = split[split.split.eq("train")].cycle_key.tolist()
    test = split[split.split.isin(["test_seen_recipe", "test_unseen_recipe"])]
    frames, metas = [], []
    for t_index, kind in enumerate(cfg["deviations"]["test"], start=1):
        funcs = [(label, f) for k, label, f, _ in deviations.test_deviations(cfg) if k == kind]
        d_samples, d_meta = deviations.apply_deviations(samples, test.cycle_key, funcs, lambda key, i, t=t_index: f"{key}__dev{t}_{i}")
        frames.append(d_samples)
        metas.append(d_meta.assign(deviation=kind, level=d_meta.label))
    dev_samples, dev_meta = pd.concat(frames), pd.concat(metas, ignore_index=True)
    src = test.set_index("cycle_key")
    dev_labels = dev_meta.assign(recipe_id=src.loc[dev_meta.source_key, "recipe_id"].to_numpy(),
                                 split=src.loc[dev_meta.source_key, "split"].to_numpy())
    frame = pd.concat([samples[samples.cycle_key.isin(train_keys + test.cycle_key.tolist())], dev_samples])
    labels = pd.concat([split[["cycle_key", "recipe_id", "split"]], dev_labels[["cycle_key", "recipe_id", "split"]]])
    test_features = build_features(frame, labels, cfg)
    test_setpoints = cycle_setpoints(frame)
    status = phase_check.check_cycles(frame[~frame.cycle_key.isin(train_keys)])
    set_name = {"test_seen_recipe": "test_seen", "test_unseen_recipe": "test_unseen"}
    rows = pd.concat([test.assign(set=test.split.map(set_name), deviation="keine", level="", source_key=test.cycle_key)[
                          ["cycle_key", "set", "deviation", "level", "source_key"]],
                      dev_meta.assign(set=src.loc[dev_meta.source_key, "split"].map(set_name).to_numpy())[
                          ["cycle_key", "set", "deviation", "level", "source_key"]]], ignore_index=True)
    passed = status.status.reindex(rows.cycle_key).eq(phase_check.STATUS_OK).to_numpy()
    references = {k: v["ref"] for k, v in cfg["deviations"]["test"].items()}

    val_clean = validation_rows.deviation.eq("keine").to_numpy()
    boot = evaluation.bootstrap_rows(validation_rows.loc[val_clean, "recipe_id"].to_numpy(), cfg["thresholds"]["bootstrap_resamples"])
    meta_by_key = split.set_index("cycle_key")
    scored = rows.copy()
    for column in ["recipe_id", "source_group", "cycle_start"]:
        scored[column] = scored.source_key.map(meta_by_key[column]).to_numpy()
    scored["status"] = status.status.reindex(rows.cycle_key).to_numpy()
    results, per_level = {}, []
    keys = rows.cycle_key[passed]
    for name, c in frozen["configurations"].items():
        ratio = np.full(len(rows), np.nan)
        ratio[passed], _ = ratio_scores(frozen, name, test_features.loc[keys], test_setpoints.loc[keys])
        tag = config_tag(name)
        scored[f"ratio__{tag}"] = ratio
        scored[f"alarm__{tag}"] = (ratio > 1) | ~passed
        res = evaluation.test_metrics(rows, ratio, 1.0, passed, references)
        both = pd.concat([rows.assign(set="test_seen"), rows.assign(set="test_unseen")], ignore_index=True)
        pooled = evaluation.test_metrics(both, np.r_[ratio, ratio], 1.0, np.r_[passed, passed], references)
        res.update({"MCC": pooled["MCC__test_seen"], "ROC_AUC": pooled["ROC_AUC__test_seen"],
                    "coverage": pooled["coverage__test_seen"], "FPR_both": pooled["FPR__test_seen"]})
        det = evaluation.detection_per_level(rows, ratio, 1.0, passed)
        det_both = evaluation.detection_per_level(rows.assign(set="test_seen"), ratio, 1.0, passed).assign(set="beide")
        det = pd.concat([det, det_both]).assign(config=name)
        det["reference"] = [references[d] == lv for d, lv in zip(det.deviation, det.level)]
        per_level.append(det)
        clean = scored[scored.deviation.eq("keine") & scored.status.eq(phase_check.STATUS_OK)]
        rho = {col: float(spearmanr(clean[f"ratio__{tag}"], test_setpoints.loc[clean.cycle_key, col])[0]) for col in SETPOINT_COLUMNS}
        res.update({"rho": rho, "max_abs_rho": max(abs(v) for v in rho.values())})
        val_scores = frozen["validation_scores"][models.score_key(c["variant"], c["family"],
                                                                  json.dumps(c["params"]) if c["params"] else "{}")][val_clean]
        res["threshold_CV"] = evaluation.threshold_cv(val_scores, c["q"], boot)
        res["phase_flagged_normal"] = {s: int((~passed & rows.deviation.eq("keine").to_numpy() & rows.set.eq(s).to_numpy()).sum())
                                       for s in ["test_seen", "test_unseen"]}
        results[name] = res

    # K8: 16 Düsenzyklen aus den T3-Rohdaten (nicht Teil des T5-Datensatzes)
    t3_table = cycle_table(t3_raw, cfg)
    nozzle_keys = t3_table.loc[t3_table.known_anomaly & t3_table.cycle_eligibility.ne("EXCLUDE_DATA_QUALITY"), "cycle_key"].tolist()
    nozzle_samples = prepare_samples(t3_raw[t3_raw.cycle_key.isin(nozzle_keys)], cfg)
    nozzle_status = phase_check.check_cycles(nozzle_samples).reindex(nozzle_keys)
    n_ok = nozzle_status.status.eq(phase_check.STATUS_OK)
    nozzle = {"cycles": len(nozzle_keys), "phase_flagged": int((~n_ok).sum())}
    for name in frozen["configurations"]:
        flagged_by_model = 0
        if n_ok.any():
            ok_keys = nozzle_status.index[n_ok].tolist()
            nf = build_features(pd.concat([samples[samples.cycle_key.isin(train_keys)],
                                           nozzle_samples[nozzle_samples.cycle_key.isin(ok_keys)]]),
                                pd.concat([split[["cycle_key", "recipe_id", "split"]],
                                           pd.DataFrame({"cycle_key": ok_keys, "recipe_id": -1, "split": "isolated_known_anomaly"})]), cfg)
            r, _ = ratio_scores(frozen, name, nf.loc[ok_keys], cycle_setpoints(nozzle_samples).loc[ok_keys])
            flagged_by_model = int((r > 1).sum())
        results[name]["nozzle"] = {**nozzle, "model_flagged": flagged_by_model,
                                   "recall": (nozzle["phase_flagged"] + flagged_by_model) / len(nozzle_keys)}
    for res in results.values():
        res["criteria"] = {k: bool(f(res)) for k, f in CRITERIA}
        res["passed"] = int(sum(res["criteria"].values()))
    return scored, pd.concat(per_level), json.loads(json.dumps({"main": frozen["main"], "results": results}, default=float))


def _spearman(a, b):
    """Pearson-Korrelation der Durchschnittsränge (= Spearman ρ)."""
    return float(np.corrcoef(pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy())[0, 1])


def criteria_per_set(test_rows_scored, test_results, dataset_t5, validation_core_criteria, cfg):
    """Die 6 Kernkriterien je Testsatz (bekannt ≤ 5 %, neu ≤ 10 %) und auf der Validierung."""
    columns = cfg["data"]["recipe_setpoints"]
    main = test_results["main"]
    r = test_results["results"][main]
    tag = main.replace(" / ", "_").replace(" ", "_")
    setpoints = dataset_t5.groupby("cycle_key")[columns].median()
    levels = np.array(cfg["data"]["melt_temperature_levels"])
    setpoints[columns[0]] = levels[np.abs(setpoints[columns[0]].to_numpy()[:, None] - levels).argmin(axis=1)]
    out = {"main": main, "test": {}}
    for s, limit in [("test_seen", 0.05), ("test_unseen", 0.10)]:
        clean = test_rows_scored[test_rows_scored.set.eq(s) & test_rows_scored.deviation.eq("keine")]
        rho = {c: _spearman(clean[f"ratio__{tag}"], setpoints.loc[clean.cycle_key, c]) for c in columns}
        k = max(rho, key=lambda x: abs(rho[x]))
        row = {"FPR": r[f"FPR__{s}"], "coverage": r[f"coverage__{s}"], "ROC_AUC": r[f"ROC_AUC__{s}"], "MCC": r[f"MCC__{s}"],
               "max_abs_rho": abs(rho[k]), "max_rho_setpoint": k, "rho": rho, "threshold_CV": r["threshold_CV"]}
        row["criteria"] = {"FPR": row["FPR"] <= limit + 1e-12, "MCC": row["MCC"] >= 0.30, "ROC_AUC": row["ROC_AUC"] >= 0.80,
                           "coverage": row["coverage"] >= 4, "rho": row["max_abs_rho"] <= 0.30, "CV": row["threshold_CV"] <= 0.20}
        row["passed"] = int(sum(row["criteria"].values()))
        out["test"][s] = row
    v = validation_core_criteria.iloc[0]
    out["validation"] = {"FPR": float(v.FPR), "coverage": int(v.coverage), "ROC_AUC": float(v.ROC_AUC), "MCC": float(v.MCC),
                         "max_abs_rho": float(v.max_abs_rho), "threshold_CV": float(v.threshold_CV), "passed": int(v.passed)}
    out["overall_K1_K8"] = {"passed": r["passed"], "criteria": r["criteria"]}
    return json.loads(json.dumps(out, default=float))
