"""Merkmale und Filter sowie Validierungssatz mit Abweichungen (step4)."""
import pandas as pd

from pdm import deviations, selection
from pdm.data import cycle_setpoints, prepare_samples
from pdm.features import build_features, feature_manifest

from ..common import ordered


def build_training_features(dataset_t5: pd.DataFrame, split: pd.DataFrame, cfg: dict):
    """168 Merkmale der Trainings- und Validierungszyklen; Auffüllwerte nur aus den Trainingszyklen."""
    keys = ordered(split, "train").cycle_key.tolist() + ordered(split, "validation").cycle_key.tolist()
    samples = prepare_samples(dataset_t5[dataset_t5.cycle_key.isin(keys)], cfg)
    features = build_features(samples, split[split.cycle_key.isin(keys)][["cycle_key", "recipe_id", "split"]], cfg)
    return features, cycle_setpoints(samples), feature_manifest(features.columns)


def select_features(features: pd.DataFrame, manifest: pd.DataFrame, split: pd.DataFrame, cfg: dict):
    """Filter auf den Trainingszyklen (Sensorausschluss, quasi-konstant, Sprungmerkmale) → 117 Merkmale."""
    selected, reasons = selection.select_features(features.loc[ordered(split, "train").cycle_key], manifest, cfg)
    return list(selected), reasons.rename("Grund").rename_axis("feature").reset_index()


def build_validation_set(dataset_t5: pd.DataFrame, split: pd.DataFrame, cfg: dict):
    """87 normale Validierungszyklen und je 8 synthetische Abweichungen auf Rohkurvenebene."""
    train_keys = ordered(split, "train").cycle_key.tolist()
    val = ordered(split, "validation")
    samples = prepare_samples(dataset_t5[dataset_t5.cycle_key.isin(train_keys + val.cycle_key.tolist())], cfg)
    dev_samples, dev_meta = deviations.apply_deviations(samples, val.cycle_key, list(deviations.validation_deviations(cfg).items()),
                                                        lambda key, i: f"{key}__dev{i}")
    meta = pd.concat([val.assign(deviation="keine")[["cycle_key", "recipe_id", "deviation"]],
                      dev_meta.assign(recipe_id=val.set_index("cycle_key").loc[dev_meta.source_key, "recipe_id"].to_numpy(),
                                      deviation=dev_meta.label)[["cycle_key", "recipe_id", "deviation"]]], ignore_index=True)
    frame = pd.concat([samples, dev_samples])
    labels = pd.concat([split[split.cycle_key.isin(train_keys + val.cycle_key.tolist())][["cycle_key", "recipe_id", "split"]],
                        meta.assign(split="validation")[["cycle_key", "recipe_id", "split"]]])
    features = build_features(frame, labels.drop_duplicates("cycle_key"), cfg).loc[meta.cycle_key]
    return meta, features, cycle_setpoints(frame).loc[meta.cycle_key]
