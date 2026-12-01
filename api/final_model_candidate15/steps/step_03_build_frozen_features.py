"""Apply Candidate 15's frozen feature and normalization pipeline."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
FINAL_ROOT = ROOT / "final_model_candidate15"
INPUT_PATH = FINAL_ROOT / "artifacts" / "step_02_preparation" / "prepared_completed_cycles.parquet"
OUTPUT_DIR = FINAL_ROOT / "artifacts" / "step_03_features"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = FINAL_ROOT / "frozen_artifacts" / "best_anomaly_model.joblib"
PREPROCESSING_PATH = FINAL_ROOT / "frozen_artifacts" / "candidate15_physical_preprocessing.joblib"
TRANSFORM_PATH = FINAL_ROOT / "steps" / "candidate15_frozen_transform.py"


def main() -> None:
    required_paths = [INPUT_PATH, MODEL_PATH, PREPROCESSING_PATH, TRANSFORM_PATH]
    missing_paths = [str(path) for path in required_paths if not path.is_file()]
    if missing_paths:
        raise FileNotFoundError("Step 3 required input missing: " + ", ".join(missing_paths))

    package = joblib.load(MODEL_PATH)
    preprocessing = joblib.load(PREPROCESSING_PATH)
    frozen_feature_cols = list(package["feature_columns"])
    if frozen_feature_cols != list(preprocessing["feature_columns"]):
        raise ValueError("Frozen model and preprocessing feature schemas do not match.")
    if not frozen_feature_cols:
        raise ValueError("The frozen Candidate 15 feature schema is empty.")

    increment = pd.read_parquet(INPUT_PATH)

    if increment.empty:
        print(
        "No READY cycle from Step 2. "
        "Skipping Candidate 15 feature extraction."
        )
        return

    if increment.empty:
        stale_outputs = [
            OUTPUT_DIR / "candidate15_model_input.parquet",
            OUTPUT_DIR / "candidate15_model_input.csv",
            OUTPUT_DIR / "candidate15_raw_cycle_features.parquet",
            OUTPUT_DIR / "feature_transformation_audit.csv",
        ]

        for path in stale_outputs:
            if path.is_file():
                path.unlink()

        print(
            "No READY cycle from Step 2. "
            "Skipping Candidate 15 feature extraction. "
            "Old Step-3 batch artifacts were removed."
        )
        return

    # The preserved transform reads these explicit variables and performs no fitting.
    output_root = OUTPUT_DIR
    CANDIDATE15_MODEL_PATH = MODEL_PATH
    CANDIDATE15_PREPROCESSING_PATH = PREPROCESSING_PATH
    namespace = {
        "increment": increment,
        "output_root": output_root,
        "CANDIDATE15_MODEL_PATH": CANDIDATE15_MODEL_PATH,
        "CANDIDATE15_PREPROCESSING_PATH": CANDIDATE15_PREPROCESSING_PATH,
        "frozen_feature_cols": frozen_feature_cols,
    }
    transform_code = TRANSFORM_PATH.read_text(encoding="utf-8-sig")
    exec(compile(transform_code, str(TRANSFORM_PATH), "exec"), namespace)
    model_input = namespace["prospective_cycle_features_model_input"].copy()
    raw_cycle_features = namespace["prospective"].copy()

    produced_ids = set(pd.to_numeric(model_input["id"], errors="coerce").dropna().astype(int))
    expected_ids = set(pd.to_numeric(increment["id"], errors="coerce").dropna().astype(int))
    if produced_ids != expected_ids:
        raise ValueError(
            f"Frozen transform cycle mismatch: expected {sorted(expected_ids)}, "
            f"produced {sorted(produced_ids)}."
        )

    features = model_input[frozen_feature_cols].apply(pd.to_numeric, errors="coerce")
    if features.isna().any().any() or not np.isfinite(features.to_numpy(float)).all():
        raise ValueError("Candidate 15 frozen model input contains NaN or infinite values.")

    output_path = OUTPUT_DIR / "candidate15_model_input.parquet"
    csv_path = OUTPUT_DIR / "candidate15_model_input.csv"
    audit_path = OUTPUT_DIR / "feature_transformation_audit.csv"
    model_input.to_parquet(output_path, index=False)
    model_input.to_csv(csv_path, index=False, encoding="utf-8-sig")
    raw_cycle_features.to_parquet(
        OUTPUT_DIR / "candidate15_raw_cycle_features.parquet", index=False
    )

    audit = pd.DataFrame({
        "feature": frozen_feature_cols,
        "minimum": features.min().to_numpy(),
        "maximum": features.max().to_numpy(),
        "finite_values": np.isfinite(features.to_numpy(float)).sum(axis=0),
        "cycles": len(features),
    })
    audit.to_csv(audit_path, index=False, encoding="utf-8-sig")

    regime_counts = model_input.get(
        "regime_status", pd.Series("not_available", index=model_input.index)
    ).value_counts()
    regime_text = ", ".join(f"{name}={count}" for name, count in regime_counts.items())
    print("STEP 3 - FROZEN CANDIDATE 15 FEATURE TRANSFORMATION")
    print(f"Cycles transformed : {len(model_input)}")
    print(f"Frozen features    : {len(frozen_feature_cols)}")
    print(f"Invalid values     : {int(features.isna().sum().sum())}")
    print(f"Recipe support     : {regime_text}")
    print("Fitting performed  : no")
    print(f"Output             : {output_path}")


if __name__ == "__main__":
    main()
