#!/usr/bin/env bash
# Demomodell auf den synthetischen Daten trainieren (gleiche Pipeline wie Modell T5, Schritte bis zum Einfrieren).
# Aufruf aus dem Repository-Ordner: bash demo/train_demo_model.sh     (Dauer je nach Rechner 20–60 min)
set -euo pipefail
cd "$(dirname "$0")/.."
docker build -t arburg-pdm-kedro:1.0 -f ml/kedro_pdm/docker/Dockerfile ml/kedro_pdm/docker
mkdir -p demo/kedro_data demo/models
cp demo/data/derived/dataset_t5.parquet demo/data/derived/dataset_t4.parquet   # Eingang der Fensterkorrektur (unverändert)
docker run --rm \
  -v "$(pwd -W 2>/dev/null || pwd)/ml/src:/project/src:ro" \
  -v "$(pwd -W 2>/dev/null || pwd)/ml/kedro_pdm:/project/kedro_pdm" \
  -v "$(pwd -W 2>/dev/null || pwd)/demo/kedro_data:/project/kedro_pdm/data" \
  -v "$(pwd -W 2>/dev/null || pwd)/demo/config.yaml:/project/config.yaml:ro" \
  -v "$(pwd -W 2>/dev/null || pwd)/demo/data:/project/data" \
  arburg-pdm-kedro:1.0 kedro run --to-outputs=frozen_model
rm -rf demo/models/frozen_t5
cp -r demo/kedro_data/06_models/frozen_t5 demo/models/frozen_t5
echo "Demomodell: demo/models/frozen_t5"
