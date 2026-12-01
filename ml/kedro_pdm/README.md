# kedro_pdm – ML-Pipeline des Projekts in Kedro (Modell T5)

Die vollständige Modellentwicklung (Fensterkorrektur, Aufteilung, Merkmale, Residualisierung, Modellsuche, Einfrieren,
Test) sowie Inferenz und Erklärung als Kedro-Projekt. Die Fachlogik liegt in `../src/pdm`; alle Modellparameter kommen
aus `../config.yaml` (Datensatz `pdm_config`).

## Struktur

| Pfad | Inhalt |
|---|---|
| `conf/base/catalog.yml` | Datenkatalog: alle Ein- und Ausgaben mit Ort und Format |
| `conf/base/parameters.yml` | Parameter der Kedro-Schicht (Inferenz-Eingang, SHAP) |
| `src/kedro_pdm/pipelines/` | `data_processing`, `feature_engineering`, `preprocessing`, `model_selection`, `model_freezing`, `evaluation`, `verification`, `inference`, `explanation` |
| `src/kedro_pdm/datasets/` | `PdmConfigDataset` (config.yaml), `FrozenModelDataset` (Modellordner im Format `models/frozen_t5`) |
| `src/kedro_pdm/pipeline_registry.py` | `training` (= `__default__`, Pipelines 1–7), `inference`, `explanation` |
| `docker/` | `Dockerfile` (Image `arburg-pdm-kedro:1.0`: Python 3.11, Paketstände des Modells T5, Kedro 1.0.0) |
| `data/` | Ausgaben nach Ebenen `02_intermediate` … `08_reporting` (nicht versioniert) |
| `build/` | statische Kedro-Viz-Ansicht (`kedro viz build`, nicht versioniert) |

## Ausführen (aus `ml/kedro_pdm`)

```bash
docker build -t arburg-pdm-kedro:1.0 -f docker/Dockerfile docker
# vollständiger Lauf (≈ 1 h): Training, Test, Abgleich mit dem eingefrorenen Modell
docker run --rm -v "<Pfad zu ml>:/project" arburg-pdm-kedro:1.0 kedro run
# einzelne Pipelines
docker run --rm -v "<Pfad zu ml>:/project" arburg-pdm-kedro:1.0 kedro run --pipeline inference
docker run --rm -v "<Pfad zu ml>:/project" arburg-pdm-kedro:1.0 kedro run --pipeline explanation
# Pipeline als Diagramm im Browser (http://127.0.0.1:4141)
docker run --rm -p 127.0.0.1:4141:4141 -v "<Pfad zu ml>:/project" arburg-pdm-kedro:1.0 kedro viz run --host 0.0.0.0 --no-browser
```

Voraussetzung: Daten wie in `../data/README.md` beschrieben.

Ergebnis der Reproduzierbarkeitsprüfung: `data/08_reporting/verification_report.json`. Referenz für den Abgleich:
`../models/frozen_t5`, `../results/t5/split_t5.csv`, `../results/t5/step6/test_rows_scored.csv` (beide nicht im Repositorium) und `test_results.json`
(Ergebnisse des ursprünglichen T5-Laufs).

## Abgrenzung

- Nicht in Kedro: Erfassung (OPC-UA-Collector), Datenbanken, Backend und Oberfläche – das sind Laufzeitdienste
  (`../../api`, `../../collector`). Die Pipeline `inference` bildet die Bewertungslogik des Backends nach und prüft sie.
- Das Dashboard liest `../models/frozen_t5`; der Kedro-Modellordner `data/06_models/frozen_t5` ist inhaltlich gleich
  (siehe Abgleich), wird aber nicht automatisch übernommen.
