# Daten (nicht im Repositorium)

Maschinendaten werden nicht veröffentlicht. Für einen eigenen Lauf die Dateien so ablegen (alles unter `ml/data/` steht
in `.gitignore`, ebenso die Modelldateien mit Daten je Zyklus):

| Ablage | Inhalt | benötigt für |
|---|---|---|
| `ml/data/derived/dataset_t5.parquet` | Zyklen des Modells T5 (siehe unten) | Bewertungsdienst, Backfill, Training |
| `ml/data/raw/final_anomaly_raw_cycles_all.parquet` | Rohzyklen | Training (Kriterium K8) |
| `ml/models/frozen_t5/residuals_training.parquet`, `validation_scores.npz`, `validation_rows.csv` | Teil des eingefrorenen Modells (Hintergrund für SHAP, Vergleichspunkte T²/SPE) | Bewertungsdienst |
| `ml/data/product_quality/` | Referenzzyklen der Produktqualität (`artifacts/step_00_data/historical_quality_model_rows.parquet`, `artifacts/step_02_training/cycle_quality_recipe_links.parquet`, `data/quality_labels_cycle_level.tsv`) | Diagnose schlechter Zyklen in „Produktqualität“ |
| `ml/data/rag/pre_pgvector.dump` | Suchindex der eigenen Maschinendokumentation | Maschinenassistent |

Die SHA-256-Werte in `ml/models/frozen_t5/frozen_objects.csv` werden beim Start des Bewertungsdienstes geprüft.

# Eingangsdaten des Modells T5

Die Maschinendaten werden nicht veröffentlicht (`data/raw/` und `data/derived/` stehen in `.gitignore`). Für einen Lauf
die Dateien an die unten genannten Orte legen und die SHA-256-Werte prüfen. Das Modell T5 liest
`data/derived/dataset_t5.parquet` (`config.yaml`, `paths.raw_data`); die Kedro-Pipeline erzeugt diese Datei aus
`data/derived/dataset_t4.parquet` neu, Kriterium K8 nutzt `data/raw/final_anomaly_raw_cycles_all.parquet`.

## Datei des T3-Laufs

| Datei | Zeilen | Zyklen | SHA-256 |
|---|---|---|---|
| `final_anomaly_raw_cycles_all.parquet` | 392 372 | 787 | `a42b23d603b1fbd1f6f4cb41d04442aac7e62f73dab38a722c0947844267174b` |

Eine Zeile je Abtastwert (Raster 0,05 s, ≤ 501 Werte je Zyklus). Aufnahmeperioden: historical (597 Zyklen),
prospective (168), live_pipeline (22). Der Stand enthält bereits die Korrekturen des Einstellwerts
Einspritzvolumenstrom (101 Zyklen, Versuchsplan) und die Vereinheitlichung von 35 Zyklen mit einem Rezepturwechsel
innerhalb des Zyklus (je eine Rezeptur); beide erfolgten vor T3.

## Spalten

| Gruppe | Spalten |
|---|---|
| Kennung, Zeit | `cycle_key` (z. B. `historical:121`), `id`, `timestamp` (UTC-markiert; historisch/prospektiv = Maschinenortszeit), `time_s` (ab Zyklusbeginn), `sample_index` |
| Labels (nur Auswertung) | `source_group`, `known_anomaly` (Düse verstopft), `actual_quality_label` |
| Messgrafik (hochfrequent) | `einspritzdruck_ist_bar`, `schneckenvolumen_ist_cm3`, `auswerferweg_ist_mm`, `einspritzstrom_ist_cm3_per_s`, `werkzeuggeschwindigkeit_ist_mm_per_s`, `auswerfergeschwindigkeit_ist_mm_per_s`, `werkzeugkraft_ist_kn`, `werkzeugweg_ist_mm`, `druckmesssystem_3_ist_bar`, `temperaturmesssystem_5_ist_degc` |
| Prozessgrößen | `influx_zykluszeit_istwert_s`, `influx_dosierzeit_s`, `influx_oeltemperatur_degc`, `influx_temperaturen_heizzone_5_degc`, `influx_spannung_v`, `influx_werkzeugsicherungszeit_s`, `influx_betriebsart_maschine` |
| Einstellwerte (Rezeptur) | `heizzone_5_setpoint_cycle` (210/235/260 °C), `influx_nachdruckhoehe_1_bar`, `influx_nachdruckhoehe_2_bar` (= Stufe 1, nicht Teil der Rezeptur), `influx_nachdruckzeit_s`, `influx_restkuehlzeit_s`, `influx_einspritzstrom_2_cm3_per_s` |

Eine Rezeptur ist das Tupel der Zyklusmediane der fünf Einstellwerte (ohne `influx_nachdruckhoehe_2_bar`).

## Datei des T4-Laufs (abgeleitet)

`data/derived/dataset_t4.parquet` (379 514 Zeilen, 760 Zyklen, SHA-256 `2a7b3ae77359430711993a0d4e0bde5bf44b8ec9d75252273be84d5a6756f612`):
T3-Rohdatensatz ohne die 17 Zyklen „Düse verstopft“, Einstellwerte nach der Labelkorrektur
korrigiert (47 umgelabelt, 10 entfernt; Protokoll nicht im Repositorium); erzeugt im Lauf T4 (Skripte nicht im Repositorium).
Kurven und Prozessgrößen unverändert.

## Datei des T5-Laufs (abgeleitet, Eingang des Modells)

`data/derived/dataset_t5.parquet` (380 760 Zeilen, 760 Zyklen, je 501 Werte, SHA-256
`8abf3a2ab79f8a0c4d4acd07615a80874a3f8590e42406bf8e1ab5e58fee565d`): T4-Datensatz mit korrigierten
Aufzeichnungsfenstern (`pdm.window`; 70 Zyklen ab Beginn des Folgezyklus eingefroren, 6 auf 25 s aufgefüllt);
erzeugt mit dem Kedro-Knoten `correct_recording_windows`.
