# ARBURG PdM – Edge-AI-Zustandsüberwachung einer Spritzgießmaschine

**English summary.** Real-time condition monitoring and predictive maintenance for an ARBURG ALLROUNDER 370 A
injection moulding machine, running at the edge (PC or Raspberry Pi 5) with Docker Compose. One pipeline from the
machine to the browser:

- **Data acquisition:** an OPC UA collector reads measurement curves (10 signals per cycle), process, energy and
  status values every 25 ms, and machine messages, and writes them to InfluxDB.
- **Anomaly detection:** a FastAPI service scores every completed cycle with a recipe-corrected autoencoder
  (168 features → 103 recipe residuals → anomaly score against a threshold τ), with T²/SPE and Kernel-SHAP
  explanations per subsystem and signal.
- **Product quality:** a classifier predicts good/bad parts per cycle from phase-wise curve features; predictions are
  compared with confirmed quality labels, and bad cycles are compared with good reference cycles of the same recipe.
- **Operations:** production KPIs (availability, utilisation, quality-adjusted OEE, downtimes), energy and cost,
  preventive maintenance by cycles and operating hours, machine messages and alarms, data export.
- **Machine assistant (RAG):** questions about the machine documentation are answered from cited manual passages,
  found by hybrid search (pgvector embeddings + PostgreSQL full-text search); optional answers via an LLM.
- **Dashboard:** React + TypeScript with login and role-based access per view.
- **ML engineering:** the model is built and frozen with a reproducible Kedro pipeline.

Machine data and manufacturer documents are not published. A **demo with a simulated machine and synthetic data**
runs with one command (see "Demo ausprobieren").

![Architektur](docs/architecture.png)

## Funktionen

| Ansicht | Inhalt |
|---|---|
| Maschinenzustand | Anomaliewert je Zyklus mit Grenzwert, Zustand der Maschine, Prozesskurven im Vergleich zur gleichen Rezeptur |
| Diagnose | Zyklusliste, T²/SPE, Erklärung je Teilsystem und Signal (Kernel-SHAP) |
| Produktqualität | Qualitätsprognose je Zyklus, bestätigte Labels, Vergleich schlechter Zyklen mit guten Referenzen |
| Produktionskennzahlen | Verfügbarkeit, Auslastung, qualitätsbereinigte OEE, Stillstände |
| Vorbeugende Wartung | Wartungsaufgaben nach Zyklen und Betriebsstunden, Planung, Historie |
| Energie | Leistung, Energiebedarf, Kosten |
| Meldungen und Alarme | Maschinenmeldungen und Alarmprotokoll |
| Maschinenassistent | Fragen zur Maschinendokumentation: hybride Suche (pgvector + Volltext), Antworten mit Quellenangaben, optional über ein Sprachmodell (RAG) |
| Datenexport, Administration | Export aus InfluxDB und PostgreSQL; Benutzer und Rechte je Ansicht |

Bildschirmfotos aus der Demo (synthetische Daten):

| Maschinenzustand | Diagnose |
|---|---|
| ![Maschinenzustand](docs/maschinenzustand.png) | ![Diagnose](docs/diagnose.png) |

Produktqualität: Ausschusswahrscheinlichkeit je Zyklus (Balkenfarbe = Vergleich mit dem realen Prüfergebnis), darunter Prognose und reales Label als Farbstreifen.

![Produktqualität](docs/produktqualitaet.png)

## Ablauf je Zyklus

1. Der **Collector** liest die Maschine über OPC UA.
   - Messkurven je Zyklus (10 Signale, 0,05 s).
   - Prozess-, Energie- und Zustandswerte alle 25 ms.
   - Meldungen und Alarme.
   - Alles wird in **InfluxDB** geschrieben; der Wechsel des Zykluszählers markiert das Zyklusende.
2. Bei jedem abgeschlossenen Zyklus meldet der Collector die Zyklusnummer an den **Bewertungsdienst**.
3. Der Dienst liest nur diesen Zyklus und bewertet ihn: Phasenprüfung → 168 Merkmale → Rezepturbereinigung
   (103 Residuen) → Autoencoder → Anomaliewert > τ.
4. Im Hintergrund laufen Qualitätsprognose und Kennzahlen. Alles wird in **PostgreSQL** gespeichert.
5. Das **Dashboard** aktualisiert sich alle 10 s. Die SHAP-Erklärung wird bei Bedarf berechnet.

## Modell

- **Verfahren:** Autoencoder (64-16-64) auf rezepturbereinigten, normierten Residuen.
- **Training:** nur mit normalen Zyklen. Grenzwert τ = 0,7414, das 97,5-%-Quantil der normalen Validierungszyklen.
- **Daten:** 760 Zyklen einer Maschine mit einem Werkzeug, 176 Rezepturen. Aufteilung nach Rezeptur in Training,
  Validierung und Test mit bekannten und neuen Rezepturen.
- **Einmaliger Test** (95-%-Bootstrap-Intervalle):

| | bekannte Rezepturen | neue Rezepturen |
|---|---|---|
| Fehlalarmrate | 3,0 % [0,0; 7,0] | 17,9 % [11,4; 25,2] |
| MCC | 0,437 [0,396; 0,480] | 0,415 [0,367; 0,468] |
| ROC-AUC | 0,913 [0,888; 0,936] | 0,815 [0,783; 0,849] |

- **Grenzen:** Die Erkennungskennzahlen beruhen auf synthetischen Kurvenabweichungen. Das Modell gilt für den
  Parameterbereich der Datenerhebung. Neue Rezepturen und Änderungen des Maschinenzustands außerhalb der Rezeptur
  (z. B. Werkzeugtemperatur, Auswerfereinstellungen) erhöhen den Anomaliewert. Für einen neuen Betriebsbereich müssen
  Normalzyklen aufgenommen und das Modell neu angepasst werden.

## Maschinenassistent (RAG)

Fragen zur eigenen Maschinendokumentation (z. B. „Welche Wartungsarbeiten sind am Auswerfer erforderlich?“) werden
mit belegten Textstellen aus den Handbüchern beantwortet.

1. **Index:** Die Handbücher werden in Abschnitte zerlegt und in PostgreSQL mit **pgvector** abgelegt, je Abschnitt
   mit Einbettungsvektor (`paraphrase-multilingual-MiniLM-L12-v2`, 384 Dimensionen, lokal über fastembed/ONNX) und
   Volltextindex.
2. **Suche:** Hybrid aus semantischer Vektorsuche und PostgreSQL-Volltextsuche (`ts_rank_cd`), zusammengeführt mit
   Reciprocal Rank Fusion. Ohne Einbettungsmodell genügt die Volltextsuche (`RAG_RETRIEVAL_MODE=lexical`).
3. **Antwort:** Optional formuliert ein Sprachmodell (Groq, `GROQ_API_KEY` in `.env`) die Antwort nur aus den
   gefundenen Abschnitten. Jede Aussage trägt eine Quellenangabe; unbekannte Quellen werden verworfen, fehlende
   Angaben in der Dokumentation werden als Lücke benannt. Ohne Schlüssel zeigt der Assistent die gefundenen Textstellen.

Die Handbücher und der daraus gebaute Index sind nicht veröffentlicht (Herstellerdokumente). Eigener Index: Dump nach
`ml/data/rag/pre_pgvector.dump`; er wird beim ersten Start der Datenbank geladen. In der Demo ist kein Index enthalten.

## Struktur

| Ordner | Inhalt |
|---|---|
| `collector/` | OPC-UA-Collector (`opcua_acquisition/collector.py`); `replay.py` spielt gespeicherte Zyklen über denselben Weg ein |
| `api/` | Bewertungsdienst (FastAPI, `main.py`). `pdm_dashboard/`: Anomalieerkennung. `dashboard_api/`: Qualität, Kennzahlen, Energie, Wartung, Meldungen, Assistent, Export, Anmeldung. `final_model_candidate15/`: Zyklus- und Qualitätskette. `quality_model/`: Validierung des Qualitätsmodells |
| `frontend/` | Dashboard (React, TypeScript, Vite, nginx); Ansichten der Anomalieerkennung in `src/anomaly/` |
| `ml/` | Modell: Fachbibliothek `src/pdm`, `config.yaml`, eingefrorenes Modell `models/frozen_t5`, Trainings-Pipeline `kedro_pdm/` |
| `demo/` | Demo: synthetische Maschine, Demodatensatz, Demomodell, Trainingsskript |
| `docker/` | Startskript der Datenbank |
| `docs/` | Architektur und Bildschirmfotos |

## Demo ausprobieren (synthetische Daten)

Ohne Maschine und ohne Maschinendaten: Eine **simulierte Maschine** erzeugt laufend Zyklen und schreibt sie wie der
Collector nach InfluxDB. Ein **Demomodell**, mit derselben Pipeline auf synthetischen Daten trainiert, bewertet sie. Alle
Ansichten füllen sich nach wenigen Minuten. Das Dashboard zeigt durchgehend den Hinweis
**„Demo – synthetische Daten“**.

```bash
git clone https://github.com/kassimimohamed16-debug/Injection-Molding-Machine-arburg-Real-time-Dashboard.git
cd Injection-Molding-Machine-arburg-Real-time-Dashboard
docker compose --env-file .env.demo -f compose.yaml -f compose.demo.yaml up -d --build
```

- Oberfläche: `http://127.0.0.1:8080`, Anmeldung `admin` / `demo-admin-2026` (aus `.env.demo`).
- Die simulierte Maschine wechselt die Rezepturen, fährt zeitweise eine neue Rezeptur und baut gelegentlich
  Abweichungen ein (z. B. „Nachdruck zu gering“, „Auswerferhub verkürzt“), die als „Auffällig“ erscheinen.
- Produktqualität: eigenes Demo-Qualitätsmodell auf synthetischen Zyklen. Die simulierte Maschine meldet zu jedem Zyklus
  ein simuliertes Prüfergebnis (Regel `true_quality` in `demo/synthetic_machine.py`, 3 % zufällige Fehlprüfungen),
  damit Prognose und „echtes“ Label verglichen werden können. Die Diagnose zeigt die Kurven eines schlechten Zyklus
  gegen gute Zyklen derselben Rezeptur. Neu trainierbar mit `demo/train_demo_quality_model.py`.
- Synthetische Daten: `demo/synthetic_machine.py` (Kurvenformen aus Einstellwerten, Streuung und Messrauschen,
  keine Ableitung aus realen Daten). Demodatensatz: `demo/data`. Demomodell: `demo/models`, neu trainierbar mit
  `bash demo/train_demo_model.sh`.
- Die Werte der Demo sagen nichts über das Modell an der realen Maschine aus; dessen Ergebnisse stehen unter „Modell“.

## Starten an einer Maschine

Voraussetzung: Docker mit Compose.

```bash
cp .env.example .env              # Platzhalter ersetzen
docker compose up -d --build      # Dashboard, Bewertungsdienst, InfluxDB, PostgreSQL
docker compose --profile live up -d   # zusätzlich: Erfassung an der Maschine
```

- Oberfläche: `http://127.0.0.1:8080` (im Netz mit `PDM_BIND_ADDRESS=0.0.0.0`).
- Anmeldung mit `PDM_ADMIN_USERNAME` / `PDM_ADMIN_PASSWORD` aus `.env`.
- Die Anomalieerkennung braucht die Modelldaten aus `ml/data` und `ml/models` (siehe `ml/data/README.md`).
  Ohne sie meldet der Dienst „Modell wird geladen“; die übrigen Ansichten funktionieren.
- **Test ohne Maschine** (mit den Daten aus `ml/data`): gespeicherte Zyklen über den Weg des Collectors einspielen.
  ```bash
  mkdir -p replay && echo "historical:300" > replay/keys.txt
  docker compose --profile replay run --rm replay --keys /out/keys.txt --out /out/replay.json --source expert
  ```
- **Raspberry Pi 5:** Images für ARM bauen, z. B. `docker buildx build --platform linux/arm64 …`. Dieselbe
  `compose.yaml` startet die Dienste.

## Trainings-Pipeline

Die Modellentwicklung ist als Kedro-Projekt reproduzierbar: Aufteilung, Merkmale, Rezepturbereinigung, Modellsuche,
Einfrieren, Test und Abgleich mit dem eingefrorenen Modell. Anleitung: [`ml/kedro_pdm/README.md`](ml/kedro_pdm/README.md).

## Technik

Python 3.11, scikit-learn, SHAP, tsfresh, Kedro, FastAPI, PostgreSQL (pgvector), fastembed, Groq (LLM), InfluxDB 2, OPC UA, React +
TypeScript, nginx, Docker Compose, Raspberry Pi 5.

## Nicht veröffentlicht

- Maschinendaten und daraus abgeleitete Daten je Zyklus. Ablage für einen eigenen Lauf: `ml/data/README.md`.
- Herstellerdokumente (Wartungsanleitungen, Handbücher) und der daraus gebaute Suchindex.
- Das Qualitätsmodell der realen Maschine. Ablage für einen eigenen Lauf:
  `api/final_model_candidate15/frozen_artifacts/product_quality_model.joblib`. Ohne die Datei meldet die
  Qualitätsprognose „nicht bewertet“; alle anderen Funktionen laufen. Die Demo nutzt ihr eigenes Modell aus `demo/models`.
- Zugangsdaten und Netzwerkadressen. Vorlage: `.env.example`.
