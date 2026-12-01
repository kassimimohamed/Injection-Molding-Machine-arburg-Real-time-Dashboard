# Bewertungsdienst: Anomalieerkennung (Modell T5) und Betriebsdienste in einem FastAPI-Prozess.
# Modell T5 (Bibliothek src/pdm, config.yaml, eingefrorenes Modell, Daten) wird zur Laufzeit aus ../ml unter /project
# schreibgeschützt eingebunden (eine Quelle für Dienst und Training, siehe compose.yaml).
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DEFAULT_TIMEOUT=300 \
    PYTHONPATH=/project/src:/app \
    FASTEMBED_CACHE_PATH=/opt/fastembed_cache

WORKDIR /app
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# Einbettungsmodell des Maschinenassistenten beim Bau laden (kein Download im Betrieb)
RUN python -c "from fastembed import TextEmbedding; list(TextEmbedding(model_name='sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2', cache_dir='/opt/fastembed_cache').query_embed(['machine documentation']))"

COPY main.py /app/main.py
COPY pdm_dashboard /app/pdm_dashboard
COPY dashboard_api /app/dashboard_api
COPY rag_machine_docs /app/rag_machine_docs
COPY final_model_candidate15 /app/final_model_candidate15
COPY quality_model /app/quality_model
RUN mkdir -p /app/final_model_candidate15/artifacts/step_01_extraction /app/final_model_candidate15/artifacts/step_02_preparation \
             /app/final_model_candidate15/artifacts/step_03_features /app/final_model_candidate15/artifacts/step_04_scoring \
             /app/final_model_candidate15/artifacts/step_05_postgresql

EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
