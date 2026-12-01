# Trainings-Pipeline (Kedro): Python 3.11 mit den Paketständen des Modells T5 (requirements.txt) und Kedro.
# Bau (aus ml/kedro_pdm): docker build -t arburg-pdm-kedro:1.0 -f docker/Dockerfile docker
FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1
COPY constraints.txt requirements.txt /tmp/
RUN pip install --no-cache-dir -r /tmp/constraints.txt && pip install --no-cache-dir -c /tmp/constraints.txt -r /tmp/requirements.txt
ENV PYTHONPATH=/project/src:/project/kedro_pdm/src \
    KEDRO_DISABLE_TELEMETRY=true \
    DO_NOT_TRACK=1
WORKDIR /project/kedro_pdm
