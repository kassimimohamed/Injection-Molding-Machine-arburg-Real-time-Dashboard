# Collector-Image (OPC UA → InfluxDB, meldet abgeschlossene Zyklen an den Bewertungsdienst)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt
COPY opcua_acquisition /app/opcua_acquisition

CMD ["python", "-m", "opcua_acquisition.collector"]
