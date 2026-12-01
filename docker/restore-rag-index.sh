#!/bin/sh
# Beim ersten Start der Datenbank: Suchindex der Maschinendokumentation laden, falls vorhanden (ml/data/rag/).
set -eu
if [ -f /rag-seed/pre_pgvector.dump ]; then
  pg_restore --no-owner --no-privileges --dbname="$POSTGRES_DB" /rag-seed/pre_pgvector.dump
fi
