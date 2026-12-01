"""Synthetischen Demodatensatz erzeugen (keine Maschinendaten).

Aufruf (aus dem Ordner demo): python generate_demo_data.py
Ergebnis: data/derived/dataset_t5.parquet im Format des Projektdatensatzes (die Fensterkorrektur ändert die
synthetischen Zyklen nicht; das Training nutzt eine Kopie als dataset_t4.parquet).
"""
from pathlib import Path

from synthetic_machine import build_dataset

out = Path(__file__).parent / "data" / "derived"
out.mkdir(parents=True, exist_ok=True)
data = build_dataset()
data.to_parquet(out / "dataset_t5.parquet", index=False, compression="zstd")
print(f"{data.cycle_key.nunique()} synthetische Zyklen, {len(data)} Zeilen → {out}")
