"""Install verified per-job PDFs from the supplied ARBURG task-sheet pack."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from pypdf import PdfReader, PdfWriter

EXPECTED_JOBS = {1, 3, 4, 5, 6, 9, 11, 14, 15, 17, 18, 19, 29, 36, 38,
                 40, 41, 44, 45, 46, 48, 49, 54, 55, 56, 92, 93, 111}
HERE = Path(__file__).resolve().parent
OUTPUT_DIR = HERE / "maintenance_documents" / "machine_01"


def install(source_pdf: Path, mapping_csv: Path) -> list[dict]:
    with mapping_csv.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    jobs = {int(row["job_number"]) for row in rows}
    if len(rows) != 28 or jobs != EXPECTED_JOBS:
        raise ValueError(f"Expected the verified 28 jobs, received {sorted(jobs)}.")

    reader = PdfReader(source_pdf)
    expected_pages = 1 + sum(1 + len(row["source_pages"].split(",")) for row in rows)
    if len(reader.pages) != expected_pages:
        raise ValueError(f"Expected {expected_pages} pack pages, received {len(reader.pages)}.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest: list[dict] = []
    page_index = 1  # Page 1 is the pack contents page.
    for row in rows:
        source_pages = [int(value.strip()) for value in row["source_pages"].split(",")]
        page_count = 1 + len(source_pages)
        filename = Path(row["task_sheet_filename"]).name
        if filename != row["task_sheet_filename"] or not filename.lower().endswith(".pdf"):
            raise ValueError(f"Unsafe task-sheet filename: {row['task_sheet_filename']!r}")

        writer = PdfWriter()
        for page in reader.pages[page_index:page_index + page_count]:
            writer.add_page(page)
        destination = OUTPUT_DIR / filename
        with destination.open("wb") as stream:
            writer.write(stream)
        page_index += page_count
        manifest.append({
            "job_number": int(row["job_number"]),
            "task": row["task"],
            "interval": row["interval"],
            "location": row["location"],
            "effect": row["effect"],
            "source_pages": source_pages,
            "instruction_document": f"maintenance_documents/machine_01/{filename}",
            "download_filename": filename,
        })

    (OUTPUT_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("source_pdf", type=Path)
    parser.add_argument("mapping_csv", type=Path)
    args = parser.parse_args()
    installed = install(args.source_pdf, args.mapping_csv)
    print(f"Installed {len(installed)} verified ARBURG task sheets in {OUTPUT_DIR}")
