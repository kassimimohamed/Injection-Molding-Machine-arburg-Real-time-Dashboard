"""Build a citation-ready evidence package from the machine manual index."""

from __future__ import annotations

import argparse
import json
import os
import time
from functools import lru_cache
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import psycopg
from fastembed import TextEmbedding
from pgvector.psycopg import register_vector

try:
    from .test_retrieval import (
        MODEL,
        EMBEDDING_DIMENSION,
        database_url,
        retrieve,
    )
except ImportError:
    from test_retrieval import (
        MODEL,
        EMBEDDING_DIMENSION,
        database_url,
        retrieve,
    )


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "grounded_context"

DEFAULT_QUESTION = (
    "Welche Wartungsarbeiten sind am Auswerfer erforderlich?"
)


@lru_cache(maxsize=1)
def _query_embedder() -> TextEmbedding:
    """Load the multilingual embedding model once per API process."""
    cache_dir = os.getenv("FASTEMBED_CACHE_PATH", "/opt/fastembed_cache")
    return TextEmbedding(model_name=MODEL, cache_dir=cache_dir)


def warm_query_embedder() -> dict:
    """Initialize the cached model and ONNX session during API startup."""
    cache_dir = Path(os.getenv("FASTEMBED_CACHE_PATH", "/opt/fastembed_cache"))
    files_before = sum(1 for path in cache_dir.rglob("*") if path.is_file()) if cache_dir.exists() else 0
    started = time.perf_counter()
    vectors = list(_query_embedder().query_embed(["ARBURG machine documentation"]))
    elapsed = time.perf_counter() - started
    files_after = sum(1 for path in cache_dir.rglob("*") if path.is_file()) if cache_dir.exists() else 0
    return {
        "elapsed_seconds": elapsed,
        "cache_dir": str(cache_dir),
        "cache_available_before": files_before > 0,
        "download_detected": files_after > files_before,
        "vector_count": len(vectors),
    }


def build_context(
    question: str,
    top_k: int = 5,
    minimum_similarity: float = 0.45,
) -> dict:
    """
    Retrieve documentation evidence and build a citation-ready context.

    Only evidence meeting the configured semantic similarity threshold
    is retained for grounded answer generation.
    """

    # ------------------------------------------------------------------
    # Validate input
    # ------------------------------------------------------------------

    question = str(question).strip()

    if not question:
        raise ValueError(
            "Question must not be empty."
        )

    if not 1 <= top_k <= 10:
        raise ValueError(
            "top_k must be between 1 and 10."
        )

    if not 0.0 <= minimum_similarity <= 1.0:
        raise ValueError(
            "minimum_similarity must be between 0 and 1."
        )

    # ------------------------------------------------------------------
    # Embed question using exactly the same model as the index.
    # ------------------------------------------------------------------

    embedder = _query_embedder()

    vectors = list(
        embedder.query_embed(
            [question]
        )
    )

    if len(vectors) != 1:
        raise ValueError(
            "Embedding model did not return exactly one "
            "query embedding."
        )

    query_vector = np.asarray(
        vectors[0],
        dtype=np.float32,
    )

    if query_vector.shape != (
        EMBEDDING_DIMENSION,
    ):
        raise ValueError(
            "Query embedding must have shape "
            f"({EMBEDDING_DIMENSION},), "
            f"received {query_vector.shape}."
        )

    # ------------------------------------------------------------------
    # Retrieve more candidates than ultimately required.
    #
    # This allows duplicate pages and low-similarity results to be
    # removed while still retaining up to top_k useful references.
    # ------------------------------------------------------------------

    candidate_limit = min(
        max(top_k * 3, 10),
        50,
    )

    with psycopg.connect(
        database_url(),
        connect_timeout=10,
    ) as connection:

        register_vector(
            connection
        )

        matches = retrieve(
            connection=connection,
            question=question,
            query_vector=query_vector,
            limit=candidate_limit,
        )

    # ------------------------------------------------------------------
    # Filter and deduplicate evidence
    # ------------------------------------------------------------------

    evidence = []
    seen_pages = set()

    for match in matches:

        similarity = float(
            match["similarity"]
        )

        # Do not expose weak semantic matches to the answer generator.
        if similarity < minimum_similarity:
            continue

        reference = (
            match["filename"],
            int(match["page"]),
        )

        # Keep at most one chunk from the same document page.
        if reference in seen_pages:
            continue

        seen_pages.add(
            reference
        )

        evidence.append(
            {
                "citation_id": (
                    f"S{len(evidence) + 1}"
                ),
                "chunk_id": match["chunk_id"],
                "document": match["filename"],
                "page": int(
                    match["page"]
                ),
                "page_chunk_index": int(
                    match["page_chunk_index"]
                ),
                "similarity": round(
                    similarity,
                    4,
                ),
                "hybrid_score": round(
                    float(
                        match["hybrid_score"]
                    ),
                    6,
                ),
                "text": " ".join(
                    str(
                        match["content"]
                    ).split()
                ),
            }
        )

        if len(evidence) >= top_k:
            break

    # ------------------------------------------------------------------
    # Determine retrieval quality
    # ------------------------------------------------------------------

    best_similarity = max(
        (
            item["similarity"]
            for item in evidence
        ),
        default=0.0,
    )

    sufficient = bool(evidence)

    # ------------------------------------------------------------------
    # Build grounded context
    # ------------------------------------------------------------------

    if sufficient:

        context = "\n\n".join(
            (
                f"[{item['citation_id']}] "
                f"{item['document']}, "
                f"Seite {item['page']}\n"
                f"{item['text']}"
            )
            for item in evidence
        )

        instruction = (
            "Beantworte die Frage ausschliesslich anhand "
            "der bereitgestellten Quellen. "
            "Belege jede technische Aussage unmittelbar "
            "mit [S1], [S2] usw. "
            "Erfinde keine technische Ursache, "
            "Wartungsmassnahme, Inspektionsaufgabe, Grenze "
            "oder Sicherheitsanweisung. "
            "Wenn die Quellen eine Aussage nicht ausreichend "
            "stuetzen, schreibe NOT DOCUMENTED."
        )

    else:

        context = ""

        instruction = (
            "Keine technische Antwort erzeugen. "
            "Die gefundene Dokumentation erreicht die "
            "erforderliche Evidenzschwelle nicht. "
            "Ergebnis: NOT DOCUMENTED."
        )

    # ------------------------------------------------------------------
    # Citation-ready package
    # ------------------------------------------------------------------

    return {
        "created_at_utc": (
            datetime.now(
                timezone.utc
            ).isoformat()
        ),
        "question": question,
        "embedding_model": MODEL,
        "retrieval_sufficient": sufficient,
        "best_similarity": best_similarity,
        "minimum_similarity": minimum_similarity,
        "references_retained": len(evidence),
        "instruction": instruction,
        "context": context,
        "evidence": evidence,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build citation-ready documentation evidence "
            "for grounded machine-manual answering."
        )
    )

    parser.add_argument(
        "--question",
        default=DEFAULT_QUESTION,
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--minimum-similarity",
        type=float,
        default=0.45,
    )

    args = parser.parse_args()

    if not 1 <= args.top_k <= 10:
        raise ValueError(
            "--top-k must be between 1 and 10."
        )

    if not 0.0 <= args.minimum_similarity <= 1.0:
        raise ValueError(
            "--minimum-similarity must be between 0 and 1."
        )

    # ------------------------------------------------------------------
    # Build package
    # ------------------------------------------------------------------

    package = build_context(
        question=args.question,
        top_k=args.top_k,
        minimum_similarity=args.minimum_similarity,
    )

    # ------------------------------------------------------------------
    # Persist latest context for manual inspection.
    # ------------------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        OUTPUT_DIR
        / "latest_context.json"
    )

    output_path.write_text(
        json.dumps(
            package,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # ------------------------------------------------------------------
    # Console report
    # ------------------------------------------------------------------

    print(
        "RAG GROUNDED CONTEXT"
    )

    print(
        f"Question             : "
        f"{package['question']}"
    )

    print(
        f"Evidence sufficient  : "
        f"{package['retrieval_sufficient']}"
    )

    print(
        f"Minimum similarity   : "
        f"{package['minimum_similarity']:.3f}"
    )

    print(
        f"Best similarity      : "
        f"{package['best_similarity']:.3f}"
    )

    print(
        f"References retained  : "
        f"{len(package['evidence'])}"
    )

    for item in package[
        "evidence"
    ]:

        print(
            f"  [{item['citation_id']}] "
            f"{item['document']}, "
            f"page {item['page']} "
            f"- similarity "
            f"{item['similarity']:.3f}"
        )

    if not package[
        "retrieval_sufficient"
    ]:
        print(
            "Result               : "
            "NOT DOCUMENTED"
        )

    print(
        f"Context package      : "
        f"{output_path}"
    )


if __name__ == "__main__":
    main()
