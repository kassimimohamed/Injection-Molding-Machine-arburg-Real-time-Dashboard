"""Test hybrid semantic/lexical retrieval from the machine-document pgvector index."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg
from dotenv import load_dotenv
from fastembed import TextEmbedding
from pgvector.psycopg import register_vector


ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent

FASTEMBED_CACHE = ROOT / ".fastembed_cache"
FASTEMBED_CACHE.mkdir(
    parents=True,
    exist_ok=True,
)

OUTPUT_DIR = ROOT / "retrieval_review"

MODEL = (
    "sentence-transformers/"
    "paraphrase-multilingual-MiniLM-L12-v2"
)

EMBEDDING_DIMENSION = 384


GERMAN_QUERY_STOPWORDS = {
    "aber",
    "alle",
    "am",
    "an",
    "auf",
    "aus",
    "bei",
    "das",
    "dem",
    "den",
    "der",
    "die",
    "ein",
    "eine",
    "einer",
    "einem",
    "einen",
    "erforderlich",
    "für",
    "ist",
    "mit",
    "oder",
    "sind",
    "und",
    "vor",
    "was",
    "welche",
    "welcher",
    "welches",
    "werden",
    "wie",
    "wird",
    "zu",
    "zum",
    "zur",
}


DEFAULT_QUESTIONS = [
    (
        "Welche Sicherheitsmaßnahmen sind vor "
        "Wartungsarbeiten an der Maschine erforderlich?"
    ),
    (
        "Wie wird ein Werkzeug sicher eingebaut "
        "und ausgerichtet?"
    ),
    (
        "Welche Wartungsarbeiten sind am "
        "Auswerfer erforderlich?"
    ),
    (
        "Was ist bei Störungen oder Druckproblemen "
        "im Hydrauliksystem zu prüfen?"
    ),
    (
        "Wie werden Schmierung und "
        "Schmierintervalle kontrolliert?"
    ),
]


def database_url() -> str:
    """Load PostgreSQL connection information."""

    load_dotenv(PROJECT_ROOT / ".env")

    value = os.getenv("DATABASE_URL")

    if not value:
        raise ValueError(
            "DATABASE_URL is missing from the project .env file."
        )

    return value


def lexical_query(question: str) -> str:
    """
    Build a PostgreSQL German full-text OR query.

    Unicode word extraction is used so German characters such as
    ä, ö, ü and ß are preserved.
    """

    terms = [
        term
        for term in re.findall(
            r"[^\W_]+|\d+",
            question.lower(),
            flags=re.UNICODE,
        )
        if (
            len(term) >= 4
            and term not in GERMAN_QUERY_STOPWORDS
        )
    ]

    unique_terms = list(
        dict.fromkeys(terms)
    )

    return (
        " | ".join(unique_terms)
        if unique_terms
        else "maschine"
    )


def retrieve(
    connection,
    question: str,
    query_vector: np.ndarray,
    limit: int,
) -> list[dict]:
    """
    Retrieve chunks using hybrid semantic + lexical ranking.

    Semantic and lexical candidate lists are combined using reciprocal
    rank fusion. Only active documents and chunks created with the same
    embedding model as the query are considered.
    """

    if query_vector.shape != (EMBEDDING_DIMENSION,):
        raise ValueError(
            "Query embedding must have shape "
            f"({EMBEDDING_DIMENSION},), "
            f"received {query_vector.shape}."
        )

    candidate_limit = max(
        30,
        limit * 6,
    )

    lexical_terms = lexical_query(
        question
    )

    with connection.cursor() as cursor:

        cursor.execute(
            """
            WITH query AS (
                SELECT
                    %s::vector AS embedding,
                    to_tsquery('german', %s) AS terms
            ),

            semantic AS (
                SELECT
                    c.chunk_id,
                    row_number() OVER (
                        ORDER BY
                            c.embedding <=> q.embedding
                    ) AS rank
                FROM rag_chunks c
                JOIN rag_documents d
                    ON d.document_id = c.document_id
                CROSS JOIN query q
                WHERE
                    d.active = true
                    AND c.embedding_model = %s
                ORDER BY
                    c.embedding <=> q.embedding
                LIMIT %s
            ),

            lexical AS (
                SELECT
                    c.chunk_id,
                    row_number() OVER (
                        ORDER BY
                            ts_rank_cd(
                                c.search_vector,
                                q.terms
                            ) DESC
                    ) AS rank
                FROM rag_chunks c
                JOIN rag_documents d
                    ON d.document_id = c.document_id
                CROSS JOIN query q
                WHERE
                    d.active = true
                    AND c.embedding_model = %s
                    AND c.search_vector @@ q.terms
                ORDER BY
                    ts_rank_cd(
                        c.search_vector,
                        q.terms
                    ) DESC
                LIMIT %s
            ),

            combined AS (
                SELECT
                    chunk_id,
                    SUM(score) AS hybrid_score
                FROM (
                    SELECT
                        chunk_id,
                        1.0 / (60 + rank) AS score
                    FROM semantic

                    UNION ALL

                    SELECT
                        chunk_id,
                        1.0 / (60 + rank) AS score
                    FROM lexical
                ) ranked
                GROUP BY chunk_id
            )

            SELECT
                c.chunk_id,
                c.filename,
                c.page,
                c.page_chunk_index,
                c.content,
                1 - (
                    c.embedding <=> q.embedding
                ) AS similarity,
                c.metadata,
                combined.hybrid_score
            FROM combined
            JOIN rag_chunks c
                USING(chunk_id)
            CROSS JOIN query q
            ORDER BY
                combined.hybrid_score DESC,
                c.embedding <=> q.embedding
            LIMIT %s
            """,
            (
                query_vector,
                lexical_terms,
                MODEL,
                candidate_limit,
                MODEL,
                candidate_limit,
                limit,
            ),
        )

        columns = [
            column.name
            for column in cursor.description
        ]

        return [
            dict(zip(columns, row))
            for row in cursor.fetchall()
        ]


def validate_index(
    connection,
) -> None:
    """
    Confirm that an active index exists for the configured model.
    """

    with connection.cursor() as cursor:

        cursor.execute(
            """
            SELECT
                COUNT(*)
            FROM rag_chunks c
            JOIN rag_documents d
                ON d.document_id = c.document_id
            WHERE
                d.active = true
                AND c.embedding_model = %s
            """,
            (MODEL,),
        )

        count = int(
            cursor.fetchone()[0]
        )

    if count == 0:
        raise ValueError(
            "No active RAG chunks were found for embedding model: "
            f"{MODEL}. Run Step 3 with the same model first."
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Test hybrid semantic and lexical retrieval "
            "from the machine-document index."
        )
    )

    parser.add_argument(
        "--query",
        action="append",
        help=(
            "Question to test. Repeat --query "
            "for multiple questions."
        ),
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
    )

    args = parser.parse_args()

    if (
        args.top_k < 1
        or args.top_k > 20
    ):
        raise ValueError(
            "--top-k must be between 1 and 20."
        )

    questions = (
        args.query
        if args.query
        else DEFAULT_QUESTIONS
    )

    # ------------------------------------------------------------------
    # Create query embeddings
    # ------------------------------------------------------------------

    embedder = TextEmbedding(
        model_name=MODEL,
        cache_dir=str(FASTEMBED_CACHE),
    )

    query_vectors = list(
        embedder.query_embed(
            questions
        )
    )

    if len(query_vectors) != len(questions):
        raise ValueError(
            "Embedding model returned an unexpected "
            "number of query vectors."
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    rows: list[dict] = []

    # ------------------------------------------------------------------
    # Retrieve test results
    # ------------------------------------------------------------------

    with psycopg.connect(
        database_url(),
        connect_timeout=10,
    ) as connection:

        register_vector(
            connection
        )

        validate_index(
            connection
        )

        for question, vector in zip(
            questions,
            query_vectors,
        ):

            query_vector = np.asarray(
                vector,
                dtype=np.float32,
            )

            matches = retrieve(
                connection=connection,
                question=question,
                query_vector=query_vector,
                limit=args.top_k,
            )

            for rank, match in enumerate(
                matches,
                start=1,
            ):
                rows.append(
                    {
                        "question": question,
                        "rank": rank,
                        "similarity": float(
                            match["similarity"]
                        ),
                        "hybrid_score": float(
                            match["hybrid_score"]
                        ),
                        "filename": match[
                            "filename"
                        ],
                        "page": int(
                            match["page"]
                        ),
                        "page_chunk_index": int(
                            match[
                                "page_chunk_index"
                            ]
                        ),
                        "chunk_id": match[
                            "chunk_id"
                        ],
                        "text": match[
                            "content"
                        ],
                        "metadata": json.dumps(
                            match["metadata"],
                            ensure_ascii=False,
                        ),
                    }
                )

    # ------------------------------------------------------------------
    # Detailed CSV
    # ------------------------------------------------------------------

    result_columns = [
        "question",
        "rank",
        "similarity",
        "hybrid_score",
        "filename",
        "page",
        "page_chunk_index",
        "chunk_id",
        "text",
        "metadata",
    ]

    result = pd.DataFrame(
        rows,
        columns=result_columns,
    )

    result.to_csv(
        OUTPUT_DIR
        / "semantic_retrieval_results.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # ------------------------------------------------------------------
    # Question-level summary
    # ------------------------------------------------------------------

    summary_rows = []

    for question in questions:

        subset = result.loc[
            result["question"].eq(
                question
            )
        ]

        if subset.empty:
            summary_rows.append(
                {
                    "question": question,
                    "results": 0,
                    "top_similarity": None,
                    "mean_top_k_similarity": None,
                    "pages": "",
                }
            )

            continue

        summary_rows.append(
            {
                "question": question,
                "results": len(subset),
                "top_similarity": float(
                    subset[
                        "similarity"
                    ].max()
                ),
                "mean_top_k_similarity": float(
                    subset[
                        "similarity"
                    ].mean()
                ),
                "pages": ", ".join(
                    str(page)
                    for page in subset[
                        "page"
                    ]
                ),
            }
        )

    summary = pd.DataFrame(
        summary_rows
    )

    summary.to_csv(
        OUTPUT_DIR
        / "semantic_retrieval_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # ------------------------------------------------------------------
    # Console report
    # ------------------------------------------------------------------

    print(
        "RAG HYBRID RETRIEVAL TEST"
    )

    print(
        f"Questions tested : "
        f"{len(questions)}"
    )

    print(
        f"Results/question : "
        f"{args.top_k}"
    )

    print(
        f"Embedding model  : "
        f"{MODEL}"
    )

    for question in questions:

        subset = (
            result.loc[
                result["question"].eq(
                    question
                )
            ]
            .sort_values("rank")
        )

        print(
            f"\nQuestion: {question}"
        )

        if subset.empty:
            print(
                "Result   : no matching chunks"
            )
            continue

        pages = ", ".join(
            str(page)
            for page in subset[
                "page"
            ]
        )

        best = subset.iloc[0]

        print(
            f"Pages    : {pages}"
        )

        print(
            "Best     : "
            f"{best.filename}, "
            f"page {best.page}, "
            f"similarity "
            f"{best.similarity:.3f}"
        )

        preview = " ".join(
            str(best.text).split()
        )[:180]

        encoding = (
            sys.stdout.encoding
            or "utf-8"
        )

        preview = (
            preview
            .encode(
                encoding,
                errors="replace",
            )
            .decode(
                encoding,
                errors="replace",
            )
        )

        print(
            f"Preview  : {preview}"
        )

    print(
        f"\nReview output: "
        f"{OUTPUT_DIR}"
    )


if __name__ == "__main__":
    main()