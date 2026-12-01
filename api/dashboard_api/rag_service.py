"""Grounded machine-manual question answering for the dashboard API."""

from __future__ import annotations

import os
import re
import json
import time

import numpy as np
import psycopg
import requests
from pgvector.psycopg import register_vector

from rag_machine_docs.build_grounded_context import _query_embedder
from rag_machine_docs.generate_grounded_answer import (
    groq_generate,
    normalize_citations,
)
from rag_machine_docs.test_retrieval import EMBEDDING_DIMENSION, MODEL


IDENTIFIER_PATTERN = re.compile(
    r"(?<![\w])(?:ns\s*=\s*\d+\s*;\s*i\s*=\s*\d+|[fx]\d{3,})(?![\w])",
    flags=re.IGNORECASE,
)


def _technical_identifiers(question: str) -> list[str]:
    """Return unique technical identifiers without changing their content."""
    return list(dict.fromkeys(match.group(0).replace(" ", "") for match in IDENTIFIER_PATTERN.finditer(question)))


def _identifier_position(text: str, identifier: str) -> int:
    """Find an identifier without confusing f3113 with f31130."""
    suffix = r"(?!\d)" if re.fullmatch(r"[fx]\d+", identifier, flags=re.IGNORECASE) else r"(?![\w])"
    match = re.search(r"(?<![\w])" + re.escape(identifier) + suffix, text, flags=re.IGNORECASE)
    return match.start() if match else -1


def _looks_like_contents_page(content: str) -> bool:
    """Conservatively identify navigation-heavy contents/index chunks."""
    text = " ".join(str(content).lower().split())
    explicit = any(
        marker in text
        for marker in ("table of contents", "list of contents", "inhaltsverzeichnis", "stichwortverzeichnis")
    )
    numbered_entries = len(re.findall(r"\b\d+(?:\.\d+){1,3}\s+[^.]{3,80}\s+\d{1,4}\b", text))
    return explicit or numbered_entries >= 5


def _candidate_score(
    item: dict,
    concept_terms: list[str],
    has_substantive: bool,
    discovery_mode: bool = False,
) -> float:
    """Score one pooled retrieval candidate without changing source content."""
    content_lower = item["text"].lower()
    unique_concepts = set(concept_terms)
    coverage = sum(1 for term in unique_concepts if term in content_lower)
    coverage_ratio = coverage / max(1, len(unique_concepts))
    rrf = sum(1.0 / (60 + rank) for rank in item["ranks"].values())
    exact_boost = 10.0 * len(item["exact_identifiers"])
    toc_penalty = (
        0.4
        if not discovery_mode and has_substantive and _looks_like_contents_page(item["text"])
        else 0.0
    )
    return (
        exact_boost
        + rrf
        + 0.10 * item["lexical_score"]
        + 0.90 * item["semantic_similarity"]
        + 0.35 * coverage_ratio
        - toc_penalty
    )


def _deduplicate_pages(items: list[dict], limit: int) -> list[dict]:
    """Keep the highest-ranked chunk from each document page."""
    retained = []
    seen_pages = set()
    for item in items:
        page_key = (item["document"], item["page"])
        if page_key in seen_pages:
            continue
        seen_pages.add(page_key)
        retained.append(item)
        if len(retained) >= limit:
            break
    return retained


def _content_tokens(text: str) -> set[str]:
    return {
        token for token in re.findall(r"\w+", str(text).lower(), flags=re.UNICODE)
        if len(token) >= 5
    }


def _fallback_answer_shape(question: str) -> str:
    """Infer only the logical breadth when planner output is unavailable."""
    broad_request = re.search(
        r"\b(all|every|complete|global|overall|overview|checklist|list|points|steps|"
        r"alle|jeden|sämtliche|saemtliche|vollständig|vollstaendig|global|gesamt|"
        r"übersicht|uebersicht|checkliste|liste|punkte|schritte)\b",
        str(question),
        flags=re.IGNORECASE,
    )
    return "open_scope" if broad_request else "bounded"


def _select_diverse_pages(items: list[dict], limit: int, enabled: bool) -> list[dict]:
    """Prefer complementary high-quality pages for explanatory questions."""
    page_unique = _deduplicate_pages(items, len(items))
    if not enabled or len(page_unique) <= limit:
        return page_unique[:limit]

    selected = []
    remaining = list(page_unique)
    while remaining and len(selected) < limit:
        if not selected:
            chosen = remaining[0]
        else:
            def diverse_score(item: dict) -> float:
                if item["exact_identifiers"]:
                    return item["retrieval_score"]
                tokens = _content_tokens(item["text"])
                overlap = max(
                    len(tokens & _content_tokens(existing["text"]))
                    / max(1, len(tokens | _content_tokens(existing["text"])))
                    for existing in selected
                )
                return item["retrieval_score"] - 0.12 * overlap

            chosen = max(remaining, key=diverse_score)
        selected.append(chosen)
        remaining.remove(chosen)
    return selected


def _is_explicit_documentation_gap(answer: str) -> bool:
    """Recognize a clear refusal to invent an unsupported machine fact."""
    normalized = " ".join(str(answer).lower().split())
    gap_terms = (
        "nicht in der verfügbaren arburg-dokumentation dokumentiert",
        "in der verfügbaren arburg-dokumentation nicht dokumentiert",
        "in den verfügbaren arburg-unterlagen nicht dokumentiert",
        "aus den verfügbaren arburg-quellen nicht hervorgeht",
        "documented limit is unavailable",
    )
    return any(term in normalized for term in gap_terms)


def _requests_engineering_interpretation(question: str) -> bool:
    """Limit interpretation to questions that explicitly request diagnosis."""
    normalized = " ".join(str(question).lower().split())
    markers = (
        "why ", "warum ", "could ", "könnte ", "koennte ", "cause",
        "ursache", "diagnos", "related to", "zusammenhäng", "check first",
        "prüfen", "pruefen", "investigat", "fluctuat", "schwank",
    )
    return any(marker in normalized for marker in markers)


def _remove_unrequested_interpretation(answer: str) -> str:
    """Keep factual answers factual even if the LLM appends speculation."""
    section = re.search(
        r"(?im)^\s*(?:\*\*)?(?:\d+\.\s*)?(?:engineering interpretation|general engineering context)\s*:?(?:\*\*)?.*$",
        answer,
    )
    return answer[:section.start()].rstrip() if section else answer.strip()


def _expand_retrieval_intent(question: str, plan_retrieval: bool = False) -> dict:
    """Resolve one question/history block into structured technical intent."""
    original = str(question).strip()
    identifiers = _technical_identifiers(original)
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return {
            "original_query": original,
            "standalone_intent": original,
            "semantic_query": original,
            "lexical_concepts": [],
            "identifiers": identifiers,
            "answer_shape": _fallback_answer_shape(original),
        }

    planning_instructions = """
- requested answer type and the evidence categories needed to answer it
- resolved user intent and the practical reasoning goal
- facts already supplied by the technician and important facts still unknown
- relationships that must be established between documented facts
- variables, values, intervals, or alternatives that must be compared
- response language inferred from the technician's current question
- question complexity: simple, direct_procedure, troubleshooting,
  multi_evidence, or comparative_diagnostic
- logical answer shape: bounded or open_scope
- up to five focused, complementary retrieval queries when one query cannot
  cover the required evidence; use one query for simple factual questions

For broad maintenance and troubleshooting requests, plan queries around the
different evidence needed to answer, rather than searching only for the
user's exact number or symptom phrase. Preserve distinct interval bases such
as machine hours, pump hours, automatic-operation hours, cycles, and calendar
time. For symptoms, cover relevant measurement, component, maintenance, and
documented inspection/procedure evidence without assuming a root cause.

Classify answer_shape from the logical shape of the requested answer. Use
bounded for a single fact, definition, exact value/identifier, bounded
comparison, or procedure whose scope is already known. Use open_scope for a
broad list, checklist, overview, or set of items whose complete scope must be
discovered from the documentation. For open_scope, do not invent a complete
category list from outside knowledge; the corpus must reveal the scope.
""" if plan_retrieval else ""
    planning_schema = """
  "requested_answer_type": "...",
  "resolved_user_intent": "...",
  "reasoning_goal": "...",
  "known_facts": ["..."],
  "unknown_facts": ["..."],
  "required_relationships": ["..."],
  "comparison_variables": ["..."],
  "response_language": "language name",
  "required_evidence_categories": ["..."],
  "complexity": "simple|direct_procedure|troubleshooting|multi_evidence|comparative_diagnostic",
  "answer_shape": "bounded|open_scope",
  "retrieval_queries": ["compact focused technical query"],
""" if plan_retrieval else ""

    prompt = f"""
Resolve the technician request below into technical retrieval intent for an
industrial injection-moulding machine manual. Understand the intended process
or symptom rather than merely translating individual words.

Use recent conversation included in the request only when needed to resolve
references such as "it", "that parameter", "this pressure", or "what should I
check first?". A newly named component replaces the previous component.

Infer where relevant:
- user intent
- machine subsystem
- process
- symptom
- likely German and English manual terminology and technical synonyms
- exact identifiers, codes, NodeIDs, numbers and units
- likely measurement/parameter terminology
- inspection or maintenance concepts when checks are requested
{planning_instructions}

Resolve workshop descriptions to the underlying injection-moulding process,
not to a generic literal machine component. For example, a screw taking
longer to prepare material refers to the dosing/plasticizing process and may
require manual terminology such as Dosieren, Dosierzeit, Plastifizieren,
Plastifizierschnecke, screw speed and back pressure/Staudruck. Treat this as
an intent-resolution example, not as a fixed synonym dictionary or a required
answer. Keep every concept list concise and retrieval-specific.

Preserve every exact identifier verbatim. Produce a compact semantic_query as
one natural technical description, not a large keyword list. It may contain
both German and English terminology when that clarifies the intent.

Return valid JSON only with this shape:
{{
  "standalone_intent": "resolved standalone technician request",
  "user_intent": "definition|diagnosis|maintenance|inspection|function|other",
  "subsystem": ["..."],
  "process": ["..."],
  "symptom": ["..."],
  "manual_terms_de": ["..."],
  "manual_terms_en": ["..."],
  "measurement_terms": ["..."],
  "inspection_terms": ["..."],
{planning_schema}
  "exact_identifiers": ["..."],
  "semantic_query": "compact resolved technical intent"
}}

Technician request and bounded history:
{original}
""".strip()
    try:
        expansion = groq_generate(
            url=os.getenv("GROQ_URL", "https://api.groq.com/openai/v1/chat/completions"),
            api_key=api_key,
            model=os.getenv("GROQ_QUERY_MODEL", "groq/compound-mini"),
            prompt=prompt,
            timeout=20,
            max_completion_tokens=350 if plan_retrieval else 160,
        )
    except (ConnectionError, ValueError, requests.RequestException):
        expansion = ""

    try:
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", expansion.strip(), flags=re.IGNORECASE)
        parsed = json.loads(cleaned)
    except (json.JSONDecodeError, TypeError, AttributeError):
        parsed = {}

    list_fields = (
        "subsystem", "process", "symptom", "manual_terms_de",
        "manual_terms_en", "measurement_terms", "inspection_terms",
    )
    lexical_concepts = []
    for field in list_fields:
        values = parsed.get(field, [])
        if isinstance(values, list):
            lexical_concepts.extend(str(value).strip() for value in values if str(value).strip())

    # The expansion model may recognize intent, but it must never invent an
    # identifier. Only identifier-shaped literals from the original request
    # are eligible for exact-match boosting.
    preserved_identifiers = identifiers
    standalone = str(parsed.get("standalone_intent") or original).strip()
    semantic = str(parsed.get("semantic_query") or standalone).strip()
    if preserved_identifiers:
        missing = [identifier for identifier in preserved_identifiers if identifier.lower() not in semantic.lower()]
        if missing:
            semantic = f"{semantic}; exact identifiers: {', '.join(missing)}"

    return {
        "original_query": original,
        "standalone_intent": standalone,
        "user_intent": str(parsed.get("user_intent") or "other"),
        "semantic_query": semantic,
        "lexical_concepts": list(dict.fromkeys(lexical_concepts)),
        "identifiers": preserved_identifiers,
        "requested_answer_type": str(parsed.get("requested_answer_type") or "technical answer"),
        "resolved_user_intent": str(parsed.get("resolved_user_intent") or standalone),
        "reasoning_goal": str(parsed.get("reasoning_goal") or "Answer the technician's request from documented evidence"),
        "known_facts": [str(value).strip() for value in parsed.get("known_facts", []) if str(value).strip()][:10],
        "unknown_facts": [str(value).strip() for value in parsed.get("unknown_facts", []) if str(value).strip()][:10],
        "required_relationships": [str(value).strip() for value in parsed.get("required_relationships", []) if str(value).strip()][:10],
        "comparison_variables": [str(value).strip() for value in parsed.get("comparison_variables", []) if str(value).strip()][:10],
        "response_language": str(parsed.get("response_language") or "the language of the current user question"),
        "required_evidence_categories": [
            str(value).strip()
            for value in parsed.get("required_evidence_categories", [])
            if str(value).strip()
        ][:10],
        "complexity": str(parsed.get("complexity") or "simple"),
        "answer_shape": (
            str(parsed.get("answer_shape"))
            if str(parsed.get("answer_shape")) in {"bounded", "open_scope"}
            else _fallback_answer_shape(original)
        ),
        "retrieval_queries": [
            str(value).strip()
            for value in parsed.get("retrieval_queries", [])
            if str(value).strip()
        ][:5],
    }


def _expand_retrieval_query(question: str) -> str:
    """Compatibility view containing original query and resolved concepts."""
    intent = _expand_retrieval_intent(question)
    parts = [intent["original_query"], intent["standalone_intent"], *intent["lexical_concepts"]]
    return "\n".join(dict.fromkeys(part for part in parts if part))


def _ollama_generate(prompt: str) -> tuple[str, str]:
    url = os.getenv("OLLAMA_URL", "http://host.docker.internal:11434").rstrip("/")
    model = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
    try:
        response = requests.post(
            f"{url}/api/generate",
            json={"model": model, "prompt": prompt, "stream": False},
            timeout=240,
        )
        response.raise_for_status()
    except requests.RequestException as error:
        raise ConnectionError(f"Ollama request failed: {error}") from error
    answer = str(response.json().get("response", "")).strip()
    if not answer:
        raise ConnectionError("Ollama returned an empty answer.")
    return answer, model


def _build_offline_lexical_context(
    question: str,
    top_k: int,
) -> dict:
    """
    Retrieve cited manual passages from PostgreSQL using lexical search.

    This mode does not require loading the embedding model.
    """

    database_url = os.getenv("DATABASE_URL")

    if not database_url:
        raise ValueError(
            "DATABASE_URL is not configured."
        )

    stopwords = {
        "this",
        "that",
        "with",
        "from",
        "machine",
        "cycle",
        "score",
        "model",
        "context",
        "user",
        "message",
        "which",
        "should",
        "perform",
        "first",
        "normal",
        "statistical",
        "without",
        "physical",
        "evidence",
        "after",
    }

    terms = [
        term
        for term in re.findall(r"\w+", question.lower(), flags=re.UNICODE)
        if len(term) >= 4 and term not in stopwords
    ]

    # The indexed manuals contain both German and English documents. Add the
    # German technical equivalents that users commonly express in English,
    # and normalize frequent spelling variants before full-text retrieval.
    technical_terms = {
        "hydraulic": ("hydraulik",),
        "hydraulics": ("hydraulik",),
        "hydrualik": ("hydraulik",),
        "maintenance": ("wartung", "wartungsarbeit"),
        "task": ("arbeit",),
        "tasks": ("arbeit",),
        "hour": ("betriebsstunde",),
        "hours": ("betriebsstunde",),
        "filter": ("filtereinsatz", "ölfilter"),
        "leak": ("dichtheit",),
        "leakage": ("dichtheit",),
        "oil": ("hydrauliköl",),
    }
    expanded_terms = []
    for term in terms:
        replacements = technical_terms.get(term)
        if replacements:
            expanded_terms.extend(replacements)
        else:
            expanded_terms.append(term)

    # Preserve order while removing duplicates.
    unique_terms = list(dict.fromkeys(expanded_terms))

    # PostgreSQL OR query for German full-text search.
    lexical_terms = (
        " | ".join(unique_terms)
        or "wartung | maschine"
    )

    query = """
        SELECT
            c.filename,
            c.page,
            c.content,
            ts_rank_cd(
                c.search_vector,
                to_tsquery('german', %s)
            ) AS rank
        FROM rag_chunks c
        JOIN rag_documents d USING(document_id)
        WHERE
            d.active
            AND c.search_vector @@ to_tsquery('german', %s)
        ORDER BY
            rank DESC,
            c.page
        LIMIT %s
    """

    with psycopg.connect(
        database_url,
        connect_timeout=10,
    ) as connection:

        with connection.cursor() as cursor:

            cursor.execute(
                query,
                (
                    lexical_terms,
                    lexical_terms,
                    top_k * 30,
                ),
            )

            rows = cursor.fetchall()

    def concept_coverage(row: tuple) -> tuple[int, float]:
        content = str(row[2]).lower()
        matched = sum(
            (4 if term.isdigit() else 1)
            for term in unique_terms
            if term in content
        )
        return matched, float(row[3] or 0.0)

    # ts_rank can favor a page that repeats one generic term. Prefer passages
    # covering more of the requested concepts, then use ts_rank as tie-breaker.
    rows.sort(key=concept_coverage, reverse=True)

    evidence = []
    seen = set()

    for filename, page, content, rank in rows:

        reference = (
            filename,
            int(page),
        )

        # Avoid several chunks from exactly the same PDF page.
        if reference in seen:
            continue

        seen.add(reference)

        evidence.append(
            {
                "citation_id": (
                    f"S{len(evidence) + 1}"
                ),
                "document": filename,
                "page": int(page),
                "similarity": round(
                    float(rank or 0.0),
                    4,
                ),
                "text": " ".join(
                    str(content).split()
                ),
            }
        )

        if len(evidence) == top_k:
            break

    context = "\n\n".join(
        (
            f"[{item['citation_id']}] "
            f"{item['document']}, "
            f"Seite {item['page']}\n"
            f"{item['text']}"
        )
        for item in evidence
    )

    return {
        "retrieval_sufficient": bool(
            evidence
        ),
        "best_similarity": max(
            (
                item["similarity"]
                for item in evidence
            ),
            default=0.0,
        ),
        "evidence": evidence,
        "context": context,
    }


def _build_hybrid_context(
    question: str,
    top_k: int,
    resolved_intent: dict | None = None,
    discovery_mode: bool = False,
) -> dict:
    """Pool exact, lexical and semantic candidates, then rank them once."""
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise ValueError("DATABASE_URL is not configured.")

    original_question = str(question).strip()
    timings = {}
    started = time.perf_counter()
    intent = resolved_intent or _expand_retrieval_intent(original_question)
    timings["intent_expansion_seconds"] = time.perf_counter() - started
    expanded_question = "\n".join(
        dict.fromkeys(
            part for part in (
                intent["original_query"], intent["standalone_intent"],
                *intent["lexical_concepts"], *intent["identifiers"],
            ) if part
        )
    )
    semantic_question = intent["semantic_query"]
    identifiers = intent["identifiers"]
    terms = list(dict.fromkeys(
        term for term in re.findall(r"\w+", expanded_question.lower(), flags=re.UNICODE)
        if len(term) >= 4
    ))
    lexical_terms = " | ".join(terms) or "maschine"
    candidate_limit = max(80, top_k * 16) if discovery_mode else max(40, top_k * 10)

    started = time.perf_counter()
    vectors = list(_query_embedder().query_embed([semantic_question]))
    timings["embedding_seconds"] = time.perf_counter() - started
    query_vector = np.asarray(vectors[0], dtype=np.float32)
    if query_vector.shape != (EMBEDDING_DIMENSION,):
        raise ValueError(
            f"Query embedding must have shape ({EMBEDDING_DIMENSION},), "
            f"received {query_vector.shape}."
        )

    candidates: dict[str, dict] = {}

    def add_rows(rows: list[tuple], method: str) -> None:
        for rank, row in enumerate(rows, start=1):
            chunk_id, filename, page, page_chunk_index, content, score = row
            item = candidates.setdefault(
                str(chunk_id),
                {
                    "chunk_id": str(chunk_id),
                    "document": filename,
                    "page": int(page),
                    "page_chunk_index": int(page_chunk_index),
                    "text": " ".join(str(content).split()),
                    "methods": set(),
                    "exact_identifiers": [],
                    "lexical_score": 0.0,
                    "semantic_similarity": 0.0,
                    "ranks": {},
                },
            )
            item["methods"].add(method)
            item["ranks"][method] = rank
            if method == "exact":
                item["exact_identifiers"] = [
                    identifier for identifier in identifiers
                    if _identifier_position(item["text"], identifier) >= 0
                ]
            elif method == "lexical":
                item["lexical_score"] = max(item["lexical_score"], float(score or 0.0))
            else:
                item["semantic_similarity"] = max(item["semantic_similarity"], float(score or 0.0))

    with psycopg.connect(database_url, connect_timeout=10) as connection:
        register_vector(connection)
        with connection.cursor() as cursor:
            started = time.perf_counter()
            if identifiers:
                clauses = " OR ".join("position(lower(%s) in lower(c.content)) > 0" for _ in identifiers)
                cursor.execute(
                    f"""
                    SELECT c.chunk_id, c.filename, c.page, c.page_chunk_index,
                           c.content, 1.0
                    FROM rag_chunks c JOIN rag_documents d USING(document_id)
                    WHERE d.active AND ({clauses})
                    ORDER BY c.filename, c.page, c.page_chunk_index
                    LIMIT %s
                    """,
                    (*identifiers, candidate_limit),
                )
                add_rows(cursor.fetchall(), "exact")
            timings["exact_retrieval_seconds"] = time.perf_counter() - started

            started = time.perf_counter()
            cursor.execute(
                """
                SELECT c.chunk_id, c.filename, c.page, c.page_chunk_index,
                       c.content,
                       ts_rank_cd(c.search_vector, to_tsquery('german', %s))
                FROM rag_chunks c JOIN rag_documents d USING(document_id)
                WHERE d.active AND c.search_vector @@ to_tsquery('german', %s)
                ORDER BY 6 DESC, c.page
                LIMIT %s
                """,
                (lexical_terms, lexical_terms, candidate_limit),
            )
            add_rows(cursor.fetchall(), "lexical")
            timings["lexical_retrieval_seconds"] = time.perf_counter() - started

            started = time.perf_counter()
            cursor.execute(
                """
                SELECT c.chunk_id, c.filename, c.page, c.page_chunk_index,
                       c.content, 1 - (c.embedding <=> %s::vector)
                FROM rag_chunks c JOIN rag_documents d USING(document_id)
                WHERE d.active AND c.embedding_model = %s
                ORDER BY c.embedding <=> %s::vector
                LIMIT %s
                """,
                (query_vector, MODEL, query_vector, candidate_limit),
            )
            add_rows(cursor.fetchall(), "semantic")
            timings["semantic_retrieval_seconds"] = time.perf_counter() - started

    started = time.perf_counter()
    concept_terms = list(dict.fromkeys(
        term for term in re.findall(r"\w+", expanded_question.lower(), flags=re.UNICODE)
        if len(term) >= 4
    ))
    has_substantive = any(not _looks_like_contents_page(item["text"]) for item in candidates.values())

    for item in candidates.values():
        item["retrieval_score"] = _candidate_score(
            item,
            concept_terms,
            has_substantive,
            discovery_mode=discovery_mode,
        )

    ranked = sorted(
        candidates.values(),
        key=lambda item: (
            item["retrieval_score"],
            item["semantic_similarity"],
            item["lexical_score"],
        ),
        reverse=True,
    )
    diversity_enabled = discovery_mode or intent.get("user_intent") in {
        "diagnosis", "inspection", "function",
    }
    evidence = []
    for item in _select_diverse_pages(ranked, top_k, diversity_enabled):
        evidence_text = item["text"]
        if item["exact_identifiers"]:
            match_position = min(
                _identifier_position(evidence_text, identifier)
                for identifier in item["exact_identifiers"]
            )
            excerpt_start = max(0, match_position - 350)
            evidence_text = evidence_text[excerpt_start:excerpt_start + 1400]

        evidence.append(
            {
                "citation_id": f"S{len(evidence) + 1}",
                "chunk_id": item["chunk_id"],
                "document": item["document"],
                "page": item["page"],
                "page_chunk_index": item["page_chunk_index"],
                "similarity": round(item["semantic_similarity"], 4),
                "retrieval_score": round(item["retrieval_score"], 6),
                "retrieval_method": "+".join(sorted(item["methods"])),
                "exact_identifiers": item["exact_identifiers"],
                "text": evidence_text,
            }
        )
    timings["ranking_diversity_seconds"] = time.perf_counter() - started
    return {
        "retrieval_sufficient": bool(evidence),
        "best_similarity": max((item["similarity"] for item in evidence), default=0.0),
        "evidence": evidence,
        "context": "\n\n".join(
            f"[{item['citation_id']}] {item['document']}, Seite {item['page']}\n{item['text']}"
            for item in evidence
        ),
        "retrieval_diagnostics": {
            "original_query": original_question,
            "expanded_query": expanded_question,
            "resolved_intent": intent,
            "semantic_query": semantic_question,
            "identifiers": identifiers,
            "exact_candidates": sum("exact" in item["methods"] for item in candidates.values()),
            "lexical_candidates": sum("lexical" in item["methods"] for item in candidates.values()),
            "semantic_candidates": sum("semantic" in item["methods"] for item in candidates.values()),
            "deduplicated_candidates": len(candidates),
            "diversity_enabled": diversity_enabled,
            "discovery_mode": discovery_mode,
            "timings": timings,
        },
    }


def _merge_planned_evidence(packages: list[dict], limit: int) -> list[dict]:
    """Merge planned-query results while retaining relevant complementary pages."""
    pooled: dict[str, dict] = {}
    for package in packages:
        for item in package["evidence"]:
            key = str(item.get("chunk_id") or f"{item['document']}:{item['page']}")
            if key not in pooled or item.get("retrieval_score", 0) > pooled[key].get("retrieval_score", 0):
                pooled[key] = dict(item)
    ranked = sorted(
        pooled.values(),
        key=lambda item: (item.get("retrieval_score", 0), item.get("similarity", 0)),
        reverse=True,
    )
    selected: list[dict] = []
    seen_pages = set()
    for item in ranked:
        page_key = (item["document"], item["page"])
        if page_key in seen_pages:
            continue
        tokens = _content_tokens(item["text"])
        if selected and any(
            len(tokens & _content_tokens(existing["text"]))
            / max(1, len(tokens | _content_tokens(existing["text"]))) > 0.82
            for existing in selected
        ):
            continue
        selected.append(item)
        seen_pages.add(page_key)
        if len(selected) >= limit:
            break
    for index, item in enumerate(selected, start=1):
        item["citation_id"] = f"S{index}"
    return selected


def _audit_evidence(
    question: str,
    resolved_intent: dict,
    evidence: list[dict],
) -> dict:
    """Filter retrieved chunks against the resolved technician intent."""
    started = time.perf_counter()
    evidence_ids = [
        str(item.get("chunk_id") or f"{item.get('document')}:{item.get('page')}")
        for item in evidence
    ]
    if not evidence:
        return {
            "audit_executed": True,
            "evidence_sufficient": False,
            "approved_chunk_ids": [],
            "rejected_chunk_ids": [],
            "missing_evidence": list(resolved_intent.get("required_evidence_categories") or []),
            "followup_queries": [],
            "coverage_map": [],
            "decisions": [],
            "audit_seconds": time.perf_counter() - started,
            "audit_failed": False,
            "fallback_used": False,
            "audit_failure": None,
        }

    prompt_evidence = [
        {
            "chunk_id": chunk_id,
            "document": item.get("document"),
            "page": item.get("page"),
            "text": str(item.get("text") or "")[:1400],
        }
        for chunk_id, item in zip(evidence_ids, evidence)
    ]
    audit_input = {
        "original_question": question,
        "resolved_user_intent": resolved_intent.get("resolved_user_intent")
        or resolved_intent.get("standalone_intent")
        or question,
        "reasoning_goal": resolved_intent.get("reasoning_goal"),
        "subsystem": resolved_intent.get("subsystem", []),
        "required_evidence_categories": resolved_intent.get("required_evidence_categories", []),
        "known_facts": resolved_intent.get("known_facts", []),
        "unknown_facts": resolved_intent.get("unknown_facts", []),
        "required_relationships": resolved_intent.get("required_relationships", []),
        "answer_shape": resolved_intent.get("answer_shape", "bounded"),
        "retrieved_evidence": prompt_evidence,
    }
    prompt = f"""
You are auditing retrieved technical-manual evidence before it reaches an
answer model. Judge every chunk against the technician's actual resolved
intent and reasoning goal. This is a relevance decision, not a summary and
not an answer to the technician.

Classify each chunk as relevant, partial, or irrelevant. Approve only chunks
that provide useful evidence for the actual question. A partial chunk may be
approved only when it materially helps establish a required fact or
relationship. Reject generic terminology overlap that concerns another
subsystem, process, task, or evidence category. Apply this rule generically;
do not favor or reject any named subsystem by default.

Return valid JSON only with exactly this structure:
{{
  "evidence_sufficient": true,
  "approved_chunk_ids": ["chunk id"],
  "rejected_chunk_ids": ["chunk id"],
  "missing_evidence": ["specific missing evidence"],
  "followup_queries": ["focused retrieval query"],
  "coverage_map": [
    {{
      "scope_item": "scope discovered from the retrieved corpus",
      "source_basis": "how the documentation reveals this scope item",
      "has_sufficient_evidence": true,
      "evidence_chunk_ids": ["chunk id"],
      "gap_description": ""
    }}
  ],
  "decisions": [
    {{"chunk_id": "chunk id", "relevance": "relevant|partial|irrelevant", "reason": "brief reason"}}
  ]
}}

Every supplied chunk_id must occur exactly once in decisions. Approved and
rejected IDs must be disjoint and may contain only supplied IDs. Do not
approve irrelevant evidence. evidence_sufficient means the approved evidence
can materially answer the resolved question, not merely that some text was
retrieved. For an open_scope request, derive coverage_map from the resolved
task and the documentation structure/topics visible in the evidence. Do not
invent a standard checklist or predefined subsystem list. For open_scope,
evidence_sufficient means that the evidence covers the task scope discovered
from the corpus. Follow-up queries must target gaps in that coverage map.
For bounded requests, coverage_map may be empty. Provide at most five missing
items and five follow-up queries.

Audit input:
{json.dumps(audit_input, ensure_ascii=False)}
""".strip()

    try:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY is not configured for evidence audit.")
        raw = groq_generate(
            url=os.getenv("GROQ_URL", "https://api.groq.com/openai/v1/chat/completions"),
            api_key=api_key,
            model=os.getenv("GROQ_QUERY_MODEL", "groq/compound-mini"),
            prompt=prompt,
            timeout=25,
            max_completion_tokens=1600,
        )
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", str(raw).strip(), flags=re.IGNORECASE)
        parsed = json.loads(cleaned)
        decisions = parsed.get("decisions")
        approved = parsed.get("approved_chunk_ids")
        rejected = parsed.get("rejected_chunk_ids")
        if not isinstance(decisions, list) or not isinstance(approved, list) or not isinstance(rejected, list):
            raise ValueError("Evidence audit response has invalid list fields.")

        supplied = set(evidence_ids)
        approved_ids = [str(value) for value in approved]
        rejected_ids = [str(value) for value in rejected]
        decision_by_id = {}
        validated_decisions = []
        for decision in decisions:
            if not isinstance(decision, dict):
                raise ValueError("Evidence audit contains an invalid decision.")
            chunk_id = str(decision.get("chunk_id") or "")
            relevance = str(decision.get("relevance") or "").lower()
            if chunk_id not in supplied or chunk_id in decision_by_id:
                raise ValueError("Evidence audit contains an unknown or duplicate chunk ID.")
            if relevance not in {"relevant", "partial", "irrelevant"}:
                raise ValueError("Evidence audit contains an invalid relevance class.")
            decision_by_id[chunk_id] = relevance
            validated_decisions.append({
                "chunk_id": chunk_id,
                "relevance": relevance,
                "reason": str(decision.get("reason") or "").strip(),
            })
        if set(decision_by_id) != supplied:
            raise ValueError("Evidence audit did not decide every supplied chunk.")
        if not set(approved_ids).issubset(supplied) or not set(rejected_ids).issubset(supplied):
            raise ValueError("Evidence audit returned an unknown approved or rejected chunk ID.")
        if set(approved_ids) & set(rejected_ids):
            raise ValueError("Evidence audit approved and rejected the same chunk.")
        if set(approved_ids) | set(rejected_ids) != supplied:
            raise ValueError("Evidence audit did not approve or reject every supplied chunk.")
        if any(decision_by_id[chunk_id] == "irrelevant" for chunk_id in approved_ids):
            raise ValueError("Evidence audit approved a chunk classified as irrelevant.")
        if any(decision_by_id[chunk_id] == "relevant" for chunk_id in rejected_ids):
            raise ValueError("Evidence audit rejected a chunk classified as relevant.")
        missing_evidence = parsed.get("missing_evidence", [])
        followup_queries = parsed.get("followup_queries", [])
        coverage_map = parsed.get("coverage_map", [])
        if (
            not isinstance(missing_evidence, list)
            or not isinstance(followup_queries, list)
            or not isinstance(coverage_map, list)
        ):
            raise ValueError("Evidence audit response has invalid follow-up fields.")
        validated_coverage = []
        for entry in coverage_map:
            if not isinstance(entry, dict):
                raise ValueError("Evidence audit contains an invalid coverage entry.")
            coverage_ids = [str(value) for value in entry.get("evidence_chunk_ids", [])]
            if not set(coverage_ids).issubset(supplied):
                raise ValueError("Evidence audit coverage references an unknown chunk ID.")
            validated_coverage.append({
                "scope_item": str(entry.get("scope_item") or "").strip(),
                "source_basis": str(entry.get("source_basis") or "").strip(),
                "has_sufficient_evidence": bool(entry.get("has_sufficient_evidence")),
                "evidence_chunk_ids": coverage_ids,
                "gap_description": str(entry.get("gap_description") or "").strip(),
            })
        if resolved_intent.get("answer_shape") == "open_scope" and not validated_coverage:
            raise ValueError("Open-scope evidence audit returned no coverage map.")

        return {
            "audit_executed": True,
            "evidence_sufficient": bool(parsed.get("evidence_sufficient")) and bool(approved_ids),
            "approved_chunk_ids": approved_ids,
            "rejected_chunk_ids": rejected_ids,
            "missing_evidence": [str(value) for value in missing_evidence][:5],
            "followup_queries": [str(value) for value in followup_queries][:5],
            "coverage_map": validated_coverage,
            "decisions": validated_decisions,
            "audit_seconds": time.perf_counter() - started,
            "audit_failed": False,
            "fallback_used": False,
            "audit_failure": None,
        }
    except Exception as error:
        return {
            "audit_executed": True,
            "evidence_sufficient": bool(evidence),
            "approved_chunk_ids": evidence_ids,
            "rejected_chunk_ids": [],
            "missing_evidence": [],
            "followup_queries": [],
            "coverage_map": [],
            "decisions": [],
            "audit_seconds": time.perf_counter() - started,
            "audit_failed": True,
            "fallback_used": True,
            "audit_failure": f"{type(error).__name__}: {error}",
        }


def answer_general_machine_question(
    question: str,
    retrieval_query: str,
    resolved_intent: dict,
    top_k: int = 5,
) -> dict:
    """Plan broad retrieval, reuse the hybrid engine, and generate one answer."""
    answer_shape = resolved_intent.get("answer_shape")
    if answer_shape not in {"bounded", "open_scope"}:
        answer_shape = _fallback_answer_shape(question)
        resolved_intent = {**resolved_intent, "answer_shape": answer_shape}
    complexity = resolved_intent.get("complexity", "simple")
    standalone = str(resolved_intent.get("standalone_intent") or retrieval_query)
    if resolved_intent.get("identifiers") and resolved_intent.get("user_intent") in {
        "definition", "function",
    }:
        complexity = "simple"
    if (
        resolved_intent.get("user_intent") == "maintenance"
        and (
            re.search(r"\b\d+(?:[.,]\d+)?\b", standalone)
            or re.search(
                r"\b(hours?|stunden?|months?|monate?|years?|jahre?|cycles?|zyklen|entire|complete|gesamt)\b",
                standalone,
                flags=re.IGNORECASE,
            )
        )
    ):
        complexity = "multi_evidence"
    budgets = {
        "simple": 5,
        "direct_procedure": 6,
        "troubleshooting": 9,
        "multi_evidence": 12,
        "comparative_diagnostic": 10,
    }
    evidence_limit = max(12, budgets.get(complexity, 8)) if answer_shape == "open_scope" else budgets.get(complexity, 8)
    planned_queries = list(resolved_intent.get("retrieval_queries") or [])
    if complexity == "multi_evidence" and len(planned_queries) < 2:
        planned_queries.extend(
            f"{standalone}; evidence category: {category}"
            for category in resolved_intent.get("required_evidence_categories", [])
        )
    if complexity == "simple":
        planned_queries = planned_queries[:1]
    planned_queries = planned_queries[:5] or [resolved_intent.get("semantic_query") or retrieval_query]

    packages = []
    started = time.perf_counter()
    first_retrieval_started = time.perf_counter()
    for planned_query in planned_queries:
        query_intent = dict(resolved_intent)
        query_intent.update({
            "original_query": planned_query,
            "standalone_intent": planned_query,
            "semantic_query": planned_query,
        })
        packages.append(
            _build_hybrid_context(
                planned_query,
                min(8 if answer_shape == "open_scope" else 5, evidence_limit),
                resolved_intent=query_intent,
                discovery_mode=answer_shape == "open_scope",
            )
        )
    first_retrieval_seconds = time.perf_counter() - first_retrieval_started
    first_evidence = _merge_planned_evidence(packages, evidence_limit)
    first_audit = _audit_evidence(
        question=question,
        resolved_intent=resolved_intent,
        evidence=first_evidence,
    )
    first_approved_ids = set(first_audit["approved_chunk_ids"])
    first_approved = [
        item for item in first_evidence
        if str(item.get("chunk_id") or f"{item.get('document')}:{item.get('page')}") in first_approved_ids
    ]

    retrieval_round_count = 1
    second_round_queries: list[str] = []
    second_packages: list[dict] = []
    second_retrieval_seconds = 0.0
    final_audit = first_audit
    evidence = first_approved
    if (
        answer_shape == "open_scope"
        and not first_audit["evidence_sufficient"]
        and first_audit["followup_queries"]
    ):
        retrieval_round_count = 2
        second_round_queries = list(dict.fromkeys(first_audit["followup_queries"]))[:5]
        second_started = time.perf_counter()
        for followup_query in second_round_queries:
            query_intent = dict(resolved_intent)
            query_intent.update({
                "original_query": followup_query,
                "standalone_intent": followup_query,
                "semantic_query": followup_query,
            })
            second_packages.append(
                _build_hybrid_context(
                    followup_query,
                    min(5, evidence_limit),
                    resolved_intent=query_intent,
                    discovery_mode=True,
                )
            )
        second_retrieval_seconds = time.perf_counter() - second_started
        combined = _merge_planned_evidence(
            [{"evidence": first_approved}, *second_packages],
            max(evidence_limit, 16),
        )
        final_audit = _audit_evidence(
            question=question,
            resolved_intent=resolved_intent,
            evidence=combined,
        )
        final_approved_ids = set(final_audit["approved_chunk_ids"])
        evidence = [
            item for item in combined
            if str(item.get("chunk_id") or f"{item.get('document')}:{item.get('page')}") in final_approved_ids
        ]

    # Open-scope answers retain documented portions after the hard two-round
    # cap even when the final coverage map still contains specific gaps.
    retrieval_sufficient = (
        bool(evidence)
        if answer_shape == "open_scope"
        else bool(evidence) and bool(final_audit["evidence_sufficient"])
    )
    package = {
        "retrieval_sufficient": retrieval_sufficient,
        "best_similarity": max((item.get("similarity", 0) for item in evidence), default=0.0),
        "evidence": evidence,
        "context": "\n\n".join(
            f"[{item['citation_id']}] {item['document']}, Seite {item['page']}\n{item['text']}"
            for item in evidence
        ),
        "retrieval_diagnostics": {
            "resolved_intent": resolved_intent,
            "complexity": complexity,
            "answer_shape": answer_shape,
            "retrieval_round_count": retrieval_round_count,
            "planned_queries": planned_queries,
            "first_round_planned_queries": planned_queries,
            "discovery_mode": answer_shape == "open_scope",
            "evidence_budget": evidence_limit,
            "selected_pages": [(item["document"], item["page"]) for item in evidence],
            "first_round_selected_evidence": [
                item.get("chunk_id") for item in first_evidence
            ],
            "first_audit": first_audit,
            "coverage_map": final_audit.get("coverage_map", []),
            "missing_evidence": final_audit.get("missing_evidence", []),
            "followup_queries": first_audit.get("followup_queries", []),
            "second_round_queries": second_round_queries,
            "second_round_selected_evidence": [
                item.get("chunk_id")
                for second_package in second_packages
                for item in second_package.get("evidence", [])
            ],
            "final_audit": final_audit,
            "final_approved_chunk_ids": final_audit.get("approved_chunk_ids", []),
            "final_rejected_chunk_ids": final_audit.get("rejected_chunk_ids", []),
            "audit_fallback_used": bool(first_audit.get("fallback_used"))
            or bool(final_audit.get("fallback_used")),
            "stage_timings": {
                "first_retrieval_seconds": first_retrieval_seconds,
                "first_audit_seconds": first_audit.get("audit_seconds", 0.0),
                "second_retrieval_seconds": second_retrieval_seconds,
                "final_audit_seconds": (
                    final_audit.get("audit_seconds", 0.0)
                    if retrieval_round_count == 2 else 0.0
                ),
            },
            "multi_query_retrieval_seconds": time.perf_counter() - started,
            "evidence_audit": final_audit,
        },
    }
    return answer_manual_question(
        question,
        top_k=evidence_limit,
        retrieval_query=retrieval_query,
        resolved_intent=resolved_intent,
        retrieval_package=package,
        general_assistant=True,
    )


def answer_manual_question(
    question: str,
    top_k: int = 5,
    retrieval_query: str | None = None,
    resolved_intent: dict | None = None,
    retrieval_package: dict | None = None,
    general_assistant: bool = False,
) -> dict:
    """
    Answer a machine-manual question using retrieved documentation only.

    question:
        Full question/context sent to the LLM.

    retrieval_query:
        Short technical query used only for document retrieval.
        If omitted, the full question is used.

    Retrieval combines exact-identifier, lexical and semantic candidates.

    Generation:
    - Groq GPT-OSS-120B

    The generated answer is accepted only when its citations
    refer to the retrieved evidence.
    """

    # Keep enough source diversity for broad manual questions while bounding
    # the amount of text sent to the LLM.
    top_k = min(top_k, 5)

    # ------------------------------------------------------------
    # Separate retrieval query from full LLM question
    # ------------------------------------------------------------

    search_question = (
        retrieval_query.strip()
        if retrieval_query and retrieval_query.strip()
        else question.strip()
    )

    print("\n[RAG] RETRIEVAL QUERY:")
    print(search_question)
    print()

    # ------------------------------------------------------------
    # Retrieve documentation
    # ------------------------------------------------------------

    package = retrieval_package or _build_hybrid_context(
        search_question, top_k, resolved_intent=resolved_intent,
    )

    # ------------------------------------------------------------
    # No sufficiently relevant documentation
    # ------------------------------------------------------------

    if not package["retrieval_sufficient"]:

        return {
            "status": "insufficient_evidence",
            "answer": "NOT DOCUMENTED",
            "evidence": package["evidence"],
            "best_similarity": package[
                "best_similarity"
            ],
            "provider": "groq",
            "retrieval_diagnostics": package.get("retrieval_diagnostics"),
        }

    # ------------------------------------------------------------
    # Documentation-grounded generation and interpretation policy
    # ------------------------------------------------------------

    prompt_context = "\n\n".join(
        f"[{item['citation_id']}] {item['document']}, Seite {item['page']}\n"
        f"{item['text'][:900]}"
        for item in package["evidence"]
    )

    general_reasoning = ""
    if general_assistant:
        intent = resolved_intent or {}
        diagnostics = package.get("retrieval_diagnostics", {})
        open_scope_guidance = ""
        if diagnostics.get("answer_shape") == "open_scope":
            remaining_gaps = diagnostics.get("missing_evidence", [])
            open_scope_guidance = f"""
Open-scope synthesis:
- Assemble the requested overview or checklist from all approved ARBURG
  sections; no single source must contain the complete answer.
- Organize the combined evidence in the format requested by the technician.
- Do not reject the entire answer merely because coverage remains incomplete.
- Answer every documented portion normally and identify only each specific
  uncovered point as not found in the available ARBURG documentation.
- Remaining coverage gaps after the maximum retrieval rounds:
  {json.dumps(remaining_gaps, ensure_ascii=False)}
""".strip()
        general_reasoning = f"""
General Machine Assistant reasoning task:
- Resolved user intent: {intent.get('resolved_user_intent') or intent.get('standalone_intent') or question}
- Reasoning goal: {intent.get('reasoning_goal') or 'Answer the technician request from documented evidence.'}
- Known facts supplied by the technician: {', '.join(intent.get('known_facts', [])) or 'none explicitly supplied'}
- Important unknown facts: {', '.join(intent.get('unknown_facts', [])) or 'none identified'}
- Relationships to establish: {', '.join(intent.get('required_relationships', [])) or 'none identified'}
- Variables or alternatives to compare: {', '.join(intent.get('comparison_variables', [])) or 'none identified'}
- Required response language: {intent.get('response_language') or 'the language of the current user question'}

Solve this reasoning task; do not merely summarize or list the retrieved
passages. Combine complementary evidence when needed. The absence of the
technician's exact wording or exact numeric value is not, by itself, evidence
that the answer is undocumented. Reason about applicability, ordering,
relationships, and comparisons only where the cited evidence supports them.
Separate a reached or passed scheduled milestone from an actually overdue
task: overdue status requires maintenance-history or documented due-status
evidence. Without that history, say only that the documented milestone has
been reached or passed; do not call the task due or overdue. Answer supported
portions and identify only the remaining unknowns.
Reply only in the required response language above. For mixed technician
language, use the dominant language of the current question unless the user
explicitly requests another language.
{open_scope_guidance}
""".strip()

    language_instruction = (
        f"Antworte ausschliesslich auf {((resolved_intent or {}).get('response_language') or 'der Sprache der aktuellen Benutzerfrage')}."
        if general_assistant else "Antworte auf Deutsch."
    )
    prompt = f"""
Du bist ein technischer Assistent fuer eine ARBURG-Maschine.
{language_instruction} Gib zuerst eine direkte, knappe Antwort und unterscheide
danach klar zwischen den folgenden Informationsarten:

1. Dokumentierte Maschineninformation
- Verwende sie nur, wenn die ARBURG-Quellen die Aussage direkt stuetzen.
- Formuliere: "Laut ARBURG-Dokumentation ... [S1]".
- Belege jede maschinenspezifische Aussage unmittelbar mit [S1], [S2] usw.
- Erfinde niemals ARBURG-Parameterbedeutungen, Alarmdefinitionen, NodeIDs,
  Grenzwerte, Wartungsintervalle, Drehmomente, Pruefverfahren oder
  Sicherheitsanweisungen.

2. Engineering interpretation
- Du darfst dokumentierte Maschinenfunktionen mit den beobachteten Daten
  verbinden, wenn dies bei einer Diagnosefrage hilfreich ist.
- Kennzeichne den Abschnitt exakt mit "Engineering interpretation:".
- Sage darin ausdruecklich: "Dies ist eine technische Interpretation und
  keine von ARBURG dokumentierte oder bestaetigte Fehlerursache."
- Modellbeitraege sind statistische Treiber des Anomaliescores, keine
  bestaetigten physischen Fehlerursachen. Sie duerfen nur die Reihenfolge der
  Untersuchung priorisieren.
- Engineering interpretation darf niemals eine fehlende ARBURG-spezifische
  Parameterbedeutung, Alarmbedeutung, Bauteilzuordnung, Grenze oder Prozedur
  ergaenzen oder erraten.

3. General engineering context
- Allgemeines technisches Wissen ist erlaubt, muss aber mit
  "General engineering context:" gekennzeichnet werden.
- Haenge keine ARBURG-Zitate an allgemeines Wissen, das nicht in den Quellen
  steht, und stelle es nie ueber dokumentierte ARBURG-Anweisungen.

Dokumentationsluecken:
- Verwende nicht allein deshalb NOT DOCUMENTED, weil die Quelle nicht den
  fertigen diagnostischen Schluss formuliert.
- Wenn eine maschinenspezifische Zahl, Bedeutung, Frist, Grenze oder Prozedur
  nicht belegt ist, sage klar: "Diese Angabe ist in der verfügbaren
  ARBURG-Dokumentation nicht dokumentiert." Erfinde keinen Wert.
- Antworte nur exakt mit NOT DOCUMENTED, wenn keine Quelle relevante
  Information liefert und auch eine klar gekennzeichnete technische
  Einordnung die Frage nicht sinnvoll beantworten kann.

Diagnose und Sicherheit:
- Trenne dokumentierte Fakten von Interpretation und allgemeinem Wissen.
- Sicherheitskritische Arbeitsschritte, Freischaltung, Druckentlastung und
  maschinenspezifische Pruefverfahren duerfen nur aus den Quellen stammen.
- Fehlt ein belegtes sicheres Verfahren, sage, dass es in den verfügbaren
  ARBURG-Unterlagen nicht dokumentiert ist.
- Nutze Anomaliescore und Modellbeitraege nur, wenn die Frage ausdruecklich
  nach dem aktuellen Zyklus, der Anomalie, einer moeglichen Ursache oder einer
  Untersuchung fragt.
- Bei einer einfachen Definitions-, Funktions-, NodeID-, Grenzwert- oder
  Wartungsfrage antworte nur mit den dokumentierten Fakten beziehungsweise
  der klaren Dokumentationsluecke. Fuege keine unaufgeforderte Diagnose oder
  spekulative Interpretation hinzu.

Gespraech:
- Nutze den bereitgestellten Verlauf der letzten Nachrichten, um Verweise wie
  "es", "dieser Parameter", "diese Komponente" oder "und die Schmierung?"
  aufzulösen.
- Vermeide defensive Wiederholungen. Antworte standardmaessig knapp, aber so
  detailliert wie die Frage es verlangt.

Frage:
{question}

{general_reasoning}

Quellen:
{prompt_context}

Antwort:
""".strip()

    # ------------------------------------------------------------
    # Configured local generation, with optional Groq selection.
    # ------------------------------------------------------------

    provider = os.getenv("RAG_LLM_PROVIDER", "groq").lower()
    if provider == "groq":
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY is not configured for the dashboard API.")
        model = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
        answer = groq_generate(
            url=os.getenv("GROQ_URL", "https://api.groq.com/openai/v1/chat/completions"),
            api_key=api_key,
            model=model,
            prompt=prompt,
            timeout=60,
        )
    else:
        provider = "ollama"
        answer, model = _ollama_generate(prompt)

    answer = normalize_citations(
        str(answer).strip()
    )

    if not _requests_engineering_interpretation(search_question):
        answer = _remove_unrequested_interpretation(answer)

    # ------------------------------------------------------------
    # Explicit NOT DOCUMENTED
    # ------------------------------------------------------------

    if (
        answer.strip().upper()
        == "NOT DOCUMENTED"
    ):

        return {
            "status": "not_documented",
            "answer": "NOT DOCUMENTED",
            "evidence": package["evidence"],
            "best_similarity": package[
                "best_similarity"
            ],
            "model": model,
            "provider": provider,
            "retrieval_diagnostics": package.get("retrieval_diagnostics"),
        }

    # ------------------------------------------------------------
    # Validate citations
    # ------------------------------------------------------------

    allowed = {
        item["citation_id"]
        for item in package["evidence"]
    }

    used = {
        citation.upper()
        for citation in re.findall(
            r"\[(S\d+)\]",
            answer,
            flags=re.IGNORECASE,
        )
    }

    unknown = sorted(
        used - allowed
    )

    if unknown:
        raise ValueError(
            "Unknown source citations: "
            + ", ".join(unknown)
        )

    # ------------------------------------------------------------
    # Do not expose uncited technical answer as grounded
    # ------------------------------------------------------------

    if not used:

        if _is_explicit_documentation_gap(answer):
            return {
                "status": "not_documented",
                "answer": answer,
                "evidence": package["evidence"],
                "best_similarity": package["best_similarity"],
                "model": model,
                "provider": provider,
                "retrieval_diagnostics": package.get("retrieval_diagnostics"),
            }

        return {
            "status": (
                "answer_missing_citations"
            ),
            "answer": (
                "NOT DOCUMENTED"
            ),
            "evidence": package["evidence"],
            "best_similarity": package[
                "best_similarity"
            ],
            "model": model,
            "provider": provider,
            "retrieval_diagnostics": package.get("retrieval_diagnostics"),
        }

    # ------------------------------------------------------------
    # Valid grounded answer
    # ------------------------------------------------------------


    return {
        "status": "answered",
        "answer": answer,
        "evidence": package["evidence"],
        "best_similarity": package[
            "best_similarity"
        ],
        "used_citations": sorted(used),
        "model": model,
        "provider": provider,
        "retrieval_diagnostics": package.get("retrieval_diagnostics"),
    }
