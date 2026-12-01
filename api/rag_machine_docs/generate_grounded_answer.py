"""Generate a citation-grounded answer using the Groq API."""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import requests
from pathlib import Path

try:
    from .build_grounded_context import build_context
except ImportError:
    from build_grounded_context import build_context


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "answers"

DEFAULT_MODEL = "openai/gpt-oss-120b"
DEFAULT_GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"


def groq_generate(
    url: str,
    api_key: str,
    model: str,
    prompt: str,
    timeout: int,
    max_completion_tokens: int = 900,
) -> str:
    """Call Groq Chat Completions API and return generated text."""

    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is not available."
        )

    response = requests.post(
        url,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            "temperature": 0.1,
            "max_completion_tokens": max_completion_tokens,
        },
        timeout=timeout,
    )

    if not response.ok:
        raise ConnectionError(
            f"Groq API returned HTTP "
            f"{response.status_code}: {response.text}"
        )

    result = response.json()

    answer = str(
        result["choices"][0]["message"]["content"]
    ).strip()

    if not answer:
        raise ValueError(
            "Groq returned an empty response."
        )

    return answer

def normalize_citations(answer: str) -> str:
    """
    Normalize common citation formats.

    Examples:
        (S1)          -> [S1]
        (S1, S2)      -> [S1] [S2]
        [S1, S2, S3]  -> [S1] [S2] [S3]
    """

    def replace_group(match: re.Match) -> str:
        content = match.group(1)

        citations = re.findall(
            r"S\d+",
            content,
            flags=re.IGNORECASE,
        )

        if not citations:
            return match.group(0)

        return " ".join(
            f"[{citation.upper()}]"
            for citation in citations
        )

    answer = re.sub(
        r"\(\s*((?:S\d+\s*[,;]?\s*)+)\)",
        replace_group,
        answer,
        flags=re.IGNORECASE,
    )

    answer = re.sub(
        r"\[\s*((?:S\d+\s*[,;]\s*)+S\d+)\s*\]",
        replace_group,
        answer,
        flags=re.IGNORECASE,
    )

    return answer


def main() -> None:

    parser = argparse.ArgumentParser(
        description=(
            "Generate a documentation-grounded answer "
            "using retrieved machine-manual evidence "
            "and the Groq API."
        )
    )

    parser.add_argument(
        "--question",
        default=(
            "Welche Wartungsarbeiten sind am "
            "Auswerfer erforderlich?"
        ),
    )

    parser.add_argument(
        "--model",
        default=os.getenv(
            "GROQ_MODEL",
            DEFAULT_MODEL,
        ),
    )

    parser.add_argument(
        "--groq-url",
        default=os.getenv(
            "GROQ_URL",
            DEFAULT_GROQ_URL,
        ),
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

    parser.add_argument(
        "--timeout",
        type=int,
        default=60,
    )

    args = parser.parse_args()

    if not str(args.question).strip():
        raise ValueError(
            "--question must not be empty."
        )

    if args.timeout <= 0:
        raise ValueError(
            "--timeout must be greater than 0."
        )

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is not available in this Python process."
        )

    # ------------------------------------------------------------------
    # Build documentation evidence
    # ------------------------------------------------------------------

    package = build_context(
        question=args.question,
        top_k=args.top_k,
        minimum_similarity=args.minimum_similarity,
    )

    # ------------------------------------------------------------------
    # No sufficient retrieval evidence
    # ------------------------------------------------------------------

    generation_seconds = 0.0

    if not package["retrieval_sufficient"]:

        answer = "NOT DOCUMENTED"
        status = "insufficient_evidence"
        used_citations = []

    # ------------------------------------------------------------------
    # Generate grounded answer
    # ------------------------------------------------------------------

    else:

        prompt = f"""
Du bist ein technischer Assistent fuer eine ARBURG Spritzgiessmaschine.

AUFGABE:

Beantworte die konkrete Frage ausschliesslich anhand der bereitgestellten
ARBURG-Dokumentation.

{package['instruction']}

VERBINDLICHE REGELN:

1. Verwende ausschliesslich Informationen aus den bereitgestellten Quellen.

2. Unterscheide streng zwischen:

DOCUMENTED:
Die Quelle beschreibt die konkrete Aussage oder den konkreten Zusammenhang,
nach dem gefragt wurde.

RELATED ONLY:
Die Quelle enthaelt thematisch verwandte Informationen, dokumentiert aber
nicht den konkreten Zusammenhang aus der Frage.

NOT DOCUMENTED:
Die bereitgestellten Quellen enthalten keine ausreichende Information,
um die konkrete Frage zu beantworten.

3. Eine thematisch verwandte Wartungsmassnahme darf NICHT automatisch als
Diagnose-, Pruef- oder Abhilfemassnahme fuer eine Stoerung dargestellt werden.

4. Eine Wartungsmassnahme, Inspektionsmassnahme oder Komponente darf nur dann
als Reaktion auf eine bestimmte Stoerung genannt werden, wenn die Quelle
diesen Zusammenhang selbst dokumentiert.

5. Eine statistische Abweichung ist keine nachgewiesene physische
Fehlerursache.

6. Ein Feature-Beitrag beschreibt ausschliesslich einen Treiber des
Modell-Scores. Er beweist keine physische Ursache.

7. Erfinde keine:
- Fehlerursachen
- Diagnosemassnahmen
- Wartungsmassnahmen
- Inspektionsmassnahmen
- Grenzwerte
- Wartungsintervalle
- Sicherheitsanweisungen
- Ursache-Wirkungs-Beziehungen

8. Jede technische Aussage muss unmittelbar durch mindestens eine Quelle
[S1], [S2], [S3] usw. belegt sein.

9. Die zitierte Quelle muss genau die jeweilige Aussage stuetzen.

10. Wenn Quellen lediglich verwandte Informationen enthalten, darfst du diese
als RELATED ONLY beschreiben. Du darfst daraus keine Diagnoseempfehlung
ableiten.

11. Wenn die konkrete Frage durch keine Quelle beantwortet wird und keine
direkt dokumentierte Antwort vorhanden ist, antworte exakt:

NOT DOCUMENTED

12. Fasse nur Informationen zusammen, die die konkrete Frage direkt
beantworten. Fuege keine allgemeinen Wartungsinformationen hinzu.

13. Bevor du antwortest, pruefe fuer jede Aussage:
"Steht dieser konkrete Zusammenhang wirklich in der zitierten Quelle?"
Wenn nein, darf die Aussage nicht als dokumentierte Empfehlung erscheinen.

FRAGE:

{package['question']}

QUELLEN:

{package['context']}

ANTWORT AUF DEUTSCH:
""".strip()

        start_generation = time.perf_counter()

        answer = groq_generate(
            url=args.groq_url,
            api_key=api_key,
            model=args.model,
            prompt=prompt,
            timeout=args.timeout,
        )

        generation_seconds = (
            time.perf_counter() - start_generation
        )

        # --------------------------------------------------------------
        # Normalize citation formatting
        # --------------------------------------------------------------

        answer = normalize_citations(answer)

        # --------------------------------------------------------------
        # Special case: NOT DOCUMENTED
        # --------------------------------------------------------------

        if answer.strip().upper() == "NOT DOCUMENTED":

            answer = "NOT DOCUMENTED"
            status = "not_documented"
            used_citations = []

        else:

            # ----------------------------------------------------------
            # Validate citation IDs
            # ----------------------------------------------------------

            allowed_citations = {
                item["citation_id"]
                for item in package["evidence"]
            }

            used_citations = sorted(
                set(
                    re.findall(
                        r"\[(S\d+)\]",
                        answer,
                        flags=re.IGNORECASE,
                    )
                )
            )

            used_citations = [
                citation.upper()
                for citation in used_citations
            ]

            unknown_citations = sorted(
                set(used_citations)
                - allowed_citations
            )

            if unknown_citations:
                raise ValueError(
                    "The LLM produced unknown citations: "
                    + ", ".join(unknown_citations)
                )

            # ----------------------------------------------------------
            # Require citations for documentation-based answers
            # ----------------------------------------------------------

            if not used_citations:
                status = "answer_missing_citations"
            else:
                status = "answered"

    # ------------------------------------------------------------------
    # Store answer package
    # ------------------------------------------------------------------

    result = {
        "question": package["question"],
        "status": status,
        "model": args.model,
        "provider": "groq",
        "retrieval_sufficient": package[
            "retrieval_sufficient"
        ],
        "minimum_similarity": package[
            "minimum_similarity"
        ],
        "best_similarity": package[
            "best_similarity"
        ],
        "generation_seconds": round(
            generation_seconds,
            3,
        ),
        "used_citations": used_citations,
        "answer": answer,
        "evidence": package["evidence"],
    }

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        OUTPUT_DIR
        / "latest_answer.json"
    )

    output_path.write_text(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # ------------------------------------------------------------------
    # Console output
    # ------------------------------------------------------------------

    print("RAG GROUNDED ANSWER")

    print(
        f"Provider : Groq"
    )

    print(
        f"Model    : {args.model}"
    )

    print(
        f"Status   : {status}"
    )

    print(
        f"LLM time : {generation_seconds:.2f} s"
    )

    print(
        "Citations: "
        + (
            ", ".join(used_citations)
            if used_citations
            else "none"
        )
    )

    print(
        f"\nAnswer:\n{answer}"
    )

    print(
        f"\nSaved    : {output_path}"
    )


if __name__ == "__main__":
    main()
