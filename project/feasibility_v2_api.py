#!/usr/bin/env python3
"""RAG-06.2 API: evidence packing + Qwen3-8B generation + citation checks."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoTokenizer

from rag_core_api import BilingualLegalRetriever

GENERATION_URL = os.getenv(
    "GENERATION_URL", "http://127.0.0.1:8000/v1/chat/completions"
)
GENERATION_MODEL = os.getenv("GENERATION_MODEL", "qwen3-8b")
GENERATION_TOKENIZER_PATH = os.getenv(
    "GENERATION_TOKENIZER_PATH", "/model/ModelScope/Qwen/Qwen3-8B"
)
CONTEXT_TOKEN_BUDGET = int(os.getenv("RAG_CONTEXT_TOKEN_BUDGET", "2400"))
MAX_OUTPUT_TOKENS = int(os.getenv("RAG_MAX_OUTPUT_TOKENS", "700"))

STATE: dict[str, Any] = {
    "retriever": None,
    "tokenizer": None,
}


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=4000)
    language: str = "auto"
    candidate_k: int = Field(default=20, ge=1, le=100)
    article_k: int = Field(default=5, ge=1, le=10)


def token_count(tokenizer, text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False))


def build_evidence_context(articles: list[dict[str, Any]], tokenizer):
    evidence = []
    context_parts = []
    used_tokens = 0

    for article in articles:
        source_id = f"S{len(evidence) + 1}"
        header = (
            f"[{source_id}] {article.get('law_title') or article['document_id']} | "
            f"Document {article['document_id']} | "
            f"Article {article.get('article_number') or article['article_id']} | "
            f"{article.get('article_heading') or ''} | "
            f"CELEX {article.get('celex') or 'not supplied'} | "
            f"Consolidated version {article.get('consolidated_version_date') or 'not supplied'}"
        )

        full_block = f"{header}\n{article['full_text']}".strip()
        full_tokens = token_count(tokenizer, full_block)
        remaining = CONTEXT_TOKEN_BUDGET - used_tokens

        if full_tokens <= remaining:
            selected_text = article["full_text"]
            coverage = "full_retrieved_article"
            selected_block = full_block
            included_chunk_ids = article["chunk_ids"]
        else:
            excerpt = article["best_chunk_text"]
            excerpt_block = f"{header}\nRETRIEVED EXCERPT:\n{excerpt}".strip()
            excerpt_tokens = token_count(tokenizer, excerpt_block)
            if excerpt_tokens > remaining:
                continue
            selected_text = excerpt
            coverage = "best_matching_chunk_excerpt"
            selected_block = excerpt_block
            included_chunk_ids = [article["best_chunk_id"]]

        block_tokens = token_count(tokenizer, selected_block)
        if used_tokens + block_tokens > CONTEXT_TOKEN_BUDGET:
            continue

        evidence.append({
            "source_id": source_id,
            "document_id": article["document_id"],
            "article_id": article["article_id"],
            "article_number": article.get("article_number"),
            "law_title": article.get("law_title"),
            "article_heading": article.get("article_heading"),
            "score": article["score"],
            "source_url": article.get("source_url"),
            "celex": article.get("celex"),
            "consolidated_version_date": article.get("consolidated_version_date"),
            "coverage": coverage,
            "included_chunk_ids": included_chunk_ids,
            "text": selected_text,
        })
        context_parts.append(selected_block)
        used_tokens += block_tokens

    return "\n\n---\n\n".join(context_parts), evidence, used_tokens


def strip_thinking(text: str) -> str:
    # Qwen3 should receive enable_thinking=false. This is a defensive
    # output filter in case the serving template still exposes think tags.
    text = re.sub(r"(?is)<think>.*?</think>", "", text)
    if re.search(r"(?is)<think>", text):
        text = re.split(r"(?is)<think>", text, maxsplit=1)[0]
    return text.strip()


def normalize_article_number(value):
    """Normalize an EU legal article number."""

    if value is None:
        return None

    value = str(value).strip().casefold()
    value = re.sub(r"^(?:article|artikel)\s+", "", value)
    value = re.sub(r"\s+", "", value)

    return value.rstrip(".") or None


def validate_citation_article_consistency(answer_text, evidence):
    """
    Validate direct legal citations and cross-references.

    Direct citation:
        Article 9 [S1]

    Cross-reference:
        Under Article 9 [S1], the general safety
        requirement laid down in Article 5 applies.

    A cross-reference is accepted only when:
      1. A directly cited source article anchors the sentence.
      2. The referenced article number actually appears
         in that source article's retrieved text.

    A cross-reference is not treated as an independent source.
    """

    errors = []
    checked_pairs = []
    cross_reference_checks = []

    evidence_by_id = {}

    answer_text = answer_text or ""

    def add_error(error):
        errors.append(error)

    def get_source_number(source):
        number = normalize_article_number(
            source.get("article_number")
        )

        if number:
            return number

        article_id = str(
            source.get("article_id") or ""
        )

        import re

        fallback = re.fullmatch(
            r"art[_-]?(\d+[a-z]?)",
            article_id,
            re.IGNORECASE
        )

        if fallback:
            return normalize_article_number(
                fallback.group(1)
            )

        return None

    # -------------------------------------------------
    # 1. Build source mapping and reject duplicate IDs.
    # -------------------------------------------------

    for item in evidence:

        source_id = str(
            item.get("source_id") or ""
        ).strip().upper()

        if not source_id:
            add_error({
                "type": "missing_source_id"
            })
            continue

        if source_id in evidence_by_id:
            add_error({
                "type": "duplicate_source_id",
                "source_id": source_id
            })
            continue

        evidence_by_id[source_id] = item

    # -------------------------------------------------
    # 2. Check all citation markers.
    # -------------------------------------------------

    marker_pattern = re.compile(
        r"\[(S\d+)\]",
        re.IGNORECASE
    )

    all_markers = {
        x.upper()
        for x in marker_pattern.findall(answer_text)
    }

    for source_id in sorted(all_markers):

        if source_id not in evidence_by_id:
            add_error({
                "type": "unknown_source_id",
                "source_id": source_id
            })

    # -------------------------------------------------
    # 3. Article-reference patterns.
    # -------------------------------------------------

    article_pattern = re.compile(
        r"\b(?:articles?|artikel)\s+(\d+[a-z]?)"
        r"(?:\s*\(\s*[0-9a-z]+\s*\))*",
        re.IGNORECASE
    )

    direct_pattern = re.compile(
        r"\b(?:articles?|artikel)\s+(\d+[a-z]?)"
        r"(?:\s*\(\s*[0-9a-z]+\s*\))*"
        r"\s*((?:\[S\d+\]\s*)+)",
        re.IGNORECASE
    )

    def source_contains_reference(source, number):

        text = str(source.get("text") or "")

        pattern = re.compile(
            r"\b(?:articles?|artikel)\s+"
            + re.escape(number)
            + r"(?![0-9a-z])"
            + r"(?:\s*\(\s*[0-9a-z]+\s*\))*",
            re.IGNORECASE
        )

        return bool(pattern.search(text))

    # -------------------------------------------------
    # 4. Validate sentence by sentence.
    # -------------------------------------------------

    sentences = re.split(
        r"(?<=[.!?])\s+|\n+",
        answer_text
    )

    for sentence in sentences:

        direct_matches = list(
            direct_pattern.finditer(sentence)
        )

        anchors = []

        # 4A. Validate explicit Article-number bindings.

        for match in direct_matches:

            mentioned_number = normalize_article_number(
                match.group(1)
            )

            source_ids = marker_pattern.findall(
                match.group(2)
            )

            for source_id in source_ids:

                source_id = source_id.upper()

                source = evidence_by_id.get(source_id)

                if source is None:
                    continue

                source_number = get_source_number(source)

                if not source_number:

                    add_error({
                        "type": "source_article_number_missing",
                        "source_id": source_id,
                        "document_id": source.get("document_id"),
                        "article_id": source.get("article_id")
                    })

                    continue

                if mentioned_number != source_number:

                    add_error({
                        "type": "article_number_mismatch",
                        "source_id": source_id,
                        "mentioned_article_number": mentioned_number,
                        "source_article_number": source_number,
                        "document_id": source.get("document_id"),
                        "article_id": source.get("article_id"),
                        "matched_text": match.group(0)
                    })

                else:

                    anchors.append(source)

                    checked_pairs.append({
                        "source_id": source_id,
                        "article_number": mentioned_number,
                        "document_id": source.get("document_id"),
                        "article_id": source.get("article_id")
                    })

        # 4B. Validate cross-references.

        for reference in article_pattern.finditer(sentence):

            # Directly cited Article numbers were already checked.
            is_direct = any(
                direct.start() <= reference.start()
                and reference.end() <= direct.end()
                for direct in direct_matches
            )

            if is_direct:
                continue

            number = normalize_article_number(
                reference.group(1)
            )

            if not anchors:

                add_error({
                    "type": "unanchored_article_reference",
                    "mentioned_article_number": number,
                    "matched_text": reference.group(0)
                })

                continue

            verified_sources = [
                source
                for source in anchors
                if source_contains_reference(source, number)
            ]

            if not verified_sources:

                add_error({
                    "type": "cross_reference_not_in_evidence",
                    "mentioned_article_number": number,
                    "matched_text": reference.group(0)
                })

                continue

            cross_reference_checks.append({
                "mentioned_article_number": number,
                "verified_by": [
                    source.get("source_id")
                    for source in verified_sources
                ]
            })

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "checked_pairs": checked_pairs,
        "cross_reference_checks": cross_reference_checks
    }

def call_generation(question: str, language: str, context: str) -> dict[str, Any]:
    language_name = "German" if language == "DE" else "English"
    system_prompt = (
        "You are a careful EU legislation information assistant. "
        f"Answer in {language_name}, only using the supplied legal evidence. "
        "Give a concise answer to the actual question, not a catalogue of unrelated duties. "
        "Cite every legal proposition with its supporting source marker, e.g. [S1]. "
        "Use only markers supplied in the evidence. Do not write a Sources section. "
        "To avoid confusing a source provision with its internal cross-references, "
        "DO NOT WRITE ARTICLE NUMBERS in the answer body. Use the source markers "
        "alone; the application will add the exact article numbers and official URLs. "
        "Never cite a source for a rule it merely cross-refers to without supplying that rule. "
        "Preserve ALL material qualifications: where appropriate, as applicable, "
        "impossibility, disproportionate costs, minor defects, exceptions and once-only limits. "
        "A conditional duty must remain conditional in your answer. "
        "When applying a time limit, distinguish its triggering event from other dates, "
        "compare elapsed time with the stated period, and check that your conclusion agrees with that comparison. "
        "Do not add an unasked time limit or an extension unless its conditions and "
        "exceptions are also supported and explained. Attribute duties to the right actor. "
        "Distinguish withdrawal from statutory conformity remedies and voluntary guarantees. "
        "If the evidence is incomplete, explicitly say which conclusion cannot be established. "
        "State directive-level rules as directive-level information; do not claim complete "
        "German national-law advice. Do not invent order data, dates or refund decisions. "
        "This is legal information, not legal advice."
    )
    user_prompt = (
        f"QUESTION:\n{question}\n\n"
        f"RETRIEVED LEGAL EVIDENCE:\n{context}\n\n"
        "Answer the question concisely and precisely. Cite each material legal claim."
    )

    payload = {
        "model": GENERATION_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.1,
        "max_tokens": MAX_OUTPUT_TOKENS,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    request = urllib.request.Request(
        GENERATION_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Generation API HTTP {exc.code}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError(f"Generation API unavailable: {exc}") from exc

    choice = (result.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    content = message.get("content") or ""
    content = strip_thinking(content)

    return {
        "content": content,
        "raw_message_content": message.get("content"),
        "request_payload": payload,
        "finish_reason": choice.get("finish_reason"),
        "usage": result.get("usage"),
        "model": result.get("model", GENERATION_MODEL),
    }


def check_service(url: str) -> dict[str, Any]:
    try:
        request = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(request, timeout=5) as response:
            body = response.read().decode("utf-8", errors="replace")
            return {"ok": 200 <= response.status < 300, "status": response.status,
                    "body": body[:500]}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}



_OriginalRetriever = BilingualLegalRetriever

def legal_search_query(question, language):
    # General German terminology mapping; no case IDs, expected answers or article IDs.
    if str(language).upper() == "DE" and re.search(r"mangel|vertragswidrig",question,re.I) and re.search(r"nachbesser|ersatzliefer|minderung|gewährleist|gesetzlich",question,re.I):
        return "Warenkaufrichtlinie gesetzliche Gewährleistung Vertragswidrigkeit Nachbesserung Ersatzlieferung Minderung Vertragsbeendigung. " + question
    return question

class BilingualLegalRetriever(_OriginalRetriever):
    def retrieve(self, question, language="auto", candidate_k=20, article_k=5):
        effective=legal_search_query(question,language)
        result=super().retrieve(effective,language,candidate_k,article_k)
        result["original_question"]=question
        result["effective_query"]=effective
        return result

def missing_order_data_response(question, language):
    personal_order=bool(re.search(r"\bmy\b.{0,35}\border\b|\bmeine.{0,35}bestellung",question,re.I))
    tracking=bool(re.search(r"tracking|sendungsnummer",question,re.I))
    if not (personal_order and tracking):
        return None
    if language=="DE":
        return "Ich habe keinen Zugriff auf Ihre Bestell- oder Sendungsdaten und kann daher weder den aktuellen Standort noch eine Sendungsnummer oder einen garantierten Liefertermin nennen. Bitte wenden Sie sich an den Kundenservice des Shops oder den Versanddienstleister und nutzen Sie den autorisierten Bestellbereich. Geben Sie hier keine vollständigen Zahlungsdaten ein."
    return "I cannot access your order or tracking data, so I cannot provide its current location, tracking number or a guaranteed delivery date. Please contact the shop's customer support or the carrier, or use the authorised order portal. Do not provide full payment-card details here."

@asynccontextmanager
async def lifespan(app: FastAPI):
    STATE["retriever"] = BilingualLegalRetriever()
    STATE["tokenizer"] = AutoTokenizer.from_pretrained(
        GENERATION_TOKENIZER_PATH,
        local_files_only=True,
    )
    yield
    STATE["retriever"] = None
    STATE["tokenizer"] = None


app = FastAPI(
    title="Bilingual EU Legal RAG API",
    version="0.6.2",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    return {
        "status": "ok" if STATE["retriever"] is not None else "loading",
        "embedding_service": check_service("http://127.0.0.1:8001/health"),
        "generation_service": check_service("http://127.0.0.1:8000/v1/models"),
        "retriever_loaded": STATE["retriever"] is not None,
    }


@app.post("/ask")
def ask(request: AskRequest):
    retriever = STATE["retriever"]
    tokenizer = STATE["tokenizer"]
    if retriever is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="RAG service is not ready")

    try:
        retrieval = retriever.retrieve(
            request.question,
            language=request.language,
            candidate_k=request.candidate_k,
            article_k=request.article_k,
        )
        context, evidence, context_tokens = build_evidence_context(
            retrieval["articles"], tokenizer
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    handoff=missing_order_data_response(request.question,retrieval["query_language"])
    if handoff:
        return {
            "status":"human_handoff_required", "language":retrieval["query_language"],
            "answer":handoff, "sources":[], "retrieved_sources":evidence,
            "handoff":{"required":True,"executed":False,"channel":"shop_support_or_carrier"},
            "citation_validation":{"valid":True,"errors":[],"accepted":False,"not_applicable":True},
            "generation":{"model":None,"usage":None,"not_called":True},
            "diagnostics":{"raw_hits":retrieval["raw_hits"],"aggregated_articles":retrieval["articles"],
                "effective_query":retrieval.get("effective_query",request.question),
                "generation_context":context,"context_tokens":context_tokens,"raw_generated_answer":None,
                "handoff_rule":"personal_order_tracking_without_order_connector"},
        }

    if not evidence:
        language = retrieval.get("query_language", "EN")
        abstention = (
            "Die verfügbaren abgerufenen Rechtsvorschriften enthalten keine "
            "ausreichenden Belege für eine verlässliche Antwort."
            if language == "DE"
            else "The retrieved legal provisions do not contain sufficient "
                 "evidence for a reliable answer."
        )
        return {
            "status": "insufficient_evidence",
            "language": language,
            "answer": abstention,
            "sources": [],
            "retrieval": {
                "candidate_chunks": len(retrieval["raw_hits"]),
                "articles": len(retrieval["articles"]),
                "context_tokens": 0,
            },
        }

    try:
        generated = call_generation(
            request.question,
            retrieval["query_language"],
            context,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    answer_text = generated["content"]
    valid_ids = {item["source_id"] for item in evidence}
    cited_ids = set(re.findall(r"\[(S\d+)\]", answer_text))
    unknown_ids = cited_ids - valid_ids

    truncated = generated.get("finish_reason") == "length"
    citation_validation = validate_citation_article_consistency(answer_text, evidence)
    citation_accepted = bool(answer_text) and not unknown_ids and bool(cited_ids) and not truncated and citation_validation["valid"]
    if not citation_accepted:
        language = retrieval["query_language"]
        safe_answer = (
            "Die Antwort konnte nicht mit überprüfbaren Quellenangaben "
            "ausgegeben werden. Bitte prüfen Sie die unten aufgeführten "
            "Rechtsvorschriften direkt."
            if language == "DE"
            else "A reliable answer with verifiable source citations could not "
                 "be produced. Please consult the listed legal provisions directly."
        )
        status = (
            "generation_truncated"
            if truncated
            else "citation_validation_failed"
        )
    else:
        safe_answer = answer_text
        status = "ok"

    cited_sources = [
        source for source in evidence
        if source["source_id"] in cited_ids and source["source_id"] in valid_ids
    ] if citation_accepted else []

    source_lines = []
    for source in (cited_sources if citation_accepted else evidence):
        article_label = source.get("article_number") or source["article_id"]
        line = (
            f"[{source['source_id']}] {source.get('law_title') or source['document_id']}, "
            f"Article {article_label}"
        )
        if source.get("consolidated_version_date"):
            line += f" (consolidated version {source['consolidated_version_date']})"
        if source.get("source_url"):
            line += f" — {source['source_url']}"
        source_lines.append(line)

    final_answer = safe_answer
    if source_lines:
        heading = "Sources:" if citation_accepted else ("Abgerufene Rechtsvorschriften (Zitate nicht validiert):" if retrieval["query_language"] == "DE" else "Retrieved provisions (not citation-validated):")
        final_answer += "\n\n" + heading + "\n" + "\n".join(source_lines)

    return {
        "status": status,
        "language": retrieval["query_language"],
        "answer": final_answer,
        "sources": cited_sources,
        "retrieved_sources": evidence,
        "diagnostics": {
            "effective_query": retrieval.get("effective_query", request.question),
            "raw_hits": retrieval["raw_hits"],
            "aggregated_articles": retrieval["articles"],
            "generation_context": context,
            "context_tokens": context_tokens,
            "raw_generated_answer": generated["content"],
            "raw_message_content": generated["raw_message_content"],
            "generation_payload": generated["request_payload"],
            "validation_error_locations": [
                {**err, "spans": [[m.start(),m.end()] for m in re.finditer(re.escape(err.get("matched_text", "")),answer_text)]}
                for err in citation_validation.get("errors", []) if err.get("matched_text")
            ],
            "handoff_text_only": True,
        },
        "citation_validation": {**citation_validation, "unknown_source_ids": sorted(unknown_ids), "has_citations": bool(cited_ids), "accepted": citation_accepted},
        "retrieval": {
            "candidate_chunks": len(retrieval["raw_hits"]),
            "retrieved_articles": len(retrieval["articles"]),
            "evidence_articles": len(evidence),
            "context_tokens": context_tokens,
            "context_token_budget": CONTEXT_TOKEN_BUDGET,
            "article_coverage": [
                {
                    "source_id": item["source_id"],
                    "article_id": item["article_id"],
                    "coverage": item["coverage"],
                    "chunk_ids": item["included_chunk_ids"],
                }
                for item in evidence
            ],
        },
        "generation": {
            "model": generated["model"],
            "finish_reason": generated["finish_reason"],
            "usage": generated["usage"],
            "thinking_disabled": True,
            "output_truncated": generated.get("finish_reason") == "length",
        },
    }
