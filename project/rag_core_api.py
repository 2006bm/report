#!/usr/bin/env python3
"""FAISS retrieval core using the CPU embedding HTTP service on port 8001."""

from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

import faiss
import numpy as np

ROOT = Path(os.getenv("RAG_ROOT", "<PROJECT_ROOT>"))
INDEX_DIR = ROOT / "data/indexes"
EMBED_DIR = ROOT / "data/embeddings"
RESULT_DIR = ROOT / "results"

INDEX_MANIFEST = RESULT_DIR / "faiss_index_manifest.json"
EMBED_MANIFEST = RESULT_DIR / "embedding_build_manifest.json"

EMBEDDING_URL = os.getenv(
    "EMBEDDING_URL", "http://127.0.0.1:8001/v1/embeddings"
)
DIMENSION = 1024
LANGUAGES = ("EN", "DE")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise RuntimeError(f"Bad JSONL {path}:{line_no}") from exc
    return rows


def detect_language(question: str) -> str:
    text = question.lower()
    markers = re.findall(
        r"\b(?:der|die|das|und|ist|sind|welche|welcher|welches|muss|"
        r"müssen|für|bei|einem|einer|eines|verbraucher|verbrauchers|"
        r"unternehmer|waren|nicht|übermittlung|personenbezogene|"
        r"drittland|hersteller|händler|pflichten|dürfen|können|gelten)\b",
        text,
    )
    if markers or re.search(r"[äöüß]", text):
        return "DE"
    return "EN"


def normalize_language(language: str | None, question: str) -> str:
    if language is None or language.lower() == "auto":
        return detect_language(question)
    value = language.strip().upper()
    if value not in LANGUAGES:
        raise ValueError("language must be EN, DE, or auto")
    return value


class BilingualLegalRetriever:
    def __init__(self) -> None:
        self.indexes: dict[str, Any] = {}
        self.metadata: dict[str, list[dict[str, Any]]] = {}
        self.article_chunks: dict[str, dict[tuple[str, str], list[dict[str, Any]]]] = {
            "EN": defaultdict(list),
            "DE": defaultdict(list),
        }
        self._load_indexes()

    def _load_indexes(self) -> None:
        index_manifest = read_json(INDEX_MANIFEST)
        embed_manifest = read_json(EMBED_MANIFEST)

        if index_manifest.get("status") != "PASS":
            raise RuntimeError("FAISS index manifest is not PASS")
        if embed_manifest.get("status") != "PASS":
            raise RuntimeError("Embedding manifest is not PASS")
        if index_manifest.get("index_type") != "IndexFlatIP":
            raise RuntimeError("Expected IndexFlatIP indexes")
        if int(index_manifest.get("dimension", -1)) != DIMENSION:
            raise RuntimeError("Index dimension must be 1024")

        for language in LANGUAGES:
            index_path = INDEX_DIR / f"legal_{language}_flatip.faiss"
            metadata_path = EMBED_DIR / f"embedding_metadata_{language}.jsonl"
            expected_index = index_manifest["indexes"][language]
            expected_embedding = embed_manifest["languages"][language]

            if sha256_file(index_path) != expected_index["index_sha256"]:
                raise RuntimeError(f"{language} index SHA256 mismatch")
            if sha256_file(metadata_path) != expected_embedding["metadata_sha256"]:
                raise RuntimeError(f"{language} metadata SHA256 mismatch")

            index = faiss.read_index(str(index_path))
            metadata = read_jsonl(metadata_path)
            metadata.sort(key=lambda row: int(row["vector_index"]))

            if index.d != DIMENSION or index.metric_type != faiss.METRIC_INNER_PRODUCT:
                raise RuntimeError(f"{language} FAISS dimension/metric mismatch")
            if index.ntotal != len(metadata):
                raise RuntimeError(f"{language} index and metadata counts differ")

            seen_ids = set()
            for position, row in enumerate(metadata):
                if int(row["vector_index"]) != position:
                    raise RuntimeError(f"{language} vector_index order mismatch")
                required = (
                    "chunk_id", "document_id", "article_id",
                    "content_text", "vector_index",
                )
                missing = [key for key in required if key not in row]
                if missing:
                    raise RuntimeError(
                        f"{language} metadata row {position} missing {missing}"
                    )
                if row["chunk_id"] in seen_ids:
                    raise RuntimeError(f"Duplicate chunk_id: {row['chunk_id']}")
                seen_ids.add(row["chunk_id"])
                key = (row["document_id"], row["article_id"])
                self.article_chunks[language][key].append(row)

            for key in self.article_chunks[language]:
                self.article_chunks[language][key].sort(
                    key=lambda row: (
                        int(row.get("chunk_index", 0)),
                        int(row["vector_index"]),
                    )
                )

            self.indexes[language] = index
            self.metadata[language] = metadata
            print(
                f"{language} index PASS | vectors={index.ntotal} | "
                f"metadata={len(metadata)} | articles={len(self.article_chunks[language])}",
                flush=True,
            )

    def _embed(self, question: str) -> np.ndarray:
        body = json.dumps({
            "model": "Qwen3-Embedding-0.6B",
            "input": question,
        }).encode("utf-8")
        request = urllib.request.Request(
            EMBEDDING_URL,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(
                f"Embedding service unavailable at {EMBEDDING_URL}: {exc}"
            ) from exc

        data = payload.get("data") or []
        if len(data) != 1:
            raise RuntimeError("Embedding service did not return exactly one vector")
        vector = np.asarray(data[0]["embedding"], dtype=np.float32).reshape(1, -1)
        if vector.shape != (1, DIMENSION):
            raise RuntimeError(f"Embedding shape mismatch: {vector.shape}")
        if not np.all(np.isfinite(vector)):
            raise RuntimeError("Embedding contains NaN or Inf")
        norm = float(np.linalg.norm(vector))
        if not np.isclose(norm, 1.0, atol=1e-4):
            raise RuntimeError(f"Embedding is not L2-normalized: {norm}")
        return np.ascontiguousarray(vector)

    def retrieve(
        self,
        question: str,
        language: str | None = "auto",
        candidate_k: int = 20,
        article_k: int = 5,
    ) -> dict[str, Any]:
        question = question.strip()
        if not question:
            raise ValueError("Question must not be empty")
        if candidate_k < 1 or article_k < 1:
            raise ValueError("candidate_k and article_k must be positive")

        query_language = normalize_language(language, question)
        vector = self._embed(question)
        index = self.indexes[query_language]
        metadata = self.metadata[query_language]
        k = min(candidate_k, index.ntotal)
        scores, positions = index.search(vector, k)

        hits = []
        for rank, (score, position) in enumerate(zip(scores[0], positions[0]), 1):
            position = int(position)
            if position < 0:
                continue
            row = metadata[position]
            hits.append({
                "rank": rank,
                "score": float(score),
                "chunk_id": row["chunk_id"],
                "document_id": row["document_id"],
                "article_id": row["article_id"],
                "article_number": row.get("article_number"),
                "chunk_index": int(row.get("chunk_index", 0)),
                "content_text": row["content_text"],
                "source_metadata": row.get("source_metadata") or {},
            })

        seen = set()
        articles = []
        for hit in hits:
            key = (hit["document_id"], hit["article_id"])
            if key in seen:
                continue
            seen.add(key)

            chunks = self.article_chunks[query_language][key]
            best = hit
            source_meta = best["source_metadata"]

            full_text = "\n\n".join(
                row.get("content_text", "")
                for row in chunks
                if row.get("content_text", "").strip()
            )
            articles.append({
                "article_rank": len(articles) + 1,
                "document_id": best["document_id"],
                "article_id": best["article_id"],
                "article_number": best["article_number"],
                "score": best["score"],
                "best_chunk_id": best["chunk_id"],
                "best_chunk_rank": best["rank"],
                "best_chunk_text": best["content_text"],
                "chunk_count": len(chunks),
                "chunk_ids": [row["chunk_id"] for row in chunks],
                "full_text": full_text,
                "law_title": source_meta.get(
                    "law_title",
                    source_meta.get("document_name", best["document_id"]),
                ),
                "article_heading": source_meta.get("article_heading"),
                "source_url": source_meta.get("source_url"),
                "celex": source_meta.get("celex"),
                "consolidated_version_date": source_meta.get(
                    "consolidated_version_date"
                ),
            })
            if len(articles) >= article_k:
                break

        return {
            "question": question,
            "query_language": query_language,
            "index_language": query_language,
            "candidate_k": k,
            "raw_hits": hits,
            "articles": articles,
        }
