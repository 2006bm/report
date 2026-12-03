#!/usr/bin/env python3
"""CPU-backed Qwen3-Embedding-0.6B service for the bilingual legal RAG project."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Any

import torch
import torch.nn.functional as F
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoModel, AutoTokenizer

MODEL_PATH = os.getenv(
    "EMBEDDING_MODEL_PATH",
    "/model/ModelScope/ACE-Step/Ace-Step1.5/Qwen3-Embedding-0.6B",
)
MODEL_NAME = "Qwen3-Embedding-0.6B"
DIMENSION = 1024
MAX_LENGTH = 2048
CPU_THREADS = int(os.getenv("EMBED_CPU_THREADS", "4"))

TASK = (
    "Given a legal question about EU product safety, "
    "consumer rights, sales contracts, or personal data "
    "protection, retrieve the most relevant legal "
    "provisions that answer the question."
)

STATE: dict[str, Any] = {"tokenizer": None, "model": None}


class EmbeddingRequest(BaseModel):
    model: str = MODEL_NAME
    input: str | list[str] = Field(..., min_length=1)


def last_token_pool(hidden_states: torch.Tensor,
                    attention_mask: torch.Tensor) -> torch.Tensor:
    # Same left-padding-aware pooling rule used by the project's
    # previously validated Qwen3 query-embedding build.
    if torch.all(attention_mask[:, -1] == 1):
        return hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = hidden_states.shape[0]
    return hidden_states[
        torch.arange(batch_size, device=hidden_states.device),
        sequence_lengths,
    ]


@asynccontextmanager
async def lifespan(app: FastAPI):
    torch.set_num_threads(max(1, CPU_THREADS))
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH,
        padding_side="left",
        local_files_only=True,
    )
    tokenizer.padding_side = "left"

    # CPU float32 avoids competing with the existing Qwen3-8B vLLM
    # process for the 24-GiB GPU.
    model = AutoModel.from_pretrained(
        MODEL_PATH,
        dtype=torch.float32,
        local_files_only=True,
    )
    model.to(torch.device("cpu"))
    model.eval()

    if int(model.config.hidden_size) != DIMENSION:
        raise RuntimeError(
            f"Embedding dimension mismatch: {model.config.hidden_size}"
        )

    STATE["tokenizer"] = tokenizer
    STATE["model"] = model
    print(
        f"Embedding model ready | device=cpu | dtype=float32 | "
        f"dimension={DIMENSION} | threads={torch.get_num_threads()}",
        flush=True,
    )
    yield
    STATE["tokenizer"] = None
    STATE["model"] = None


app = FastAPI(
    title="Bilingual Legal RAG Embedding Service",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    ready = STATE["model"] is not None and STATE["tokenizer"] is not None
    return {
        "status": "ok" if ready else "loading",
        "model": MODEL_NAME,
        "device": "cpu",
        "dimension": DIMENSION,
        "ready": ready,
    }


@app.post("/v1/embeddings")
def create_embeddings(request: EmbeddingRequest):
    tokenizer = STATE["tokenizer"]
    model = STATE["model"]
    if tokenizer is None or model is None:
        raise HTTPException(status_code=503, detail="Embedding model is not ready")

    texts = [request.input] if isinstance(request.input, str) else request.input
    if not texts or any(not isinstance(x, str) or not x.strip() for x in texts):
        raise HTTPException(status_code=400, detail="input must contain non-empty text")

    prepared = [f"Instruct: {TASK}\nQuery:{text.strip()}" for text in texts]
    encoded = tokenizer(
        prepared,
        padding=True,
        truncation=False,
        return_tensors="pt",
    )
    padded_length = int(encoded["input_ids"].shape[1])
    if padded_length > MAX_LENGTH:
        raise HTTPException(
            status_code=400,
            detail=f"Input exceeds {MAX_LENGTH} tokens (got {padded_length})",
        )

    with torch.inference_mode():
        output = model(**encoded)
        pooled = last_token_pool(output.last_hidden_state, encoded["attention_mask"])
        pooled = F.normalize(pooled.float(), p=2, dim=1)

    vectors = pooled.cpu().tolist()
    return {
        "object": "list",
        "model": MODEL_NAME,
        "data": [
            {"object": "embedding", "index": i, "embedding": vector}
            for i, vector in enumerate(vectors)
        ],
        "usage": {
            "prompt_tokens": int(encoded["attention_mask"].sum().item()),
            "total_tokens": int(encoded["attention_mask"].sum().item()),
        },
    }
