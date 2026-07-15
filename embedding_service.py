"""
Embedding service using OpenAI text-embedding-3-large.
"""
import os
from typing import Union

from openai import OpenAI
from dotenv import load_dotenv
from pathlib import Path

load_dotenv(Path(__file__).resolve().parent / ".env")

EMBEDDING_MODEL = "text-embedding-3-large"
_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        key = os.getenv("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("OPENAI_API_KEY is not set")
        _client = OpenAI(api_key=key)
    return _client


def embed_text(text: str) -> list[float]:
    """Return embedding vector for a single text."""
    if not text or not text.strip():
        raise ValueError("text must be non-empty")
    client = _get_client()
    resp = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=text.strip(),
    )
    return resp.data[0].embedding


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Return embedding vectors for multiple texts (batch)."""
    if not texts:
        return []
    cleaned = [t.strip() if t else "" for t in texts]
    if any(not t for t in cleaned):
        raise ValueError("all texts must be non-empty")
    client = _get_client()
    resp = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=cleaned,
    )
    # API returns in order
    by_idx = {d.index: d.embedding for d in resp.data}
    return [by_idx[i] for i in range(len(cleaned))]
