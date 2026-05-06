from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Iterable

try:
    from langchain_core.embeddings import Embeddings
except ImportError:  # pragma: no cover - lets static readers inspect without deps installed.
    class Embeddings:  # type: ignore[no-redef]
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            raise NotImplementedError

        def embed_query(self, text: str) -> list[float]:
            raise NotImplementedError


TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")

SYNONYM_HINTS = {
    "openai": ["ai", "technology", "automation"],
    "model": ["ai", "technology"],
    "developers": ["jobs", "automation", "technology"],
    "junior": ["jobs", "automation"],
    "bitcoin": ["crypto", "markets"],
    "crypto": ["bitcoin", "markets", "technology"],
    "regulation": ["government", "policy"],
    "regulatory": ["government", "policy"],
    "etf": ["markets", "trading"],
    "ev": ["electric", "vehicles", "technology"],
    "electric": ["ev", "technology"],
    "vehicles": ["ev", "technology"],
    "privacy": ["surveillance", "social", "media"],
    "rates": ["interest", "markets", "finance"],
    "interest": ["rates", "markets", "finance"],
    "roi": ["finance", "money", "markets"],
}


class HashingEmbeddings(Embeddings):
    """Small deterministic embedding fallback for local demos and tests.

    This is not meant to beat a real embedding model. It gives stable cosine
    scores without requiring API keys, which keeps the assignment demo runnable.
    """

    def __init__(self, dimensions: int = 384) -> None:
        self.dimensions = dimensions

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for token in self._expand_tokens(text):
            index = self._hash_to_index(token)
            vector[index] += 1.0
        return self._normalize(vector)

    def _expand_tokens(self, text: str) -> Iterable[str]:
        tokens = [token.lower() for token in TOKEN_RE.findall(text)]
        for token in tokens:
            yield token
            for related in SYNONYM_HINTS.get(token, []):
                yield related

    def _hash_to_index(self, token: str) -> int:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        return int.from_bytes(digest[:4], "big") % self.dimensions

    @staticmethod
    def _normalize(vector: list[float]) -> list[float]:
        magnitude = math.sqrt(sum(value * value for value in vector))
        if magnitude == 0:
            return vector
        return [value / magnitude for value in vector]


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise ValueError("Vectors must have the same dimensions.")
    return sum(a * b for a, b in zip(left, right))
