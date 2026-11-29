"""Turn text into vectors.

Three providers behind one interface:

* ``HashEmbedder``   -- offline feature hashing. No key, no network, fully
  deterministic. This is what the test suite and the zero-config demo use, and
  it is good enough that the app genuinely works on an unseen corpus without
  anyone handing it an API key.
* ``VoyageEmbedder`` -- Voyage AI, which distinguishes document vectors from
  query vectors and is the better choice for real retrieval quality.
* ``OpenAIEmbedder`` -- OpenAI's embedding endpoint.

Every embedder returns L2-normalised ``float32`` rows, so cosine similarity is
a plain dot product everywhere downstream.
"""

from __future__ import annotations

import hashlib
import math
import time
from collections import Counter
from dataclasses import dataclass
from typing import Protocol, Sequence, runtime_checkable

import numpy as np

from .textutil import tokenize

__all__ = [
    "Embedder",
    "EmbeddingError",
    "HashEmbedder",
    "VoyageEmbedder",
    "OpenAIEmbedder",
    "get_embedder",
    "l2_normalize",
]


class EmbeddingError(RuntimeError):
    """Raised when an embedding provider cannot produce vectors."""


@runtime_checkable
class Embedder(Protocol):
    """The contract every embedder satisfies."""

    name: str
    model: str
    dim: int

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """Scale each row to unit length, leaving all-zero rows untouched."""
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return (matrix / norms).astype(np.float32)


# --------------------------------------------------------------------------
# offline
# --------------------------------------------------------------------------


@dataclass
class HashEmbedder:
    """Deterministic feature-hashing embedder.

    Unigrams and adjacent bigrams are hashed into ``dim`` buckets with
    sublinear term weighting. It behaves like a smoothed bag-of-words vector:
    weaker than a trained model at paraphrase, but stable, free, instant, and
    -- importantly for this assignment -- it scores an unrelated query near
    zero, which is exactly what the relevance gate needs in order to answer
    "not in the sources".

    ``hashlib`` is used rather than :func:`hash` because Python salts string
    hashing per process, which would make stored vectors meaningless on the
    next run.
    """

    dim: int = 512
    name: str = "hash"
    model: str = "hash-bow-v1"
    use_bigrams: bool = True

    def __post_init__(self) -> None:
        if self.dim < 8:
            raise ValueError("dim must be >= 8")

    def _bucket(self, token: str) -> tuple[int, int]:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        value = int.from_bytes(digest, "big")
        # Last bit decides the sign, which keeps unrelated features from
        # piling up constructively in the same bucket.
        return value % self.dim, 1 if (value >> 63) & 1 else -1

    def _vector(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = tokenize(text)
        if not tokens:
            return vec
        features = Counter(tokens)
        if self.use_bigrams and len(tokens) > 1:
            features.update(
                f"{a}_{b}" for a, b in zip(tokens, tokens[1:])
            )
        for feature, count in features.items():
            index, sign = self._bucket(feature)
            vec[index] += sign * (1.0 + math.log(count))
        return vec

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return l2_normalize(np.vstack([self._vector(t) for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return l2_normalize(self._vector(text))[0]


# --------------------------------------------------------------------------
# hosted providers
# --------------------------------------------------------------------------


class _HttpEmbedder:
    """Shared batching, retry and validation logic for hosted providers.

    Subclasses implement :meth:`_request` only. Tests inject a fake by
    overriding ``_post_json``; no network is touched in CI.
    """

    name = "http"
    endpoint = ""
    batch_size = 64
    max_retries = 4

    def __init__(self, api_key: str, model: str, dim: int, timeout: float = 60.0) -> None:
        if not api_key:
            raise EmbeddingError(
                f"{self.name} embeddings need an API key; set it in .env or use EMBED_PROVIDER=hash"
            )
        self.api_key = api_key
        self.model = model
        self.dim = dim
        self.timeout = timeout

    # -- transport ---------------------------------------------------------

    def _post_json(self, payload: dict, headers: dict) -> dict:
        import httpx  # imported lazily so the offline path needs no httpx

        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                response = httpx.post(
                    self.endpoint, json=payload, headers=headers, timeout=self.timeout
                )
                if response.status_code == 429 or response.status_code >= 500:
                    raise EmbeddingError(
                        f"{self.name} returned {response.status_code}: {response.text[:200]}"
                    )
                if response.status_code >= 400:
                    # 4xx other than rate limiting will not get better on retry.
                    raise EmbeddingError(
                        f"{self.name} rejected the request ({response.status_code}): "
                        f"{response.text[:200]}"
                    )
                return response.json()
            except Exception as exc:  # noqa: BLE001 - retried below
                last_error = exc
                if isinstance(exc, EmbeddingError) and "rejected" in str(exc):
                    raise
                if attempt == self.max_retries - 1:
                    break
                time.sleep(min(2.0**attempt, 8.0))
        raise EmbeddingError(f"{self.name} embeddings failed: {last_error}")

    # -- provider specific -------------------------------------------------

    def _request(self, texts: Sequence[str], *, is_query: bool) -> list[list[float]]:
        raise NotImplementedError

    # -- public ------------------------------------------------------------

    def _embed(self, texts: Sequence[str], *, is_query: bool) -> np.ndarray:
        rows: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start : start + self.batch_size])
            vectors = self._request(batch, is_query=is_query)
            if len(vectors) != len(batch):
                raise EmbeddingError(
                    f"{self.name} returned {len(vectors)} vectors for {len(batch)} inputs"
                )
            rows.extend(vectors)
        matrix = np.asarray(rows, dtype=np.float32)
        if matrix.size and matrix.shape[1] != self.dim:
            raise EmbeddingError(
                f"{self.name} returned {matrix.shape[1]}-d vectors, expected {self.dim}; "
                "set EMBED_MODEL and re-ingest"
            )
        return l2_normalize(matrix) if matrix.size else np.zeros((0, self.dim), dtype=np.float32)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return self._embed(texts, is_query=False)

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([text], is_query=True)[0]


class VoyageEmbedder(_HttpEmbedder):
    name = "voyage"
    endpoint = "https://api.voyageai.com/v1/embeddings"
    batch_size = 128

    def __init__(self, api_key: str, model: str = "voyage-3", dim: int = 1024, **kw) -> None:
        super().__init__(api_key, model, dim, **kw)

    def _request(self, texts: Sequence[str], *, is_query: bool) -> list[list[float]]:
        data = self._post_json(
            {
                "input": list(texts),
                "model": self.model,
                "input_type": "query" if is_query else "document",
            },
            {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
        )
        try:
            items = sorted(data["data"], key=lambda d: d.get("index", 0))
            return [item["embedding"] for item in items]
        except (KeyError, TypeError) as exc:
            raise EmbeddingError(f"unexpected Voyage response shape: {exc}") from exc


class OpenAIEmbedder(_HttpEmbedder):
    """OpenAI, and anything that speaks its embeddings API.

    ``base_url`` points this at a local Ollama or LM Studio server, or any
    other compatible provider. Set ``EMBED_DIM`` to whatever the model
    returns, since the store refuses a width it did not expect.
    """

    name = "openai"
    endpoint = "https://api.openai.com/v1/embeddings"
    batch_size = 128

    def __init__(
        self,
        api_key: str,
        model: str = "text-embedding-3-small",
        dim: int = 1536,
        base_url: str = "",
        **kw,
    ) -> None:
        # As with the chat client: optional for a local server, required for
        # a hosted one.
        super().__init__(api_key or ("local" if base_url else ""), model, dim, **kw)
        if base_url:
            self.endpoint = f"{base_url.rstrip('/')}/embeddings"

    def _request(self, texts: Sequence[str], *, is_query: bool) -> list[list[float]]:
        data = self._post_json(
            {"input": list(texts), "model": self.model},
            {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
        )
        try:
            items = sorted(data["data"], key=lambda d: d.get("index", 0))
            return [item["embedding"] for item in items]
        except (KeyError, TypeError) as exc:
            raise EmbeddingError(f"unexpected OpenAI response shape: {exc}") from exc


_DEFAULT_MODELS = {
    "hash": ("hash-bow-v1", 512),
    "voyage": ("voyage-3", 1024),
    "openai": ("text-embedding-3-small", 1536),
}


def get_embedder(settings) -> Embedder:
    """Build the embedder named by ``settings.embed_provider``."""
    provider = (settings.embed_provider or "hash").lower()
    if provider not in _DEFAULT_MODELS:
        raise EmbeddingError(
            f"unknown EMBED_PROVIDER {provider!r}; expected one of {sorted(_DEFAULT_MODELS)}"
        )
    default_model, default_dim = _DEFAULT_MODELS[provider]
    model = settings.embed_model or default_model

    if provider == "hash":
        return HashEmbedder(dim=settings.embed_dim or default_dim)
    if provider == "voyage":
        return VoyageEmbedder(settings.voyage_api_key, model, settings.embed_dim or default_dim)
    return OpenAIEmbedder(
        settings.openai_api_key,
        model,
        settings.embed_dim or default_dim,
        base_url=settings.embed_base_url,
    )
