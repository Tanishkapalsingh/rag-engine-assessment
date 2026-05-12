"""
embeddings.py
-------------
Embedding layer for the RAG pipeline.

Provides:
  - MockTextEmbeddingModel  : mimics vertexai.language_models.TextEmbeddingModel
  - LocalEmbedder           : thin wrapper used by the rest of the pipeline

Design note
-----------
In production, swap LocalEmbedder._encode() to call
  vertexai.language_models.TextEmbeddingModel.get_embeddings()
or the Vertex AI REST endpoint.  The interface (embed_text / embed_batch)
remains identical, so no other module needs changing.

Similarity metric choice
------------------------
We use **cosine similarity** throughout the pipeline (not Euclidean distance).

Rationale:
  - Text embeddings encode *direction* (semantic meaning), not magnitude.
    Two vectors can be far apart in Euclidean space simply because one
    document is longer and its embedding has a larger L2 norm.
  - Cosine similarity normalises for magnitude: cos(θ) = (a·b)/(‖a‖‖b‖).
  - This makes retrieval robust across documents of varying length and
    across queries vs. passages (which are naturally asymmetric in length).
  - FAISS / Vertex AI Matching Engine both expose inner-product search;
    pre-normalising vectors to unit length converts inner-product to cosine,
    so the implementation generalises to both local and cloud backends.

Euclidean distance (L2) would be appropriate when the *magnitude* of a
vector carries meaning — e.g., in image or audio feature spaces — but for
NLP embeddings it typically hurts retrieval quality.
"""

from __future__ import annotations

import hashlib
import math
from typing import List

import numpy as np


# ---------------------------------------------------------------------------
# Mock Vertex AI SDK objects
# ---------------------------------------------------------------------------

class _MockTextEmbedding:
    """Mimics the object returned by TextEmbeddingModel.get_embeddings()."""

    def __init__(self, values: List[float]):
        self.values = values


class MockTextEmbeddingModel:
    """
    Drop-in mock for vertexai.language_models.TextEmbeddingModel.

    Uses a deterministic, hash-based pseudo-embedding so unit tests
    remain fast and reproducible without network access.

    Usage (mirrors real SDK):
        model = MockTextEmbeddingModel.from_pretrained("textembedding-gecko@003")
        embeddings = model.get_embeddings(["hello world"])
        vector = embeddings[0].values
    """

    EMBEDDING_DIM = 384  # matches all-MiniLM-L6-v2 output dimension

    def __init__(self, model_name: str = "textembedding-gecko@003"):
        self.model_name = model_name

    @classmethod
    def from_pretrained(cls, model_name: str) -> "MockTextEmbeddingModel":
        return cls(model_name)

    def get_embeddings(self, texts: List[str]) -> List[_MockTextEmbedding]:
        return [_MockTextEmbedding(self._text_to_vector(t)) for t in texts]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _text_to_vector(self, text: str) -> List[float]:
        """
        Produce a *deterministic* pseudo-embedding for `text`.

        Strategy:
          1. Compute SHA-256 of the text to get a stable seed.
          2. Seed numpy's RNG → draw EMBEDDING_DIM floats from N(0,1).
          3. Add a *content-aware* bias so semantically similar phrases
             produce vectors that are closer together (this keeps the
             mock useful for integration tests).
          4. L2-normalise to unit length (required for cosine search).
        """
        # Stable seed from text hash
        digest = hashlib.sha256(text.encode()).digest()
        seed = int.from_bytes(digest[:4], "big")
        rng = np.random.default_rng(seed)
        vec = rng.standard_normal(self.EMBEDDING_DIM)

        # Content-aware bias: keyword presence shifts specific dimensions
        keyword_dims = {
            "load": 0, "peak": 1, "scale": 2, "traffic": 3,
            "cache": 4, "redis": 5, "query": 6, "embedding": 7,
            "retriev": 8, "vector": 9, "fault": 10, "replica": 11,
            "latency": 12, "shard": 13, "observ": 14, "metric": 15,
            "rag": 16, "generative": 17, "expand": 18, "autosc": 19,
        }
        lower = text.lower()
        for kw, dim in keyword_dims.items():
            if kw in lower:
                vec[dim] += 2.5  # strong positive bias for matching keywords

        # Unit-normalise
        norm = np.linalg.norm(vec)
        if norm > 1e-9:
            vec = vec / norm
        return vec.tolist()


# ---------------------------------------------------------------------------
# Public embedder used by the pipeline
# ---------------------------------------------------------------------------

class LocalEmbedder:
    """
    Thin wrapper that the rest of the pipeline calls.

    Internally uses MockTextEmbeddingModel; in production, replace
    _model with a real vertexai.language_models.TextEmbeddingModel
    instance — nothing else changes.
    """

    def __init__(self, model_name: str = "textembedding-gecko@003"):
        self._model = MockTextEmbeddingModel.from_pretrained(model_name)
        self.dim = MockTextEmbeddingModel.EMBEDDING_DIM

    def embed_text(self, text: str) -> np.ndarray:
        """Embed a single string → 1-D numpy array (unit vector)."""
        values = self._model.get_embeddings([text])[0].values
        return np.array(values, dtype=np.float32)

    def embed_batch(self, texts: List[str]) -> np.ndarray:
        """Embed a list of strings → 2-D numpy array (n, dim)."""
        embeddings = self._model.get_embeddings(texts)
        return np.array([e.values for e in embeddings], dtype=np.float32)
