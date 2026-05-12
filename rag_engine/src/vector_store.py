"""
vector_store.py
---------------
Lightweight in-memory vector store backed by NumPy.

Implements cosine-similarity search via inner-product on pre-normalised
vectors (unit vectors → inner product == cosine similarity).

In production this layer is replaced by Vertex AI Vector Search
(formerly Matching Engine) — see the migration note at the bottom of
this module.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class Document:
    """A text chunk with its metadata and embedding."""
    doc_id: str
    text: str
    embedding: np.ndarray
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SearchResult:
    """A single retrieval result."""
    doc_id: str
    text: str
    score: float          # cosine similarity ∈ [-1, 1]
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __repr__(self) -> str:
        preview = self.text[:80].replace("\n", " ")
        return f"SearchResult(id={self.doc_id}, score={self.score:.4f}, text='{preview}…')"


class NumpyVectorStore:
    """
    Cosine-similarity vector store using NumPy matrix operations.

    All embeddings are stored as unit vectors; similarity search is
    a simple matrix-vector dot product (inner product == cosine when
    both sides are unit vectors).

    Time complexity: O(n·d) per query — fine for corpora up to ~100 k
    chunks; beyond that, use an ANN index (FAISS HNSW or Vertex AI).

    Parameters
    ----------
    embedding_dim : int
        Dimensionality of stored vectors (must match the embedder).
    """

    def __init__(self, embedding_dim: int = 384):
        self._dim = embedding_dim
        self._docs: List[Document] = []
        # Matrix of shape (n, dim) — rebuilt on each add_documents call
        self._matrix: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------

    def add_documents(
        self,
        doc_ids: List[str],
        texts: List[str],
        embeddings: np.ndarray,
        metadata: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        """
        Upsert documents into the store.

        Parameters
        ----------
        doc_ids    : unique identifier per document
        texts      : raw text for each document
        embeddings : shape (n, dim), will be L2-normalised internally
        metadata   : optional per-document dicts
        """
        if metadata is None:
            metadata = [{} for _ in doc_ids]

        normed = self._normalise(embeddings)

        for doc_id, text, vec, meta in zip(doc_ids, texts, normed, metadata):
            # Overwrite existing doc if id collides
            existing = next((i for i, d in enumerate(self._docs) if d.doc_id == doc_id), None)
            doc = Document(doc_id=doc_id, text=text, embedding=vec, metadata=meta)
            if existing is not None:
                self._docs[existing] = doc
            else:
                self._docs.append(doc)

        self._rebuild_matrix()

    def _rebuild_matrix(self) -> None:
        if self._docs:
            self._matrix = np.stack([d.embedding for d in self._docs])  # (n, dim)

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def similarity_search(
        self, query_embedding: np.ndarray, top_k: int = 3
    ) -> List[SearchResult]:
        """
        Return the top-k most similar documents.

        Parameters
        ----------
        query_embedding : 1-D array of shape (dim,)
        top_k           : number of results to return

        Returns
        -------
        List of SearchResult sorted by descending cosine similarity.
        """
        if self._matrix is None or len(self._docs) == 0:
            return []

        q = self._normalise(query_embedding.reshape(1, -1)).squeeze()  # (dim,)
        scores = self._matrix @ q                                       # (n,)

        k = min(top_k, len(self._docs))
        top_indices = np.argpartition(scores, -k)[-k:]
        top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

        return [
            SearchResult(
                doc_id=self._docs[i].doc_id,
                text=self._docs[i].text,
                score=float(scores[i]),
                metadata=self._docs[i].metadata,
            )
            for i in top_indices
        ]

    # ------------------------------------------------------------------
    # Persistence helpers (optional)
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        """Persist the store to disk as .npy + .json."""
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        np.save(p / "embeddings.npy", self._matrix)
        meta = [
            {"doc_id": d.doc_id, "text": d.text, "metadata": d.metadata}
            for d in self._docs
        ]
        (p / "docs.json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, path: str, embedding_dim: int = 384) -> "NumpyVectorStore":
        """Restore a previously saved store."""
        p = Path(path)
        store = cls(embedding_dim=embedding_dim)
        matrix = np.load(p / "embeddings.npy")
        meta = json.loads((p / "docs.json").read_text())
        store._docs = [
            Document(
                doc_id=m["doc_id"],
                text=m["text"],
                embedding=matrix[i],
                metadata=m["metadata"],
            )
            for i, m in enumerate(meta)
        ]
        store._matrix = matrix
        return store

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _normalise(x: np.ndarray) -> np.ndarray:
        """Row-wise L2 normalisation."""
        norms = np.linalg.norm(x, axis=-1, keepdims=True)
        norms = np.where(norms < 1e-9, 1.0, norms)
        return x / norms

    def __len__(self) -> int:
        return len(self._docs)

    def __repr__(self) -> str:
        return f"NumpyVectorStore(docs={len(self._docs)}, dim={self._dim})"


# ---------------------------------------------------------------------------
# Production migration note — Vertex AI Vector Search (Matching Engine)
# ---------------------------------------------------------------------------
"""
Migrating to Vertex AI Vector Search
=====================================

1. Create an Index
------------------
    from google.cloud import aiplatform

    aiplatform.init(project="my-project", location="us-central1")

    index = aiplatform.MatchingEngineIndex.create_tree_ah_index(
        display_name="rag-index",
        contents_delta_uri="gs://my-bucket/embeddings/",
        dimensions=384,
        approximate_neighbors_count=150,
        distance_measure_type="COSINE_DISTANCE",
    )

2. Deploy to an IndexEndpoint
-----------------------------
    endpoint = aiplatform.MatchingEngineIndexEndpoint.create(
        display_name="rag-endpoint",
        public_endpoint_enabled=True,
    )
    endpoint.deploy_index(index=index, deployed_index_id="rag_deployed")

3. Query at runtime
-------------------
    response = endpoint.find_neighbors(
        deployed_index_id="rag_deployed",
        queries=[query_vector.tolist()],
        num_neighbors=top_k,
    )

4. Swap NumpyVectorStore
------------------------
    Replace the `similarity_search` call site in retrieval.py with the
    Vertex AI endpoint call above.  The SearchResult dataclass interface
    stays the same — only the backend changes.

Key differences from local NumPy store:
  - ANN (not exact) — sub-linear query time at billion-vector scale.
  - Managed infrastructure — no index rebuild on your machines.
  - Streaming upsert via GCS → Index update job.
  - IAM-controlled access; integrates with VPC Service Controls.
"""
