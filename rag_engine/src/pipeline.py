"""
pipeline.py
-----------
Top-level orchestrator for the RAG pipeline.

Responsibilities:
  1. Ingest a corpus of text documents (embed + store).
  2. Expose retrieve_raw() and retrieve_expanded() for callers.
  3. Provide a run_benchmark() helper that compares Strategy A vs B
     across a list of queries and returns structured JSON.
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Optional

from .dataset import TECHNICAL_CORPUS
from .embeddings import LocalEmbedder
from .retrieval import RAGRetriever
from .vector_store import NumpyVectorStore, SearchResult


class RAGPipeline:
    """
    End-to-end RAG pipeline manager.

    Usage
    -----
        pipeline = RAGPipeline()
        pipeline.ingest()                             # load default corpus
        results = pipeline.retrieve_raw("peak load")
        report  = pipeline.run_benchmark(BENCHMARK_QUERIES)
        print(json.dumps(report, indent=2))

    Parameters
    ----------
    embedding_dim : int
        Vector dimensionality (must match the embedder).
    model_name    : str
        Passed to LocalEmbedder and MockGenerativeModel.
    """

    def __init__(
        self,
        embedding_dim: int = 384,
        model_name: str = "textembedding-gecko@003",
    ):
        self._embedder = LocalEmbedder(model_name=model_name)
        self._store = NumpyVectorStore(embedding_dim=embedding_dim)
        self._retriever: Optional[RAGRetriever] = None
        self._ingested = False

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------

    def ingest(self, corpus: Optional[List[Dict[str, Any]]] = None) -> int:
        """
        Embed and store a corpus of documents.

        Parameters
        ----------
        corpus : list of dicts with keys "id" and "text".
                 Defaults to TECHNICAL_CORPUS from dataset.py.

        Returns
        -------
        int : number of documents ingested.
        """
        if corpus is None:
            corpus = TECHNICAL_CORPUS

        doc_ids = [d["id"] for d in corpus]
        texts = [d["text"] for d in corpus]
        metadata = [{k: v for k, v in d.items() if k not in ("id", "text")} for d in corpus]

        embeddings = self._embedder.embed_batch(texts)
        self._store.add_documents(doc_ids, texts, embeddings, metadata)

        self._retriever = RAGRetriever(
            store=self._store,
            embedder=self._embedder,
        )
        self._ingested = True
        return len(corpus)

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def retrieve_raw(self, query: str, top_k: int = 3) -> List[SearchResult]:
        self._check_ready()
        return self._retriever.retrieve_raw(query, top_k=top_k)

    def retrieve_expanded(self, query: str, top_k: int = 3) -> List[SearchResult]:
        self._check_ready()
        return self._retriever.retrieve_expanded(query, top_k=top_k)

    # ------------------------------------------------------------------
    # Benchmarking
    # ------------------------------------------------------------------

    def run_benchmark(
        self,
        queries: List[str],
        top_k: int = 3,
    ) -> Dict[str, Any]:
        """
        Run Strategy A and Strategy B for each query and return a
        structured comparison report.

        Returns
        -------
        dict with keys:
          - summary      : high-level stats
          - results      : per-query comparison
        """
        self._check_ready()

        per_query = []
        total_a_time = 0.0
        total_b_time = 0.0

        for query in queries:
            # --- Strategy A ---
            t0 = time.perf_counter()
            raw_results = self._retriever.retrieve_raw(query, top_k=top_k)
            a_time = time.perf_counter() - t0

            # --- Strategy B ---
            expanded_query = self._retriever.get_expanded_query(query)
            t0 = time.perf_counter()
            exp_results = self._retriever.retrieve_expanded(query, top_k=top_k)
            b_time = time.perf_counter() - t0

            total_a_time += a_time
            total_b_time += b_time

            # Overlap: how many doc_ids appear in both result sets?
            a_ids = {r.doc_id for r in raw_results}
            b_ids = {r.doc_id for r in exp_results}
            overlap = len(a_ids & b_ids)

            per_query.append(
                {
                    "query": query,
                    "expanded_query": expanded_query,
                    "strategy_a": {
                        "label": "Raw Vector Search",
                        "latency_ms": round(a_time * 1000, 2),
                        "results": [
                            {
                                "rank": rank + 1,
                                "doc_id": r.doc_id,
                                "score": round(r.score, 4),
                                "text_preview": r.text[:120] + "…",
                            }
                            for rank, r in enumerate(raw_results)
                        ],
                    },
                    "strategy_b": {
                        "label": "AI-Enhanced Retrieval (Query Expansion)",
                        "latency_ms": round(b_time * 1000, 2),
                        "results": [
                            {
                                "rank": rank + 1,
                                "doc_id": r.doc_id,
                                "score": round(r.score, 4),
                                "text_preview": r.text[:120] + "…",
                            }
                            for rank, r in enumerate(exp_results)
                        ],
                    },
                    "analysis": {
                        "overlapping_docs": overlap,
                        "unique_to_a": sorted(a_ids - b_ids),
                        "unique_to_b": sorted(b_ids - a_ids),
                        "top1_changed": (raw_results[0].doc_id != exp_results[0].doc_id)
                        if raw_results and exp_results
                        else False,
                    },
                }
            )

        return {
            "summary": {
                "total_queries": len(queries),
                "top_k": top_k,
                "corpus_size": len(self._store),
                "avg_latency_a_ms": round(total_a_time / max(len(queries), 1) * 1000, 2),
                "avg_latency_b_ms": round(total_b_time / max(len(queries), 1) * 1000, 2),
            },
            "results": per_query,
        }

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _check_ready(self) -> None:
        if not self._ingested or self._retriever is None:
            raise RuntimeError("Call pipeline.ingest() before retrieving.")


# ---------------------------------------------------------------------------
# Default benchmark queries (as specified in the assessment)
# ---------------------------------------------------------------------------

BENCHMARK_QUERIES = [
    "How does the system handle peak load?",
    "What similarity metric is used for vector search and why?",
    "How does query expansion improve retrieval quality?",
]
