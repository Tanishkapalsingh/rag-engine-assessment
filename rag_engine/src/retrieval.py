"""
retrieval.py
------------
Retrieval strategies for the RAG pipeline.

Strategy A — Raw Vector Search
    Embed the user query directly and retrieve top-k chunks.

Strategy B — AI-Enhanced Retrieval (Query Expansion)
    Pass the user query through a mocked GenerativeModel that
    rewrites / expands it into a richer, embedding-friendly string,
    then embed the expanded query and retrieve top-k chunks.

Mocking
-------
MockGenerativeModel simulates vertexai.generative_models.GenerativeModel.
The real SDK call would be:

    model = GenerativeModel("gemini-1.5-pro")
    resp  = model.generate_content(prompt)
    expanded = resp.text

The mock applies deterministic keyword expansion rules so tests remain
fast and reproducible without network access.
"""

from __future__ import annotations

from typing import List

from .embeddings import LocalEmbedder
from .vector_store import NumpyVectorStore, SearchResult


# ---------------------------------------------------------------------------
# Mock Vertex AI GenerativeModel
# ---------------------------------------------------------------------------

EXPANSION_RULES = {
    "peak load": (
        "peak load traffic surge auto-scaling high concurrency request volume "
        "throughput capacity planning load balancing horizontal scaling replicas"
    ),
    "handle": (
        "manage process orchestrate distribute route traffic requests"
    ),
    "system": (
        "platform distributed architecture microservices infrastructure cluster"
    ),
    "retriev": (
        "fetch search lookup query semantic similarity vector nearest-neighbour"
    ),
    "embed": (
        "vector dense representation encoding semantic model inference"
    ),
    "failure": (
        "fault tolerance circuit breaker retry back-off resilience self-healing"
    ),
    "cache": (
        "redis cache layer ttl eviction miss hit distributed caching read-through"
    ),
    "observ": (
        "metrics logs traces prometheus grafana opentelemetry monitoring slo"
    ),
    "database": (
        "storage persistence sharding replication consistency availability durability"
    ),
}


class MockGenerativeModel:
    """
    Mimics vertexai.generative_models.GenerativeModel.

    Uses rule-based keyword expansion so the mock is deterministic and
    requires no LLM inference at test time.
    """

    def __init__(self, model_name: str = "gemini-1.5-pro"):
        self.model_name = model_name

    def generate_content(self, prompt: str) -> "_MockResponse":
        """
        Extract the original query from the expansion prompt, then
        apply keyword expansion rules to produce a richer query string.
        """
        # The retriever wraps the user query in a structured prompt;
        # we extract the original query from the last quoted section.
        original = self._extract_query(prompt)
        expanded = self._expand(original)
        return _MockResponse(text=expanded)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _extract_query(self, prompt: str) -> str:
        """Pull the user query out of the expansion prompt template."""
        marker = "User query:"
        if marker in prompt:
            return prompt.split(marker)[-1].strip().strip('"').strip("'")
        return prompt

    def _expand(self, query: str) -> str:
        lower = query.lower()
        additions = [query]  # always keep original
        for kw, expansion in EXPANSION_RULES.items():
            if kw in lower:
                additions.append(expansion)
        return " ".join(additions)


class _MockResponse:
    def __init__(self, text: str):
        self.text = text


# ---------------------------------------------------------------------------
# Retrieval engine
# ---------------------------------------------------------------------------

EXPANSION_PROMPT_TEMPLATE = """\
You are a search query optimiser for a technical knowledge base.
Rewrite the following user query into a verbose, keyword-rich version
that will maximise semantic retrieval recall.
Include synonyms, related technical concepts, and potential answer fragments.
Return ONLY the rewritten query — no explanation.

User query: "{query}"
"""


class RAGRetriever:
    """
    Orchestrates both retrieval strategies against a shared vector store.

    Parameters
    ----------
    store   : NumpyVectorStore already populated with document embeddings
    embedder: LocalEmbedder used to embed queries
    gen_model_name: name passed to MockGenerativeModel (ignored in mock)
    """

    def __init__(
        self,
        store: NumpyVectorStore,
        embedder: LocalEmbedder,
        gen_model_name: str = "gemini-1.5-pro",
    ):
        self._store = store
        self._embedder = embedder
        self._gen_model = MockGenerativeModel(model_name=gen_model_name)

    # ------------------------------------------------------------------
    # Strategy A — raw vector search
    # ------------------------------------------------------------------

    def retrieve_raw(self, query: str, top_k: int = 3) -> List[SearchResult]:
        """
        Embed `query` directly and return the top-k closest chunks.
        """
        q_vec = self._embedder.embed_text(query)
        return self._store.similarity_search(q_vec, top_k=top_k)

    # ------------------------------------------------------------------
    # Strategy B — query expansion → vector search
    # ------------------------------------------------------------------

    def retrieve_expanded(self, query: str, top_k: int = 3) -> List[SearchResult]:
        """
        Expand `query` via GenerativeModel, then embed and retrieve.
        """
        prompt = EXPANSION_PROMPT_TEMPLATE.format(query=query)
        response = self._gen_model.generate_content(prompt)
        expanded_query = response.text
        q_vec = self._embedder.embed_text(expanded_query)
        results = self._store.similarity_search(q_vec, top_k=top_k)
        # Attach the expanded query to each result's metadata for reporting
        for r in results:
            r.metadata["expanded_query"] = expanded_query
        return results

    def get_expanded_query(self, query: str) -> str:
        """Return the expanded query string (useful for benchmarking reports)."""
        prompt = EXPANSION_PROMPT_TEMPLATE.format(query=query)
        return self._gen_model.generate_content(prompt).text
