"""
tests/test_pipeline.py
----------------------
Pytest suite covering:
  - MockTextEmbeddingModel (embedding shape, determinism, unit-norm)
  - NumpyVectorStore (add, search, persistence)
  - MockGenerativeModel (prompt extraction, keyword expansion)
  - RAGRetriever Strategy A and Strategy B
  - RAGPipeline end-to-end (ingest + retrieve + benchmark)
  - Mocking the GCP SDK interfaces via unittest.mock
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

# Ensure the project root is on sys.path when running from repo root
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.dataset import TECHNICAL_CORPUS
from src.embeddings import LocalEmbedder, MockTextEmbeddingModel
from src.pipeline import BENCHMARK_QUERIES, RAGPipeline
from src.retrieval import MockGenerativeModel, RAGRetriever
from src.vector_store import NumpyVectorStore, SearchResult


# ===========================================================================
# Embedding tests
# ===========================================================================

class TestMockTextEmbeddingModel(unittest.TestCase):
    def setUp(self):
        self.model = MockTextEmbeddingModel.from_pretrained("textembedding-gecko@003")

    def test_single_embedding_shape(self):
        result = self.model.get_embeddings(["hello world"])
        self.assertEqual(len(result), 1)
        self.assertEqual(len(result[0].values), MockTextEmbeddingModel.EMBEDDING_DIM)

    def test_batch_embedding_shape(self):
        texts = ["hello", "world", "foo bar"]
        result = self.model.get_embeddings(texts)
        self.assertEqual(len(result), 3)
        for emb in result:
            self.assertEqual(len(emb.values), MockTextEmbeddingModel.EMBEDDING_DIM)

    def test_determinism(self):
        """Same text must always produce the same embedding."""
        text = "How does the system handle peak load?"
        v1 = self.model.get_embeddings([text])[0].values
        v2 = self.model.get_embeddings([text])[0].values
        np.testing.assert_array_equal(v1, v2)

    def test_unit_norm(self):
        """Output vectors must be unit-length (required for cosine search)."""
        for text in ["peak load", "cache layer", "vector database"]:
            vec = np.array(self.model.get_embeddings([text])[0].values)
            norm = np.linalg.norm(vec)
            self.assertAlmostEqual(norm, 1.0, places=5)

    def test_different_texts_produce_different_vectors(self):
        texts = ["peak load auto-scaling", "redis cache ttl"]
        v1 = np.array(self.model.get_embeddings([texts[0]])[0].values)
        v2 = np.array(self.model.get_embeddings([texts[1]])[0].values)
        self.assertFalse(np.allclose(v1, v2))


class TestLocalEmbedder(unittest.TestCase):
    def setUp(self):
        self.embedder = LocalEmbedder()

    def test_embed_text_shape(self):
        vec = self.embedder.embed_text("test query")
        self.assertEqual(vec.shape, (384,))

    def test_embed_batch_shape(self):
        texts = ["a", "b", "c"]
        mat = self.embedder.embed_batch(texts)
        self.assertEqual(mat.shape, (3, 384))

    def test_embed_text_dtype(self):
        vec = self.embedder.embed_text("foo")
        self.assertEqual(vec.dtype, np.float32)


# ===========================================================================
# Vector store tests
# ===========================================================================

class TestNumpyVectorStore(unittest.TestCase):
    def _make_store(self, n: int = 5) -> NumpyVectorStore:
        store = NumpyVectorStore(embedding_dim=8)
        rng = np.random.default_rng(42)
        embeddings = rng.standard_normal((n, 8)).astype(np.float32)
        doc_ids = [f"doc_{i:03d}" for i in range(n)]
        texts = [f"Document number {i}" for i in range(n)]
        store.add_documents(doc_ids, texts, embeddings)
        return store

    def test_len_after_insert(self):
        store = self._make_store(7)
        self.assertEqual(len(store), 7)

    def test_search_returns_top_k(self):
        store = self._make_store(10)
        q = np.random.default_rng(0).standard_normal(8).astype(np.float32)
        results = store.similarity_search(q, top_k=3)
        self.assertEqual(len(results), 3)

    def test_search_scores_descending(self):
        store = self._make_store(10)
        q = np.random.default_rng(1).standard_normal(8).astype(np.float32)
        results = store.similarity_search(q, top_k=5)
        scores = [r.score for r in results]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_search_result_type(self):
        store = self._make_store(5)
        q = np.random.default_rng(2).standard_normal(8).astype(np.float32)
        results = store.similarity_search(q, top_k=2)
        for r in results:
            self.assertIsInstance(r, SearchResult)
            self.assertIsInstance(r.score, float)
            self.assertIsInstance(r.doc_id, str)
            self.assertIsInstance(r.text, str)

    def test_cosine_similarity_bounds(self):
        """Cosine similarity must be in [-1, 1]."""
        store = self._make_store(10)
        q = np.random.default_rng(3).standard_normal(8).astype(np.float32)
        for r in store.similarity_search(q, top_k=10):
            self.assertGreaterEqual(r.score, -1.01)
            self.assertLessEqual(r.score, 1.01)

    def test_empty_store_returns_empty(self):
        store = NumpyVectorStore(embedding_dim=8)
        q = np.zeros(8, dtype=np.float32)
        results = store.similarity_search(q, top_k=3)
        self.assertEqual(results, [])

    def test_upsert_does_not_duplicate(self):
        store = NumpyVectorStore(embedding_dim=8)
        rng = np.random.default_rng(42)
        emb1 = rng.standard_normal((1, 8)).astype(np.float32)
        emb2 = rng.standard_normal((1, 8)).astype(np.float32)
        store.add_documents(["doc_a"], ["text a"], emb1)
        store.add_documents(["doc_a"], ["text a v2"], emb2)
        self.assertEqual(len(store), 1)

    def test_persistence_round_trip(self):
        store = self._make_store(5)
        with tempfile.TemporaryDirectory() as tmpdir:
            store.save(tmpdir)
            loaded = NumpyVectorStore.load(tmpdir, embedding_dim=8)
        self.assertEqual(len(loaded), 5)
        # Same doc ids
        self.assertEqual(
            {d.doc_id for d in store._docs},
            {d.doc_id for d in loaded._docs},
        )


# ===========================================================================
# Mock GenerativeModel tests
# ===========================================================================

class TestMockGenerativeModel(unittest.TestCase):
    def setUp(self):
        self.model = MockGenerativeModel()

    def test_returns_response_with_text(self):
        resp = self.model.generate_content('User query: "peak load"')
        self.assertIsInstance(resp.text, str)
        self.assertGreater(len(resp.text), 0)

    def test_expansion_includes_original_query(self):
        query = "How does the system handle peak load?"
        prompt = f'User query: "{query}"'
        resp = self.model.generate_content(prompt)
        self.assertIn("peak load", resp.text.lower())

    def test_expansion_adds_keywords(self):
        prompt = 'User query: "peak load traffic"'
        resp = self.model.generate_content(prompt)
        # Should include expansion terms
        self.assertTrue(
            any(kw in resp.text.lower() for kw in ["auto-scaling", "load balancing", "scale"]),
            f"Expected scaling keywords in expanded query. Got: {resp.text}",
        )

    def test_determinism(self):
        prompt = 'User query: "vector database"'
        r1 = self.model.generate_content(prompt).text
        r2 = self.model.generate_content(prompt).text
        self.assertEqual(r1, r2)


# ===========================================================================
# Retriever tests (with GCP SDK mocking)
# ===========================================================================

class TestRAGRetriever(unittest.TestCase):
    def setUp(self):
        self.embedder = LocalEmbedder()
        corpus = TECHNICAL_CORPUS[:5]
        texts = [d["text"] for d in corpus]
        doc_ids = [d["id"] for d in corpus]
        embeddings = self.embedder.embed_batch(texts)
        self.store = NumpyVectorStore(embedding_dim=384)
        self.store.add_documents(doc_ids, texts, embeddings)
        self.retriever = RAGRetriever(store=self.store, embedder=self.embedder)

    def test_retrieve_raw_returns_list(self):
        results = self.retriever.retrieve_raw("peak load auto-scaling", top_k=3)
        self.assertIsInstance(results, list)
        self.assertLessEqual(len(results), 3)

    def test_retrieve_expanded_returns_list(self):
        results = self.retriever.retrieve_expanded("peak load", top_k=3)
        self.assertIsInstance(results, list)
        self.assertLessEqual(len(results), 3)

    def test_expanded_metadata_contains_query(self):
        results = self.retriever.retrieve_expanded("cache layer", top_k=2)
        for r in results:
            self.assertIn("expanded_query", r.metadata)

    @patch("src.retrieval.MockGenerativeModel")
    def test_mocking_gcp_generative_model(self, MockGenModel):
        """Verify MockGenerativeModel is injectable (simulates real SDK mock)."""
        fake_instance = MagicMock()
        fake_instance.generate_content.return_value = MagicMock(
            text="expanded: auto-scaling load balancing replicas peak traffic"
        )
        MockGenModel.return_value = fake_instance

        model = MockGenModel(model_name="gemini-1.5-pro")
        resp = model.generate_content("User query: peak load")
        self.assertIn("auto-scaling", resp.text)
        model.generate_content.assert_called_once()

    @patch("src.embeddings.MockTextEmbeddingModel.get_embeddings")
    def test_mocking_gcp_embedding_model(self, mock_get_embeddings):
        """Verify MockTextEmbeddingModel is injectable (simulates real SDK mock)."""
        from src.embeddings import _MockTextEmbedding

        fake_vec = [0.1] * 384
        mock_get_embeddings.return_value = [_MockTextEmbedding(fake_vec)]

        embedder = LocalEmbedder()
        vec = embedder.embed_text("some query")
        self.assertEqual(len(vec), 384)
        mock_get_embeddings.assert_called_once()


# ===========================================================================
# Full pipeline tests
# ===========================================================================

class TestRAGPipeline(unittest.TestCase):
    def setUp(self):
        self.pipeline = RAGPipeline()
        self.pipeline.ingest()

    def test_ingest_returns_count(self):
        pipeline = RAGPipeline()
        n = pipeline.ingest()
        self.assertEqual(n, len(TECHNICAL_CORPUS))

    def test_retrieve_raw_before_ingest_raises(self):
        pipeline = RAGPipeline()
        with self.assertRaises(RuntimeError):
            pipeline.retrieve_raw("test")

    def test_retrieve_raw_correct_number(self):
        results = self.pipeline.retrieve_raw("peak load", top_k=3)
        self.assertEqual(len(results), 3)

    def test_retrieve_expanded_correct_number(self):
        results = self.pipeline.retrieve_expanded("peak load", top_k=3)
        self.assertEqual(len(results), 3)

    def test_benchmark_structure(self):
        report = self.pipeline.run_benchmark(BENCHMARK_QUERIES, top_k=3)
        self.assertIn("summary", report)
        self.assertIn("results", report)
        self.assertEqual(report["summary"]["total_queries"], len(BENCHMARK_QUERIES))

    def test_benchmark_per_query_structure(self):
        report = self.pipeline.run_benchmark([BENCHMARK_QUERIES[0]], top_k=3)
        entry = report["results"][0]
        for key in ("query", "expanded_query", "strategy_a", "strategy_b", "analysis"):
            self.assertIn(key, entry, f"Missing key: {key}")

    def test_benchmark_strategy_a_has_results(self):
        report = self.pipeline.run_benchmark([BENCHMARK_QUERIES[0]])
        self.assertGreater(len(report["results"][0]["strategy_a"]["results"]), 0)

    def test_benchmark_strategy_b_has_results(self):
        report = self.pipeline.run_benchmark([BENCHMARK_QUERIES[0]])
        self.assertGreater(len(report["results"][0]["strategy_b"]["results"]), 0)

    def test_benchmark_json_serialisable(self):
        report = self.pipeline.run_benchmark(BENCHMARK_QUERIES)
        # Should not raise
        json_str = json.dumps(report)
        self.assertIsInstance(json_str, str)

    def test_retrieve_peak_load_returns_relevant_doc(self):
        """doc_001 is the most on-topic for peak load queries."""
        results = self.pipeline.retrieve_raw("How does the system handle peak load?", top_k=3)
        doc_ids = [r.doc_id for r in results]
        self.assertIn("doc_001", doc_ids, f"Expected doc_001 in results, got {doc_ids}")

    def test_retrieve_vector_db_query(self):
        """doc_003 covers vector DB / cosine similarity."""
        results = self.pipeline.retrieve_raw("cosine similarity vector database", top_k=3)
        doc_ids = [r.doc_id for r in results]
        self.assertIn("doc_003", doc_ids, f"Expected doc_003 in results, got {doc_ids}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
