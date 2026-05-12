# Context-Aware Retrieval Engine

Senior Gen AI Assessment — Semantic RAG & Vector Search  
**GCP Stack Focus** | Embeddings · Vector Databases · Retrieval Logic · Benchmarking

---

## Project Structure

```
rag_engine/
├── src/
│   ├── __init__.py          # Package exports
│   ├── dataset.py           # 10-paragraph technical corpus
│   ├── embeddings.py        # MockTextEmbeddingModel + LocalEmbedder
│   ├── vector_store.py      # NumpyVectorStore (cosine-similarity ANN)
│   ├── retrieval.py         # RAGRetriever — Strategy A & B + MockGenerativeModel
│   └── pipeline.py          # RAGPipeline orchestrator + benchmark runner
├── tests/
│   └── test_pipeline.py     # 36 pytest/unittest tests
├── generate_benchmark.py    # Emit retrieval_benchmark.md + .json
├── retrieval_benchmark.md   # ← required dev-evidence file
├── retrieval_benchmark.json # Machine-readable report
├── requirements.txt
└── README.md
```

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run tests
python -m pytest tests/ -v
# or, without pytest installed:
python -m unittest discover -s tests -p "test_*.py" -v

# 3. Generate benchmark report
python generate_benchmark.py

# 4. Inspect results
cat retrieval_benchmark.md
```

---

## Architecture

### Embedding Layer (`src/embeddings.py`)

| Class | Role |
|-------|------|
| `MockTextEmbeddingModel` | Mimics `vertexai.language_models.TextEmbeddingModel`. Deterministic hash-based 384-dim vectors with keyword-aware bias so semantic similarity is testable offline. |
| `LocalEmbedder` | Thin wrapper exposing `embed_text(str)` and `embed_batch(List[str])`. Swap the internal `_model` to the real Vertex AI SDK for production. |

### Vector Store (`src/vector_store.py`)

`NumpyVectorStore` implements cosine-similarity search via matrix multiplication on unit-normalised vectors:

```
scores = matrix @ query_unit_vec   # (n,) inner-product == cosine for unit vecs
```

Time complexity: **O(n · d)** — exact search, fine for corpora up to ~100 k chunks.  
For production, replace with **Vertex AI Vector Search** (see migration guide in the module and in `retrieval_benchmark.md`).

### Retrieval Strategies (`src/retrieval.py`)

#### Strategy A — Raw Vector Search
```
user query → embed → cosine search → top-k chunks
```

#### Strategy B — AI-Enhanced Retrieval (Query Expansion)
```
user query → MockGenerativeModel → expanded query → embed → cosine search → top-k chunks
```

`MockGenerativeModel` mimics `vertexai.generative_models.GenerativeModel`. It uses deterministic keyword-expansion rules so tests run without network access. In production, replace with the real `GenerativeModel("gemini-1.5-pro")`.

### Pipeline Orchestrator (`src/pipeline.py`)

```python
pipeline = RAGPipeline()
pipeline.ingest()                                     # embed + store corpus
results = pipeline.retrieve_raw("peak load", top_k=3)
report  = pipeline.run_benchmark(BENCHMARK_QUERIES)
```

---

## Similarity Metric: Cosine vs Euclidean

**We use cosine similarity.** Text embeddings encode semantic *direction*, not magnitude. Cosine similarity normalises for vector norm, making retrieval robust across documents of different lengths. Euclidean distance would penalise long documents unfairly.

Pre-normalising vectors to unit length means cosine similarity == inner product, which is what FAISS (`IndexFlatIP`) and Vertex AI Matching Engine (`COSINE_DISTANCE`) both expose natively.

---

## GCP Production Migration

1. **Embeddings** — swap `MockTextEmbeddingModel` for `vertexai.language_models.TextEmbeddingModel`; `LocalEmbedder` interface unchanged.
2. **Vector Store** — replace `NumpyVectorStore` with Vertex AI Vector Search (Matching Engine); see detailed code snippets in `src/vector_store.py`.
3. **Query Expansion** — replace `MockGenerativeModel` with `vertexai.generative_models.GenerativeModel("gemini-1.5-pro")`; `RAGRetriever` interface unchanged.

---

## Running Tests

```bash
# Full suite (36 tests)
python -m unittest discover -s tests -p "test_*.py" -v

# With pytest (if installed)
pytest tests/ -v --tb=short
```

Coverage includes: embedding shape/determinism/unit-norm, vector store CRUD + persistence + cosine bounds, GCP SDK mocking via `unittest.mock.patch`, end-to-end pipeline ingestion/retrieval, and benchmark JSON serialisability.

---

## Requirements

```
numpy>=1.24
scipy>=1.10        # optional, for future ANN benchmarks
sentence-transformers>=2.2  # optional: drop-in replacement for MockTextEmbeddingModel
faiss-cpu>=1.7              # optional: drop-in replacement for NumpyVectorStore
pytest>=7.0
```

> **Note:** The core pipeline runs with **numpy only** (no sentence-transformers or faiss required). Mock embeddings are deterministic and sufficient for integration/unit testing. Install sentence-transformers and faiss-cpu to use real models in production mode.
