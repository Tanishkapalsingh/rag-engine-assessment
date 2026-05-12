# Retrieval Benchmark: Strategy A vs Strategy B

## Overview

| Metric | Value |
|--------|-------|
| Corpus size | 10 documents |
| Queries benchmarked | 3 |
| Top-k per query | 3 |
| Avg latency — Strategy A | 0.25 ms |
| Avg latency — Strategy B | 0.18 ms |

---

## Strategy Descriptions

**Strategy A — Raw Vector Search**
The user query is embedded directly using `MockTextEmbeddingModel`
(mimicking `vertexai.language_models.TextEmbeddingModel.get_embeddings()`).
The resulting vector is compared against all stored document embeddings
via cosine similarity and the top-k chunks are returned.

**Strategy B — AI-Enhanced Retrieval (Query Expansion)**
Before embedding, the user query is passed to `MockGenerativeModel`
(mimicking `vertexai.generative_models.GenerativeModel.generate_content()`).
The model rewrites the query into a verbose, keyword-rich string that
captures synonyms, related concepts, and hypothetical answer fragments.
The expanded string is then embedded and searched in the same store.

---

## Similarity Metric: Cosine vs Euclidean

**Choice: Cosine Similarity**

Text embeddings encode semantic *direction*, not magnitude. Two passages
may differ in length, causing their raw L2 norms to differ substantially,
even if they cover the same topic. Cosine similarity normalises for
magnitude (`cos θ = a·b / (‖a‖ ‖b‖)`), making it robust to this
asymmetry. Pre-normalising vectors to unit length converts the
inner-product search (used by FAISS and Vertex AI Matching Engine) to
cosine similarity at zero extra cost.

**Euclidean distance** would be appropriate when vector magnitude carries
semantic meaning (e.g., audio feature spaces), but for NLP it typically
degrades retrieval quality.

---

## Per-Query Results

### Query 1: `How does the system handle peak load?`

**Expanded query (Strategy B input):**
> How does the system handle peak load? peak load traffic surge auto-scaling high concurrency request volume throughput capacity planning load balancing horizontal scaling replicas manage process orchestrate distribute route traffic requests platform distributed architecture microservices infrastructure cluster

#### Strategy A — Raw Vector Search

| Rank | Doc ID | Score | Preview |
|------|--------|-------|---------|
| 1 | doc_001 | 0.0898 | Peak load management is a critical concern for distributed systems. Auto-scaling groups monitor CPU utilization and requ… |
| 2 | doc_008 | 0.086 | Embedding models convert raw text into dense numeric vectors that capture semantic meaning. Models like sentence-transfo… |
| 3 | doc_005 | 0.0847 | Query expansion improves retrieval recall by rewriting a short, ambiguous user query into a richer, embedding-friendly r… |

*Latency: 0.43 ms*

#### Strategy B — AI-Enhanced Retrieval

| Rank | Doc ID | Score | Preview |
|------|--------|-------|---------|
| 1 | doc_009 | 0.1037 | Fault tolerance in microservice architectures relies on retry logic with exponential back-off, idempotent API design, an… |
| 2 | doc_010 | 0.0602 | Data sharding partitions large datasets across multiple storage nodes to distribute both storage and query load. Consist… |
| 3 | doc_002 | 0.0533 | Horizontal scaling allows a platform to handle sudden traffic surges by adding more service instances behind a load bala… |

*Latency: 0.25 ms*

#### Analysis

| Metric | Value |
|--------|-------|
| Overlapping docs (A ∩ B) | 0 / 3 |
| Unique to A | doc_001, doc_005, doc_008 |
| Unique to B | doc_002, doc_009, doc_010 |
| Top-1 result changed? | Yes ✓ |

---

### Query 2: `What similarity metric is used for vector search and why?`

**Expanded query (Strategy B input):**
> What similarity metric is used for vector search and why?

#### Strategy A — Raw Vector Search

| Rank | Doc ID | Score | Preview |
|------|--------|-------|---------|
| 1 | doc_008 | 0.1054 | Embedding models convert raw text into dense numeric vectors that capture semantic meaning. Models like sentence-transfo… |
| 2 | doc_009 | 0.0468 | Fault tolerance in microservice architectures relies on retry logic with exponential back-off, idempotent API design, an… |
| 3 | doc_001 | 0.0242 | Peak load management is a critical concern for distributed systems. Auto-scaling groups monitor CPU utilization and requ… |

*Latency: 0.2 ms*

#### Strategy B — AI-Enhanced Retrieval

| Rank | Doc ID | Score | Preview |
|------|--------|-------|---------|
| 1 | doc_008 | 0.1054 | Embedding models convert raw text into dense numeric vectors that capture semantic meaning. Models like sentence-transfo… |
| 2 | doc_009 | 0.0468 | Fault tolerance in microservice architectures relies on retry logic with exponential back-off, idempotent API design, an… |
| 3 | doc_001 | 0.0242 | Peak load management is a critical concern for distributed systems. Auto-scaling groups monitor CPU utilization and requ… |

*Latency: 0.16 ms*

#### Analysis

| Metric | Value |
|--------|-------|
| Overlapping docs (A ∩ B) | 3 / 3 |
| Unique to A | — |
| Unique to B | — |
| Top-1 result changed? | No |

---

### Query 3: `How does query expansion improve retrieval quality?`

**Expanded query (Strategy B input):**
> How does query expansion improve retrieval quality? fetch search lookup query semantic similarity vector nearest-neighbour

#### Strategy A — Raw Vector Search

| Rank | Doc ID | Score | Preview |
|------|--------|-------|---------|
| 1 | doc_002 | 0.0686 | Horizontal scaling allows a platform to handle sudden traffic surges by adding more service instances behind a load bala… |
| 2 | doc_005 | 0.0571 | Query expansion improves retrieval recall by rewriting a short, ambiguous user query into a richer, embedding-friendly r… |
| 3 | doc_009 | 0.0462 | Fault tolerance in microservice architectures relies on retry logic with exponential back-off, idempotent API design, an… |

*Latency: 0.14 ms*

#### Strategy B — AI-Enhanced Retrieval

| Rank | Doc ID | Score | Preview |
|------|--------|-------|---------|
| 1 | doc_005 | 0.0881 | Query expansion improves retrieval recall by rewriting a short, ambiguous user query into a richer, embedding-friendly r… |
| 2 | doc_004 | 0.0822 | Retrieval-Augmented Generation (RAG) pipelines combine a retriever and a generative language model. The retriever fetche… |
| 3 | doc_003 | 0.0437 | The vector database stores high-dimensional embedding vectors and supports approximate nearest-neighbour (ANN) search vi… |

*Latency: 0.15 ms*

#### Analysis

| Metric | Value |
|--------|-------|
| Overlapping docs (A ∩ B) | 1 / 3 |
| Unique to A | doc_002, doc_009 |
| Unique to B | doc_003, doc_004 |
| Top-1 result changed? | Yes ✓ |

---

## Vertex AI Vector Search — Production Migration Guide

To migrate from `NumpyVectorStore` to Vertex AI Vector Search (Matching Engine):

1. **Create an Index** (one-time, or triggered by CI/CD on corpus update)
   ```python
   from google.cloud import aiplatform
   aiplatform.init(project='my-project', location='us-central1')
   index = aiplatform.MatchingEngineIndex.create_tree_ah_index(
       display_name='rag-index',
       contents_delta_uri='gs://my-bucket/embeddings/',
       dimensions=384,
       approximate_neighbors_count=150,
       distance_measure_type='COSINE_DISTANCE',
   )
   ```

2. **Deploy to an IndexEndpoint**
   ```python
   endpoint = aiplatform.MatchingEngineIndexEndpoint.create(
       display_name='rag-endpoint', public_endpoint_enabled=True)
   endpoint.deploy_index(index=index, deployed_index_id='rag_v1')
   ```

3. **Query at runtime** (replace `NumpyVectorStore.similarity_search`)
   ```python
   response = endpoint.find_neighbors(
       deployed_index_id='rag_v1',
       queries=[query_vector.tolist()],
       num_neighbors=top_k,
   )
   ```

4. **Swap the embedder** — replace `MockTextEmbeddingModel` with the real
   `vertexai.language_models.TextEmbeddingModel`; the `LocalEmbedder`
   interface (`embed_text`, `embed_batch`) stays identical.

**Key advantages of Vertex AI Vector Search:**
- Sub-linear ANN query time (HNSW/ScaNN) at billion-vector scale.
- Managed streaming upsert via GCS → Index update jobs.
- IAM-controlled access; VPC Service Controls integration.
- No index rebuild on your machines; SLA-backed availability.

---

*Generated by `generate_benchmark.py` — Confidential Assessment, Gen AI Engineering Team.*