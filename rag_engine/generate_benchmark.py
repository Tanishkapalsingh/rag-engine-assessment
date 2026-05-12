"""
generate_benchmark.py
---------------------
Run the pipeline and emit:
  - retrieval_benchmark.json  (machine-readable full report)
  - retrieval_benchmark.md    (human-readable comparison report)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.pipeline import BENCHMARK_QUERIES, RAGPipeline

# ---------------------------------------------------------------------------
# Build report
# ---------------------------------------------------------------------------

pipeline = RAGPipeline()
n = pipeline.ingest()
print(f"Ingested {n} documents.")

report = pipeline.run_benchmark(BENCHMARK_QUERIES, top_k=3)

# Save JSON
json_path = Path("retrieval_benchmark.json")
json_path.write_text(json.dumps(report, indent=2))
print(f"Saved → {json_path}")


# ---------------------------------------------------------------------------
# Render Markdown
# ---------------------------------------------------------------------------

def make_markdown(report: dict) -> str:
    s = report["summary"]
    lines = [
        "# Retrieval Benchmark: Strategy A vs Strategy B",
        "",
        "## Overview",
        "",
        f"| Metric | Value |",
        f"|--------|-------|",
        f"| Corpus size | {s['corpus_size']} documents |",
        f"| Queries benchmarked | {s['total_queries']} |",
        f"| Top-k per query | {s['top_k']} |",
        f"| Avg latency — Strategy A | {s['avg_latency_a_ms']} ms |",
        f"| Avg latency — Strategy B | {s['avg_latency_b_ms']} ms |",
        "",
        "---",
        "",
        "## Strategy Descriptions",
        "",
        "**Strategy A — Raw Vector Search**",
        "The user query is embedded directly using `MockTextEmbeddingModel`",
        "(mimicking `vertexai.language_models.TextEmbeddingModel.get_embeddings()`).",
        "The resulting vector is compared against all stored document embeddings",
        "via cosine similarity and the top-k chunks are returned.",
        "",
        "**Strategy B — AI-Enhanced Retrieval (Query Expansion)**",
        "Before embedding, the user query is passed to `MockGenerativeModel`",
        "(mimicking `vertexai.generative_models.GenerativeModel.generate_content()`).",
        "The model rewrites the query into a verbose, keyword-rich string that",
        "captures synonyms, related concepts, and hypothetical answer fragments.",
        "The expanded string is then embedded and searched in the same store.",
        "",
        "---",
        "",
        "## Similarity Metric: Cosine vs Euclidean",
        "",
        "**Choice: Cosine Similarity**",
        "",
        "Text embeddings encode semantic *direction*, not magnitude. Two passages",
        "may differ in length, causing their raw L2 norms to differ substantially,",
        "even if they cover the same topic. Cosine similarity normalises for",
        "magnitude (`cos θ = a·b / (‖a‖ ‖b‖)`), making it robust to this",
        "asymmetry. Pre-normalising vectors to unit length converts the",
        "inner-product search (used by FAISS and Vertex AI Matching Engine) to",
        "cosine similarity at zero extra cost.",
        "",
        "**Euclidean distance** would be appropriate when vector magnitude carries",
        "semantic meaning (e.g., audio feature spaces), but for NLP it typically",
        "degrades retrieval quality.",
        "",
        "---",
        "",
        "## Per-Query Results",
        "",
    ]

    for i, entry in enumerate(report["results"], 1):
        lines += [
            f"### Query {i}: `{entry['query']}`",
            "",
            f"**Expanded query (Strategy B input):**",
            f"> {entry['expanded_query']}",
            "",
            "#### Strategy A — Raw Vector Search",
            "",
            "| Rank | Doc ID | Score | Preview |",
            "|------|--------|-------|---------|",
        ]
        for r in entry["strategy_a"]["results"]:
            preview = r["text_preview"].replace("|", "\\|")
            lines.append(f"| {r['rank']} | {r['doc_id']} | {r['score']} | {preview} |")

        lines += [
            "",
            f"*Latency: {entry['strategy_a']['latency_ms']} ms*",
            "",
            "#### Strategy B — AI-Enhanced Retrieval",
            "",
            "| Rank | Doc ID | Score | Preview |",
            "|------|--------|-------|---------|",
        ]
        for r in entry["strategy_b"]["results"]:
            preview = r["text_preview"].replace("|", "\\|")
            lines.append(f"| {r['rank']} | {r['doc_id']} | {r['score']} | {preview} |")

        an = entry["analysis"]
        lines += [
            "",
            f"*Latency: {entry['strategy_b']['latency_ms']} ms*",
            "",
            "#### Analysis",
            "",
            f"| Metric | Value |",
            f"|--------|-------|",
            f"| Overlapping docs (A ∩ B) | {an['overlapping_docs']} / 3 |",
            f"| Unique to A | {', '.join(an['unique_to_a']) or '—'} |",
            f"| Unique to B | {', '.join(an['unique_to_b']) or '—'} |",
            f"| Top-1 result changed? | {'Yes ✓' if an['top1_changed'] else 'No'} |",
            "",
            "---",
            "",
        ]

    lines += [
        "## Vertex AI Vector Search — Production Migration Guide",
        "",
        "To migrate from `NumpyVectorStore` to Vertex AI Vector Search (Matching Engine):",
        "",
        "1. **Create an Index** (one-time, or triggered by CI/CD on corpus update)",
        "   ```python",
        "   from google.cloud import aiplatform",
        "   aiplatform.init(project='my-project', location='us-central1')",
        "   index = aiplatform.MatchingEngineIndex.create_tree_ah_index(",
        "       display_name='rag-index',",
        "       contents_delta_uri='gs://my-bucket/embeddings/',",
        "       dimensions=384,",
        "       approximate_neighbors_count=150,",
        "       distance_measure_type='COSINE_DISTANCE',",
        "   )",
        "   ```",
        "",
        "2. **Deploy to an IndexEndpoint**",
        "   ```python",
        "   endpoint = aiplatform.MatchingEngineIndexEndpoint.create(",
        "       display_name='rag-endpoint', public_endpoint_enabled=True)",
        "   endpoint.deploy_index(index=index, deployed_index_id='rag_v1')",
        "   ```",
        "",
        "3. **Query at runtime** (replace `NumpyVectorStore.similarity_search`)",
        "   ```python",
        "   response = endpoint.find_neighbors(",
        "       deployed_index_id='rag_v1',",
        "       queries=[query_vector.tolist()],",
        "       num_neighbors=top_k,",
        "   )",
        "   ```",
        "",
        "4. **Swap the embedder** — replace `MockTextEmbeddingModel` with the real",
        "   `vertexai.language_models.TextEmbeddingModel`; the `LocalEmbedder`",
        "   interface (`embed_text`, `embed_batch`) stays identical.",
        "",
        "**Key advantages of Vertex AI Vector Search:**",
        "- Sub-linear ANN query time (HNSW/ScaNN) at billion-vector scale.",
        "- Managed streaming upsert via GCS → Index update jobs.",
        "- IAM-controlled access; VPC Service Controls integration.",
        "- No index rebuild on your machines; SLA-backed availability.",
        "",
        "---",
        "",
        "*Generated by `generate_benchmark.py` — Confidential Assessment, Gen AI Engineering Team.*",
    ]

    return "\n".join(lines)


md_text = make_markdown(report)
md_path = Path("retrieval_benchmark.md")
md_path.write_text(md_text)
print(f"Saved → {md_path}")
print("\nDone. Summary:")
print(f"  Queries : {report['summary']['total_queries']}")
print(f"  Corpus  : {report['summary']['corpus_size']} docs")
print(f"  Avg A   : {report['summary']['avg_latency_a_ms']} ms")
print(f"  Avg B   : {report['summary']['avg_latency_b_ms']} ms")
