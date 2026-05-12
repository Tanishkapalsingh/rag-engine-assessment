"""
dataset.py
----------
Sample technical corpus used for RAG ingestion.
10 paragraphs covering distributed systems, load balancing, caching,
fault tolerance, and observability — typical enterprise platform topics.
"""

TECHNICAL_CORPUS = [
    {
        "id": "doc_001",
        "text": (
            "Peak load management is a critical concern for distributed systems. "
            "Auto-scaling groups monitor CPU utilization and request-queue depth "
            "to spin up additional compute nodes within seconds. Circuit breakers "
            "prevent cascade failures by halting traffic to unhealthy downstream "
            "services, while load balancers distribute requests across healthy "
            "replicas using weighted round-robin or least-connections algorithms."
        ),
    },
    {
        "id": "doc_002",
        "text": (
            "Horizontal scaling allows a platform to handle sudden traffic surges "
            "by adding more service instances behind a load balancer. Kubernetes "
            "Horizontal Pod Autoscaler (HPA) uses custom metrics from Prometheus "
            "to trigger scale-out events. Combined with pre-warming strategies, "
            "the system can absorb 10× normal traffic without user-visible latency "
            "spikes during high-demand windows."
        ),
    },
    {
        "id": "doc_003",
        "text": (
            "The vector database stores high-dimensional embedding vectors and "
            "supports approximate nearest-neighbour (ANN) search via HNSW or IVF "
            "indices. Cosine similarity is preferred over Euclidean distance for "
            "text embeddings because it is invariant to vector magnitude, making "
            "comparisons robust even when document lengths differ substantially."
        ),
    },
    {
        "id": "doc_004",
        "text": (
            "Retrieval-Augmented Generation (RAG) pipelines combine a retriever "
            "and a generative language model. The retriever fetches the top-k most "
            "semantically relevant chunks from a knowledge base, which are then "
            "injected into the model's context window as grounding information. "
            "This approach reduces hallucination and keeps responses anchored to "
            "verified source material."
        ),
    },
    {
        "id": "doc_005",
        "text": (
            "Query expansion improves retrieval recall by rewriting a short, "
            "ambiguous user query into a richer, embedding-friendly representation. "
            "A language model generates synonyms, related concepts, and hypothetical "
            "answer fragments. The expanded query vector captures more semantic "
            "dimensions, surfacing relevant chunks that the original terse query "
            "would have missed."
        ),
    },
    {
        "id": "doc_006",
        "text": (
            "Redis is commonly used as a distributed cache layer sitting in front "
            "of primary databases. Cache-aside patterns ensure that on a cache miss "
            "the application fetches data from the source of truth and populates "
            "the cache with a configurable TTL. This dramatically reduces read "
            "latency during peak traffic and protects the database from being "
            "overwhelmed by concurrent queries."
        ),
    },
    {
        "id": "doc_007",
        "text": (
            "Observability is achieved through the three pillars: metrics, logs, "
            "and distributed traces. Prometheus scrapes time-series metrics from "
            "service endpoints; structured logs are shipped to Elasticsearch via "
            "Fluentd; and OpenTelemetry propagates trace context across microservice "
            "boundaries. Dashboards in Grafana provide real-time visibility into "
            "system health and SLO compliance."
        ),
    },
    {
        "id": "doc_008",
        "text": (
            "Embedding models convert raw text into dense numeric vectors that "
            "capture semantic meaning. Models like sentence-transformers/all-MiniLM "
            "produce 384-dimensional vectors optimised for semantic textual "
            "similarity tasks. For production GCP deployments, Vertex AI's "
            "textembedding-gecko model offers managed, scalable embedding inference "
            "with low-latency online prediction endpoints."
        ),
    },
    {
        "id": "doc_009",
        "text": (
            "Fault tolerance in microservice architectures relies on retry logic "
            "with exponential back-off, idempotent API design, and saga patterns "
            "for distributed transactions. Health-check endpoints allow orchestrators "
            "like Kubernetes to detect and replace unhealthy pods automatically, "
            "ensuring the system self-heals without manual operator intervention "
            "during incident response."
        ),
    },
    {
        "id": "doc_010",
        "text": (
            "Data sharding partitions large datasets across multiple storage nodes "
            "to distribute both storage and query load. Consistent hashing minimises "
            "data movement when nodes are added or removed from the cluster. Combined "
            "with replication factors of 3, the system maintains high availability "
            "and durability even when individual nodes fail during peak operational "
            "periods."
        ),
    },
]
