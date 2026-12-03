# Architecture, storage, and trade-offs

SemanticSearch is a modular monolith. The React workspace uses versioned FastAPI endpoints. SQLAlchemy Core handles transactional SQLite storage. The encoder, ranking functions, and search service are independent enough to exercise with deterministic fixtures. OpenAPI describes request fields and response status codes at the local `/docs` endpoint.

## Ingestion and snapshot consistency

The API bounds upload size and extracted text before encoding. It processes UTF-8 text and Markdown as text, and PDFs as extracted page text. Chunk offsets are page-relative for PDFs and document-relative for text. Fixed and sentence-aware chunking use a word-count budget and overlap. The encoder tokenizer enforces the real model limit, reducing the chunk when necessary. Overlap can shrink when a tokenizer-bounded chunk is shorter than the configured target.

A transaction inserts the document and all chunks, then bumps the collection version. Collection ID and a SHA-256 hash provide a database uniqueness guarantee. Deleting a document cascades to its chunks and increments the version in the same transaction. Search obtains rows and collection metadata inside one read transaction. Cached FAISS indices use collection ID, version, and filter scope as their key. Index positions correspond to rows sorted by stable chunk ID. Eight in-memory entries bound cache growth by number of indices. Restart reconstructs an index from stored vectors.

```mermaid
erDiagram
    COLLECTION ||--o{ DOCUMENT : contains
    DOCUMENT ||--o{ CHUNK : splits_into
    COLLECTION {
        int id PK
        string name
        string fingerprint
        int dimension
        int version
    }
    DOCUMENT {
        int id PK
        int collection_id FK
        string name
        string content_hash
        int chunk_count
    }
    CHUNK {
        int id PK
        int document_id FK
        int sequence
        string content
        int token_count
        bytes vector
    }
    EVALUATION {
        int id PK
        string created_at
        json report
    }
```

The FAISS index is derived data, so status and rebuild timing belong to the current index instance. Evaluation rows store a JSON report with per-query metrics and results. SQLite fits a small local workload and simplifies setup. PostgreSQL with pgvector could keep vectors and search filters in one database for shared use.

## Retrieval and scope

Keyword counts distinct matched query tokens. TF-IDF uses scikit-learn with a shared lexical tokenizer. BM25 uses positive smoothed IDF, `k1=1.5`, and `b=0.75`. Lexical scores use the selected corpus scope. Dense search encodes the query once per method and ranks normalized vectors by cosine through FAISS or NumPy. The Euclidean and Manhattan alternatives use NumPy and rank ascending distance. RRF fuses independently ranked lists and returns both component ranks.

The app optimizes for inspectable rankings on a small corpus. Both dense implementations scan the scoped vectors, candidate lists use deterministic tie-breaking by chunk ID, and lexical statistics are computed from the selected passages per request. Benchmark timing includes query encoding for dense methods and excludes HTTP transfer. Evaluation collapses chunks to documents after candidate retrieval. A dense model can place semantically related contradictions near each other, and the English model may perform poorly in other languages or specialized domains.

The upload limit is 8 MiB, with limits on PDF pages, extracted text, chunks, and supported MIME-independent file extensions. The API renders text in the browser without interpreting HTML and writes no uploaded source file to disk. Extracted passages and vectors remain in the local database after ingestion. Local single-user operation assumes the user controls the machine. Authentication, OCR, multi-collection queries, cross-encoder reranking, approximate search, and external connectors are future work.
