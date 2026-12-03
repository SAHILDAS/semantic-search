# SemanticSearch

**Project 03/25 · AI Engineering Challenge · Information Retrieval**

Search a document collection by exact terms or by meaning. SemanticSearch is a local dashboard for exploring what algorithms retrieve, understanding why passages rank where they do, and measuring retrieval quality. It runs on a CPU with open-source components and requires no paid API credentials.

| Workspace | What you can do |
|---|---|
| Overview and Guide | Load a synthetic corpus, follow a walkthrough, and learn where retrieval fits in a RAG pipeline |
| Collections | Upload TXT, Markdown, and text-based PDF documents, configure chunking, and inspect index status |
| Search and Comparison | Compare keyword, TF-IDF, BM25, exact semantic search with NumPy or FAISS, and BM25 + semantic hybrid search |
| Embedding Playground | Generate real local vectors and inspect cosine, dot product, Euclidean distance, and Manhattan distance |
| Evaluation | Run labeled queries, inspect relevance metrics and failed queries, and export a report |

![SemanticSearch overview with the synthetic sample corpus](docs/dashboard.png)

## Run on your machine

Requires Python 3.12, [uv](https://docs.astral.sh/uv/), and Node.js 24. The first setup downloads Python packages and about 91 MB of model weights. Uploaded documents and queries stay local.

```bash
git clone https://github.com/SAHILDAS/semantic-search.git
cd semantic-search
uv sync --project backend --locked --python 3.12
export HF_HOME="$PWD/.runtime/hf" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
backend/.venv/bin/python -m backend.app.embedding
backend/.venv/bin/python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

In a second terminal from the repository root:

```bash
npm --prefix frontend ci
npm --prefix frontend run dev
```

Open [the dashboard](http://127.0.0.1:5173). Choose **Load sample corpus**, then search for `AX-417` and try a paraphrase such as `How do I package software with its libraries?`. The API reference is available at [FastAPI Swagger UI](http://127.0.0.1:8000/docs).

See the [running guide](docs/RUNNING_INSTRUCTIONS.md) for Docker, tests, and offline operation. Use the [architecture guide](docs/ARCHITECTURE.md), [retrieval and AI notes](docs/AI_CONCEPTS.md), [evaluation report](docs/EVALUATION_REPORT.md), and [interview questions](docs/INTERVIEW_QUESTIONS.md) to work through the project.

## Architecture

```mermaid
flowchart LR
    A[React dashboard] --> B[FastAPI]
    B --> C[Extract and chunk text]
    C --> D[Local MiniLM encoder]
    D --> E[(SQLite passages and vectors)]
    B --> F[Collection-scoped retrieval]
    E --> F
    F --> G[BM25 and dense candidates]
    G --> H[Reciprocal Rank Fusion]
    F --> I[Labeled relevance evaluation]
```

Search terms and vectors describe related but different signals. BM25 rewards distinctive exact matches. A bi-encoder maps queries and passages into a common vector space. Hybrid retrieval combines the ranking positions from both methods.

## Use cases and direction

Use the app to explore engineering documentation, customer support, or internal product references. The same retrieve-and-inspect workflow can become the retrieval layer of DocuChat. Future extensions include cross-encoder reranking, multilingual search, approximate indexes such as HNSW, and optional deployment behind authentication.

The current app targets a single local user and small corpora. Dense retrieval uses an English model and PDF processing requires a text layer. See [known limits and trade-offs](docs/ARCHITECTURE.md).
