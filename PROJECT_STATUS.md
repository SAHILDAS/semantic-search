# Project status

Version 0.1.0 implements the approved local MVP. The application runs on Python 3.12 and Node 24 with SQLite, MiniLM, NumPy, FAISS CPU, FastAPI, and React. The dashboard uses local CSS theme tokens and Lucide icons.

| Phase | Delivered | Suggested commit |
|---|---|---|
| 0 · Plan | Approved architecture, engine, scope, and model | `docs: define SemanticSearch MVP` |
| 1 · Experiments | Vector math, TF-IDF, BM25, RRF, relevance metrics, and real embedding examples | `feat: add retrieval fundamentals experiments` |
| 2 · Ingestion | Alembic migration, versioned SQLite storage, validated uploads and chunk offsets | `feat: add durable document ingestion` |
| 3 · Retrieval | Scoped lexical, dense, and hybrid ranking, exact NumPy reference, FAISS rebuild | `feat: add scoped hybrid retrieval` |
| 4 · Dashboard | Responsive light and dark workspace, guide, results inspector, and embedding lab | `feat: add the retrieval dashboard` |
| 5 · Evaluation | Labeled corpus, saved comparisons, per-query failures, JSON exports, measured report | `feat: add retrieval evaluation` |
| 6 · Verification | Tests, locked dependencies, Compose, and GitHub Actions workflow | `test: verify the local retrieval workflow` |
| 7 · Portfolio | README, setup and architecture guides, screenshot, learning notes, and 52 interview questions | `docs: prepare the SemanticSearch portfolio` |

## Verification

- Five backend tests passed with the actual MiniLM workflow enabled. Deterministic fixtures cover the remaining workflow and metric checks.
- Three Vitest tests passed. The TypeScript and Vite production build succeeded.
- The standalone fundamentals experiments and Ruff checks passed.
- All six benchmark methods ran on the pinned pretrained model. [Measured results](docs/EVALUATION_REPORT.md)

- Desktop and mobile Chromium checks passed for upload, search, comparison, embedding preview, evaluation export, and theme switching.
- Compose built both images and served the dashboard, API health response, and sample ingestion using the cached real model in an isolated smoke test.

## Deferred scope

PCA visualization, approximate vector indexes, cross-encoder reranking, multilingual models, OCR, authentication, and public app hosting remain future work. The repository contains a local single-user application and a synthetic demonstration corpus.

The initial public release combines the phases in one commit, `feat: build SemanticSearch retrieval workspace`.
