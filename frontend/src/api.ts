export type Collection = {
  id: number; name: string; description: string; fingerprint: string;
  dimension: number; version: number; documents: number; chunks: number;
}
export type DocumentRecord = { id: number; name: string; chunk_count: number; size: number; file_type: string }
export type Hit = {
  id: number; document_id: number; document_name: string; sequence: number;
  content: string; page: number | null; token_count: number; char_start: number;
  char_end: number; rank: number; score: number; matched_terms: string[];
  lexical_rank: number | null; semantic_rank: number | null;
}
export type Run = {
  method: string; score_type: string; results: Hit[]; duration_ms: number; corpus_version: number
}
export type Compare = { runs: Run[]; shared_chunks: number }
export type Index = { type: string; status: string; version: number; vectors: number; dimension: number; duration_ms: number }
export type Embeddings = {
  fingerprint: string; dimension: number; duration_ms: number;
  vectors: { text: string; preview: number[]; magnitude: number; normalized: boolean }[];
  similarity: Record<string, number | null>
}
export type Evaluation = {
  id: number; created_at: string; report: {
    dataset: string; model: string; top_k: number; corpus_documents: number; index_build_ms: number;
    runs: {
      method: string; metrics: Record<string, number | null>; average_ms: number; p95_ms: number | null;
      queries: { query: string; retrieved: string[]; judgments: Record<string, number>; metrics: Record<string, number | null> }[]
    }[]
  }
}
export const methods = {
  hybrid: 'Hybrid · RRF', bm25: 'BM25', semantic: 'Semantic · FAISS',
  keyword: 'Keyword', tfidf: 'TF-IDF', numpy: 'Semantic · NumPy',
}
export const scoreLabels: Record<string, string> = {
  rrf: 'Reciprocal rank fusion', bm25: 'BM25 relevance', cosine: 'Cosine similarity',
  keyword: 'Distinct matching terms', tfidf: 'TF-IDF cosine',
  euclidean: 'Euclidean distance', manhattan: 'Manhattan distance',
}

export function errorDetail(detail: unknown, fallback: string) {
  if (typeof detail === 'string') return detail
  if (Array.isArray(detail)) return detail.map(item => item.msg).join(' · ') || fallback
  return fallback
}

export async function api<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch('/api/v1' + path, options)
  if (!response.ok) {
    const body = await response.json().catch(() => ({}))
    throw new Error(errorDetail(body.detail, 'Request failed (' + response.status + ')'))
  }
  if (response.status === 204) return undefined as T
  return response.json()
}

export function json(method: string, body?: unknown): RequestInit {
  return { method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }
}

export function downloadReport(report: Evaluation) {
  const handle = URL.createObjectURL(new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' }))
  const link = document.createElement('a')
  link.href = handle
  link.download = 'semantic-search-evaluation-' + report.id + '.json'
  link.click()
  setTimeout(() => URL.revokeObjectURL(handle), 1000)
}
