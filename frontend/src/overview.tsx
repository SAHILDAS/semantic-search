import { useMutation, useQueryClient } from '@tanstack/react-query'
import { Activity, BookOpen, Database, FileText, GitCompareArrows, Layers3, Search, Workflow } from 'lucide-react'
import { api, type Collection } from './api'
import type { Page } from './main'

export function Overview({ collections, navigate, choose }: {
  collections: Collection[]; navigate: (page: Page) => void; choose: (id: number) => void
}) {
  const client = useQueryClient()
  const sample = useMutation({
    mutationFn: () => api<Collection>('/collections/sample', { method: 'POST' }),
    onSuccess: async collection => {
      await client.invalidateQueries({ queryKey: ['collections'] })
      choose(collection.id)
      navigate('Search')
    },
  })
  const stats = [
    { title: 'Collections', value: collections.length, Icon: Database },
    { title: 'Documents', value: collections.reduce((sum, item) => sum + item.documents, 0), Icon: FileText },
    { title: 'Searchable passages', value: collections.reduce((sum, item) => sum + item.chunks, 0), Icon: Layers3 },
    { title: 'Retrieval methods', value: 6, Icon: Workflow },
  ]
  return <>
    <section className="hero">
      <div className="hero-content">
        <p className="eyebrow">Information retrieval lab</p>
        <h1>Search by keyword<br />or meaning.</h1>
        <p>Build searchable document collections, inspect how algorithms rank passages, and measure which approach works best for your queries.</p>
        <div className="actions">
          <button className="primary" onClick={() => navigate('Search')}><Search size={18} /> Open search</button>
          <button className="hero-secondary" onClick={() => sample.mutate()} disabled={sample.isPending}><Database size={18} />{sample.isPending ? 'Indexing sample…' : 'Load sample corpus'}</button>
        </div>
        {sample.isError && <p role="alert" className="hero-error">{sample.error.message}</p>}
      </div>
      <div className="hero-visual" aria-hidden="true">
        {Array.from({ length: 48 }, (_, i) => {
          const group = i % 3
          const angle = i * 2.39996
          const radius = 13 + (i * 17 % 62)
          const x = [104, 230, 270][group] + Math.cos(angle) * radius
          const y = [141, 84, 185][group] + Math.sin(angle) * radius * 0.64
          return <i key={i} className={'point point-' + group} style={{ left: x, top: y, width: i % 7 === 0 ? 8 : 4, height: i % 7 === 0 ? 8 : 4 }} />
        })}
        <span className="visual-label">Embedding space · illustration</span>
      </div>
    </section>
    <section className="stats" aria-label="Workspace statistics">
      {stats.map(({ title, value, Icon }) => <article className="panel stat" key={title}><Icon size={19} /><strong>{value}</strong><span>{title}</span></article>)}
    </section>
    <div className="section-heading"><h2>Explore the workspace</h2><p>Follow a document from ingestion to a ranked result.</p></div>
    <div className="feature-grid">
      {([
        ['Collections', 'Organize source documents and inspect the passages created during ingestion.', Database],
        ['Comparison', 'Run two retrieval methods against the same query and compare their ranks and overlap.', GitCompareArrows],
        ['Evaluation', 'Measure precision, recall, ranking quality, and observed latency on labeled queries.', Activity],
        ['Guide', 'Try a sample query and learn how embeddings, BM25, and hybrid search work.', BookOpen],
      ] as const).map(([title, copy, Icon]) => <button className="panel feature" key={title} onClick={() => navigate(title)}>
        <span className="feature-icon"><Icon size={20} /></span><strong>{title}</strong><span>{copy}</span>
      </button>)}
    </div>
  </>
}

export function Guide() {
  return <>
    <div className="page-heading"><p className="eyebrow">Learning center</p><h1>Workspace guide</h1><p>Understand the path from a document to a relevance judgment.</p></div>
    <div className="guide-grid">
      <article className="panel prose">
        <h2>Try your first search</h2>
        <ol>
          <li>Open Overview and load the sample corpus, or create a collection and upload a TXT, Markdown, or text-based PDF file.</li>
          <li>In Search, try <code>AX-417</code> with Keyword or BM25. Then try <code>How do I package software with its libraries?</code> with Semantic.</li>
          <li>Select a result to inspect its text, metadata, and score. Switch to Comparison to run BM25 and Hybrid on the same collection.</li>
          <li>Use Embeddings to compare two paraphrases. Use Evaluation to score methods against the bundled relevance judgments.</li>
        </ol>
      </article>
      <article className="panel prose">
        <h2>Why these methods differ</h2>
        <p><strong>BM25</strong> uses exact token matches, downweights common terms, and accounts for passage length. It can find identifiers that carry little meaning for an embedding model.</p>
        <p><strong>Semantic search</strong> compares dense vectors. For normalized vectors, the dot product equals cosine similarity. Cosine measures direction and ranges from −1 to 1.</p>
        <p><strong>Hybrid search</strong> applies Reciprocal Rank Fusion. A result gains <code>1 / (k + rank)</code> for each candidate list it appears in. Raw scores have different units, so compare ranks and relevance on the same query.</p>
      </article>
      <article className="panel prose">
        <h2>Where to use it</h2>
        <p>Explore synonyms in a product catalog, retrieve known support codes, or find related passages in an engineering handbook. Documents and embeddings are stored locally. Each collection defines its own search scope.</p>
      </article>
      <article className="panel prose">
        <h2>What comes next</h2>
        <p>Multilingual embeddings could expand language coverage. A cross-encoder could rerank a short list of results. Approximate indexes could reduce lookup time on larger corpora. A RAG application can use retrieved passages as source context for an answer.</p>
      </article>
    </div>
  </>
}
