import { useState } from 'react'
import type { FormEvent } from 'react'
import { useMutation, useQuery } from '@tanstack/react-query'
import { Clipboard, Crosshair, FileSearch, Search, SlidersHorizontal } from 'lucide-react'
import { api, json, methods, scoreLabels, type Collection, type Compare, type DocumentRecord, type Hit, type Run } from './api'

export function highlightParts(content: string, matched: string[]) {
  const words = new Set(matched)
  return content.split(/([\p{L}\p{N}_]+(?:[-.][\p{L}\p{N}_]+)*)/gu)
    .map(value => ({ value, match: words.has(value.toLowerCase()) }))
}

function MethodSelect({ title, name, value, onChange }: {
  title: string; name: string; value: string; onChange?: (value: string) => void
}) {
  return <label>{title}<select name={name} value={onChange ? value : undefined} defaultValue={onChange ? undefined : value}
    onChange={onChange ? event => onChange(event.target.value) : undefined}>
    {Object.entries(methods).map(([key, label]) => <option key={key} value={key}>{label}</option>)}
  </select></label>
}

export function Playground({ comparing, collections, selected, choose }: {
  comparing: boolean; collections: Collection[]; selected: number; choose: (id: number) => void
}) {
  const [query, setQuery] = useState('')
  const [method, setMethod] = useState('hybrid')
  const [documentId, setDocumentId] = useState('')
  const [active, setActive] = useState<{ hit: Hit; score: string }>()
  const [copied, setCopied] = useState('')
  const docs = useQuery({
    queryKey: ['documents', selected], queryFn: () => api<DocumentRecord[]>('/collections/' + selected + '/documents'),
    enabled: Boolean(selected),
  })
  const search = useMutation({
    mutationFn: (body: unknown) => api<Run | Compare>(comparing ? '/search/compare' : '/search', json('POST', body)),
    onMutate: () => { setActive(undefined); setCopied('') },
    onSuccess: response => {
      const first = 'runs' in response ? response.runs.find(run => run.results.length) : response
      if (first?.results.length) setActive({ hit: first.results[0], score: first.score_type })
    },
  })
  const response = search.data
  const runs = response ? 'runs' in response ? response.runs : [response] : []
  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const fields = new FormData(event.currentTarget)
    search.mutate({
      collection_id: selected, document_id: documentId ? Number(documentId) : null, query: query.trim(),
      top_k: Number(fields.get('top_k')), method,
      candidate_k: Number(fields.get('candidate_k')), rrf_k: Number(fields.get('rrf_k')),
      metric: fields.get('metric'), min_similarity: Number(fields.get('threshold')),
      ...(comparing && { methods: [method, fields.get('second_method')] }),
    })
  }

  return <>
    <div className="page-heading"><p className="eyebrow">Retrieval workspace</p><h1>{comparing ? 'Compare retrieval methods' : 'Search playground'}</h1>
      <p>{comparing ? 'Keep the query and corpus fixed while comparing rankings.' : 'Search your collections and inspect how passages were ranked.'}</p>
    </div>
    <form className={'search-layout ' + (comparing ? 'comparing' : '')} onSubmit={submit}>
      <section className="panel stack settings">
        <h2><SlidersHorizontal size={19} /> Settings</h2>
        <label>Collection<select name="collection" value={selected} onChange={event => {
          choose(Number(event.target.value)); setDocumentId(''); search.reset(); setActive(undefined)
        }} disabled={search.isPending}>
          {!collections.length && <option value={0}>Create a collection first</option>}
          {collections.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}
        </select></label>
        <label>Document<select value={documentId} onChange={event => setDocumentId(event.target.value)}>
          <option value="">All documents</option>
          {docs.data?.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}
        </select></label>
        <MethodSelect title={comparing ? 'First method' : 'Retrieval method'} name="method" value={method} onChange={setMethod} />
        {comparing && <MethodSelect title="Second method" name="second_method" value="bm25" />}
        <label>Top-K<input name="top_k" type="number" min={1} max={50} defaultValue={5} required /></label>
        <details><summary>Advanced settings</summary><div className="stack advanced">
          <label>Similarity metric<select name="metric"><option value="cosine">Cosine</option><option value="euclidean">Euclidean</option><option value="manhattan">Manhattan</option></select></label>
          <label>Minimum cosine<input name="threshold" type="number" min={-1} max={1} step="0.01" defaultValue={-1} required /></label>
          <label>Hybrid candidates<input name="candidate_k" type="number" min={1} max={200} defaultValue={50} required /></label>
          <label>RRF constant<input name="rrf_k" type="number" min={1} max={200} defaultValue={60} required /></label>
        </div></details>
      </section>
      <section className="panel stack results">
        <label>Search query<div className="search-input">
          <input value={query} onChange={event => setQuery(event.target.value)} required maxLength={4000} placeholder="How does a Docker volume work?" />
          <button className="primary" disabled={!selected || !query.trim() || search.isPending}><Search size={17} /> Search</button>
        </div></label>
        <div className="suggestions" aria-label="Example queries">{['AX-417', 'How do I package software with its dependencies?'].map(example =>
          <button key={example} type="button" className="chip" onClick={() => setQuery(example)}>{example}</button>
        )}</div>
        {search.isError && <p className="alert" role="alert">{search.error.message}</p>}
        {search.isPending && <p role="status" className="empty">Searching the selected collection…</p>}
        {!runs.length && !search.isPending && <div className="empty"><FileSearch size={28} /><p>Ranked passages will appear here after a search.</p></div>}
        {response && 'runs' in response && <p className="muted">{response.shared_chunks} shared {response.shared_chunks === 1 ? 'passage' : 'passages'} across methods</p>}
        <div className={comparing ? 'compare-grid' : ''}>
          {runs.map(run => <div className="stack" key={run.method}>
            <div className="run-header"><h3>{methods[run.method as keyof typeof methods]}</h3><span>{run.duration_ms} ms · v{run.corpus_version}</span></div>
            {!run.results.length && <p className="muted">No passages matched these settings.</p>}
            {run.results.map(hit => <button type="button" className={'hit ' + (active?.hit === hit ? 'selected' : '')}
              aria-pressed={active?.hit === hit} key={hit.id} onClick={() => { setActive({ hit, score: run.score_type }); setCopied('') }}>
              <span className="hit-head"><strong>{hit.rank}. {hit.document_name}</strong><span title={scoreLabels[run.score_type]}>{hit.score.toFixed(4)}</span></span>
              <span className="excerpt">{highlightParts(hit.content, hit.matched_terms).map(({ value, match }, index) => match ? <mark key={index}>{value}</mark> : value)}</span>
            </button>)}
          </div>)}
        </div>
      </section>
      <section className="panel stack inspector">
        <h2><Crosshair size={19} /> Result inspector</h2>
        {active ? <>
          <strong className="break">{active.hit.document_name}</strong>
          <div className="metadata">
            <span>Rank <strong>{active.hit.rank}</strong></span><span>Chunk <strong>{active.hit.sequence + 1}</strong></span>
            <span>Tokens <strong>{active.hit.token_count}</strong></span>
            {active.hit.page !== null && <span>Page <strong>{active.hit.page}</strong></span>}
            <span>Offsets <strong>{active.hit.char_start}–{active.hit.char_end}</strong></span>
            {active.score === 'rrf' && <><span>Lexical rank <strong>{active.hit.lexical_rank ?? '—'}</strong></span><span>Semantic rank <strong>{active.hit.semantic_rank ?? '—'}</strong></span></>}
          </div>
          <p className="muted">{scoreLabels[active.score]} · <strong>{active.hit.score.toFixed(4)}</strong></p>
          <p className="passage">{active.hit.content}</p>
          <button className="secondary" type="button" onClick={async () => {
            try { await navigator.clipboard.writeText(active.hit.content); setCopied('Copied') }
            catch { setCopied('Clipboard unavailable') }
          }}><Clipboard size={16} /> Copy passage</button>
          <span role="status">{copied}</span>
        </> : <p className="muted">Select a result to inspect its text, score, and source offsets.</p>}
      </section>
    </form>
  </>
}
