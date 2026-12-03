import { useState } from 'react'
import type { FormEvent } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Activity, Download, Play, ScanLine } from 'lucide-react'
import { api, downloadReport, json, methods, type Embeddings, type Evaluation } from './api'

const metricNames: Record<string, string> = {
  cosine: 'Cosine similarity', dot: 'Dot product', euclidean: 'Euclidean distance', manhattan: 'Manhattan distance',
  precision: 'Precision@K', recall: 'Recall@K', hit_rate: 'Hit rate@K', mrr: 'MRR@K', ndcg: 'nDCG@K',
}
const definitions: Record<string, string> = {
  cosine: 'Alignment of two vector directions, between −1 and 1.',
  dot: 'Sum of pairwise products. Equals cosine for unit vectors.',
  euclidean: 'Straight-line distance between vectors.',
  manhattan: 'Sum of absolute differences across dimensions.',
}

export function EmbeddingLab() {
  const [first, setFirst] = useState('How can I learn Python programming?')
  const [second, setSecond] = useState('What is the best way to study Python?')
  const comparison = useMutation({
    mutationFn: () => api<Embeddings>('/embeddings/compare', json('POST', { first, second })),
  })
  const data = comparison.data
  return <>
    <div className="page-heading"><p className="eyebrow">Vector mathematics</p><h1>Embedding playground</h1><p>Compare two texts using real vectors from the local encoder.</p></div>
    <form className="panel stack" onSubmit={event => { event.preventDefault(); comparison.mutate() }}>
      <div className="field-pair">
        <label>Text A<textarea rows={4} maxLength={4000} required value={first} onChange={event => setFirst(event.target.value)} /></label>
        <label>Text B<textarea rows={4} maxLength={4000} required value={second} onChange={event => setSecond(event.target.value)} /></label>
      </div>
      <div className="actions">
        <button className="primary" disabled={comparison.isPending || !first.trim() || !second.trim()}><ScanLine size={18} />{comparison.isPending ? 'Encoding…' : 'Compare embeddings'}</button>
        <button className="secondary" type="button" onClick={() => setSecond('How do I cook vegetable soup?')}>Try unrelated text</button>
      </div>
      {comparison.isError && <p role="alert" className="alert">{comparison.error.message}</p>}
    </form>
    {data && <>
      <div className="stats lower">{Object.entries(data.similarity).map(([key, value]) => <div className="panel stat" key={key}>
        <span title={definitions[key]}>{metricNames[key]}</span><strong>{value?.toFixed(4) ?? '—'}</strong><small>{definitions[key]}</small>
      </div>)}</div>
      <section className="panel stack lower">
        <h2>Vector preview</h2><p className="break muted">{data.fingerprint} · {data.dimension} dimensions · {data.duration_ms} ms</p>
        {data.vectors.map((vector, i) => <div key={i} className="vector-row">
          <strong>Text {i === 0 ? 'A' : 'B'}</strong><p>{vector.text}</p>
          <p className="muted">L2 magnitude {vector.magnitude.toFixed(4)} · {vector.normalized ? 'Normalized' : 'Unnormalized'}</p>
          <code>{vector.preview.map(value => value.toFixed(4)).join(', ')}</code>
        </div>)}
      </section>
    </>}
  </>
}

export function EvaluationLab() {
  const client = useQueryClient()
  const [selected, setSelected] = useState(0)
  const previous = useQuery({ queryKey: ['evaluations'], queryFn: () => api<Evaluation[]>('/evaluations') })
  const datasets = useQuery({ queryKey: ['datasets'], queryFn: () => api<{ version: string; queries: number; documents: number }[]>('/evaluations/datasets') })
  const run = useMutation({
    mutationFn: (body: unknown) => api<Evaluation>('/evaluations/run', json('POST', body)),
    onSuccess: async result => {
      setSelected(result.id)
      await client.invalidateQueries({ queryKey: ['evaluations'] })
    },
  })
  const record = (run.data?.id === selected ? run.data : undefined) ?? previous.data?.find(item => item.id === selected) ?? previous.data?.[0]
  const report = record?.report
  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const fields = new FormData(event.currentTarget)
    run.mutate({ top_k: Number(fields.get('top_k')), methods: fields.getAll('methods') })
  }

  return <>
    <div className="page-heading"><p className="eyebrow">Search quality</p><h1>Retrieval evaluation</h1><p>Run a labeled benchmark and inspect relevance and latency for each method.</p></div>
    <form className="panel stack" onSubmit={submit}>
      <h2><Activity size={19} /> Benchmark configuration</h2>
      <p className="muted">{datasets.data?.map(dataset => dataset.version + ' · ' + dataset.documents + ' documents · ' + dataset.queries + ' labeled queries').join(', ') ?? 'Bundled synthetic dataset'}</p>
      <fieldset className="checks"><legend>Retrieval methods</legend>
        {Object.entries(methods).map(([key, label]) => <label key={key}><input type="checkbox" name="methods" value={key} defaultChecked={['bm25', 'semantic', 'hybrid'].includes(key)} />{label}</label>)}
      </fieldset>
      <div className="actions align-end"><label>Top-K<input name="top_k" type="number" defaultValue={5} min={1} max={25} required /></label>
        <button className="primary" disabled={run.isPending}><Play size={17} />{run.isPending ? 'Running benchmark…' : 'Run benchmark'}</button></div>
      {run.isError && <p role="alert" className="alert">{run.error.message}</p>}
    </form>
    {previous.isError && <p className="alert" role="alert">{previous.error.message}</p>}
    {record && report && <section className="panel stack lower">
      <div className="run-header"><h2>Evaluation results</h2><button className="secondary" onClick={() => downloadReport(record)}><Download size={17} />Export JSON</button></div>
      <label>Saved run<select value={record.id} onChange={event => setSelected(Number(event.target.value))}>
        {(previous.data?.some(item => item.id === record.id) ? previous.data : [record]).map(item =>
          <option key={item.id} value={item.id}>Run {item.id} · {new Date(item.created_at).toLocaleString()}</option>)}
      </select></label>
      <p className="muted break">{report.dataset} · Top-{report.top_k} · {report.corpus_documents} documents · FAISS build {report.index_build_ms} ms</p>
      <p className="muted break">{report.model}</p>
      <div className="table-wrap"><table><thead><tr><th>Method</th>{['precision', 'recall', 'hit_rate', 'mrr', 'ndcg'].map(key => <th key={key}>{metricNames[key]}</th>)}<th>Avg latency</th><th>P95</th></tr></thead>
        <tbody>{report.runs.map(entry => <tr key={entry.method}><th>{methods[entry.method as keyof typeof methods]}</th>
          {['precision', 'recall', 'hit_rate', 'mrr', 'ndcg'].map(key => <td key={key}>{entry.metrics[key]?.toFixed(3) ?? '—'}</td>)}
          <td>{entry.average_ms.toFixed(2)} ms</td><td>{entry.p95_ms == null ? '—' : entry.p95_ms.toFixed(2) + ' ms'}</td>
        </tr>)}</tbody></table></div>
      {report.runs.map(entry => {
        const misses = entry.queries.filter(item => Object.keys(item.judgments).length && !item.metrics.hit_rate)
        return <details className="evaluation-detail" key={entry.method}><summary>{methods[entry.method as keyof typeof methods]} · {misses.length} queries with no relevant hit</summary>
          {misses.length ? <ul>{misses.map(item => <li key={item.query}>{item.query}<small>Expected {Object.keys(item.judgments).join(', ')} · Retrieved {item.retrieved.join(', ') || 'none'}</small></li>)}</ul>
            : <p>Every query with a relevant judgment retrieved at least one relevant document.</p>}
        </details>
      })}
    </section>}
  </>
}
