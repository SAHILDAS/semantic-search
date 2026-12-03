import { useRef, useState } from 'react'
import type { FormEvent } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Database, FileText, Plus, RefreshCw, Trash2, Upload } from 'lucide-react'
import { api, json, type Collection, type DocumentRecord, type Index } from './api'

export function Collections({ collections, selected, choose }: {
  collections: Collection[]; selected: number; choose: (id: number) => void
}) {
  const client = useQueryClient()
  const collection = collections.find(item => item.id === selected)
  const form = useRef<HTMLFormElement>(null)
  const [editing, setEditing] = useState(false)
  const docs = useQuery({
    queryKey: ['documents', selected], queryFn: () => api<DocumentRecord[]>('/collections/' + selected + '/documents'),
    enabled: Boolean(selected),
  })
  const index = useQuery({
    queryKey: ['index', selected, collection?.version], queryFn: () => api<Index>('/collections/' + selected + '/index'),
    enabled: Boolean(selected),
  })
  const change = useMutation({
    mutationFn: ({ path, options }: { path: string; options: RequestInit }) => api<Collection | DocumentRecord | Index | undefined>(path, options),
    onSuccess: async (result, request) => {
      await Promise.all([
        client.invalidateQueries({ queryKey: ['collections'] }),
        client.invalidateQueries({ queryKey: ['documents'] }),
        client.invalidateQueries({ queryKey: ['index'] }),
      ])
      if (result && 'description' in result) {
        choose(result.id)
        setEditing(false)
      }
      if (request.options.body instanceof FormData) form.current?.reset()
    },
  })
  function submitCollection(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const fields = new FormData(event.currentTarget)
    change.mutate({
      path: '/collections' + (editing ? '/' + selected : ''),
      options: json(editing ? 'PATCH' : 'POST', { name: fields.get('name'), description: fields.get('description') }),
    })
    if (!editing) event.currentTarget.reset()
  }
  function upload(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const fields = new FormData(event.currentTarget)
    const params = new URLSearchParams()
    for (const key of ['size', 'overlap', 'strategy']) {
      params.set(key, String(fields.get(key)))
      fields.delete(key)
    }
    change.mutate({ path: '/collections/' + selected + '/documents?' + params, options: { method: 'POST', body: fields } })
  }
  function remove(path: string, name: string) {
    if (window.confirm('Delete ' + name + '? This removes its indexed passages.')) {
      change.mutate({ path, options: json('DELETE') })
    }
  }
  return <>
    <div className="page-heading"><p className="eyebrow">Corpus management</p><h1>Collections</h1><p>Manage document groups, upload sources, and inspect the vector index.</p></div>
    {change.isError && <p className="alert" role="alert">{change.error.message}</p>}
    <div className="split">
      <section className="panel stack">
        <h2><Database size={19} /> Collection manager</h2>
        <label>Active collection<select value={selected} onChange={event => { choose(Number(event.target.value)); setEditing(false) }}>
          {!collections.length && <option value={0}>No collections yet</option>}
          {collections.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}
        </select></label>
        {collection && <div className="actions">
          <button className="secondary" onClick={() => setEditing(!editing)}>{editing ? 'Cancel edit' : 'Edit collection'}</button>
          <button className="danger" disabled={change.isPending} onClick={() => remove('/collections/' + selected, collection.name)}><Trash2 size={16} /> Delete collection</button>
        </div>}
        <form className="stack" key={editing ? selected : 'new'} onSubmit={submitCollection}>
          <h3>{editing ? 'Edit collection' : 'New collection'}</h3>
          <label>Name<input name="name" required maxLength={100} defaultValue={editing ? collection?.name : ''} /></label>
          <label>Description<textarea name="description" rows={2} maxLength={1000} defaultValue={editing ? collection?.description : ''} /></label>
          <button className="primary" disabled={change.isPending}><Plus size={17} />{editing ? 'Save collection' : 'Create collection'}</button>
        </form>
      </section>
      <section className="panel stack">
        <h2><Upload size={19} /> Upload document</h2>
        <p className="muted">TXT, Markdown, or text-based PDF, up to 8 MiB.</p>
        <form className="stack" onSubmit={upload} ref={form}>
          <label>Document<input aria-label="Document file" type="file" name="file" accept=".txt,.md,.pdf" required disabled={!selected} /></label>
          <div className="field-pair">
            <label>Chunk size (words)<input name="size" type="number" defaultValue={96} min={8} max={180} required /></label>
            <label>Overlap (words)<input name="overlap" type="number" defaultValue={16} min={0} max={179} required /></label>
          </div>
          <label>Chunking strategy<select name="strategy"><option value="fixed">Fixed-size</option><option value="sentence">Sentence-aware</option></select></label>
          <button className="primary" disabled={!selected || change.isPending}><Upload size={17} />{change.isPending ? 'Working…' : 'Upload and index'}</button>
        </form>
      </section>
    </div>
    {collection && <div className="split lower">
      <section className="panel stack">
        <h2><FileText size={19} /> Documents</h2>
        {docs.isPending && <p role="status">Loading documents…</p>}
        {docs.isError && <p role="alert" className="alert">{docs.error.message}</p>}
        {docs.data?.length === 0 && <p className="muted">Upload a document to make its passages searchable.</p>}
        {docs.data?.map(item => <div className="document-row" key={item.id}>
          <div><strong>{item.name}</strong><small>{item.chunk_count} passages · {Math.ceil(item.size / 1024)} KiB</small></div>
          <button className="icon danger" disabled={change.isPending} aria-label={'Delete ' + item.name} onClick={() => remove('/documents/' + item.id, item.name)}><Trash2 size={17} /></button>
        </div>)}
      </section>
      <section className="panel stack">
        <h2><Database size={19} /> Vector index</h2>
        {index.isPending && <p role="status">Loading index…</p>}
        {index.isError && <p role="alert" className="alert">{index.error.message}</p>}
        {index.data && <div className="metadata">
          <span>Type <strong>{index.data.type}</strong></span><span>Status <strong>{index.data.status}</strong></span>
          <span>Vectors <strong>{index.data.vectors}</strong></span><span>Dimensions <strong>{index.data.dimension}</strong></span>
          <span>Version <strong>{index.data.version}</strong></span><span>Build time <strong>{index.data.duration_ms} ms</strong></span>
        </div>}
        <button className="secondary" disabled={change.isPending} onClick={() => change.mutate({ path: '/collections/' + selected + '/index/rebuild', options: json('POST') })}><RefreshCw size={17} />Rebuild index</button>
      </section>
    </div>}
  </>
}
