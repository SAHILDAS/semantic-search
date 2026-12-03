import { StrictMode, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { QueryClient, QueryClientProvider, useQuery } from '@tanstack/react-query'
import { Activity, BookOpen, Boxes, Database, FlaskConical, GitCompareArrows, LayoutGrid, Menu, Moon, Search, Sun, X } from 'lucide-react'
import { api, type Collection } from './api'
import { Overview, Guide } from './overview'
import { Collections } from './collections'
import { Playground } from './playground'
import { EmbeddingLab, EvaluationLab } from './labs'
import './styles.css'

const navigation = {
  Overview: LayoutGrid, Collections: Database, Search: Search, Comparison: GitCompareArrows,
  Embeddings: Boxes, Evaluation: Activity, Guide: BookOpen,
}
export type Page = keyof typeof navigation
const client = new QueryClient({ defaultOptions: { queries: { retry: false, staleTime: 10000 } } })

function App() {
  const [page, setPage] = useState<Page>('Overview')
  const [menu, setMenu] = useState(false)
  const [dark, setDark] = useState(() => localStorage.getItem('semantic-theme') === 'dark')
  const [selection, setSelection] = useState(0)
  const collectionQuery = useQuery({ queryKey: ['collections'], queryFn: () => api<Collection[]>('/collections') })
  const collections = collectionQuery.data ?? []
  const selected = collections.find(item => item.id === selection)?.id ?? collections[0]?.id ?? 0
  const health = useQuery({ queryKey: ['health'], queryFn: () => api('/health'), refetchInterval: 15000 })

  function navigate(value: Page) {
    setPage(value)
    setMenu(false)
    window.scrollTo(0, 0)
  }

  function theme() {
    localStorage.setItem('semantic-theme', dark ? 'light' : 'dark')
    setDark(!dark)
  }

  return <div className={'app ' + (dark ? 'dark' : '')}>
    <a className="skip" href="#main">Skip to content</a>
    {menu && <button className="scrim" aria-label="Close menu" onClick={() => setMenu(false)} />}
    <aside className={'sidebar ' + (menu ? 'expanded' : '')}>
      <button className="brand" onClick={() => navigate('Overview')}>
        <span className="brand-icon"><FlaskConical size={20} /></span>
        <span>SemanticSearch<small>Retrieval workspace</small></span>
      </button>
      <nav aria-label="Workspace">
        {(Object.keys(navigation) as Page[]).map(item => {
          const Icon = navigation[item]
          return <button key={item} aria-current={page === item ? 'page' : undefined}
            className={page === item ? 'active' : ''} onClick={() => navigate(item)}><Icon size={19} />{item}</button>
        })}
      </nav>
      <div className="sidebar-foot"><span>AI Engineering Challenge</span><strong>03 / 25</strong></div>
    </aside>
    <div className="shell">
      <header className="topbar">
        <div className="top-title">
          <button className="icon mobile-toggle" aria-label="Toggle navigation" aria-expanded={menu} onClick={() => setMenu(!menu)}>{menu ? <X /> : <Menu />}</button>
          <span>Workspace</span><span className="separator">/</span><strong>{page}</strong>
        </div>
        <div className="top-actions">
          <span className={'connection ' + (health.isSuccess ? 'online' : '')}><i />{health.isSuccess ? 'Local API online' : health.isPending ? 'Connecting' : 'API unavailable'}</span>
          <button className="icon" onClick={theme} aria-label={dark ? 'Use light theme' : 'Use dark theme'}>{dark ? <Sun size={19} /> : <Moon size={19} />}</button>
        </div>
      </header>
      <main id="main">
        {collectionQuery.isError && <p role="alert" className="alert">{collectionQuery.error.message}. Start the local API to use this workspace.</p>}
        {page === 'Overview' && <Overview collections={collections} navigate={navigate} choose={setSelection} />}
        {page === 'Collections' && <Collections collections={collections} selected={selected} choose={setSelection} />}
        {(page === 'Search' || page === 'Comparison') && <Playground key={page} comparing={page === 'Comparison'} collections={collections} selected={selected} choose={setSelection} />}
        {page === 'Embeddings' && <EmbeddingLab />}
        {page === 'Evaluation' && <EvaluationLab />}
        {page === 'Guide' && <Guide />}
      </main>
      <footer>SemanticSearch <span>Local information retrieval lab</span></footer>
    </div>
  </div>
}

createRoot(document.getElementById('root')!).render(<StrictMode><QueryClientProvider client={client}><App /></QueryClientProvider></StrictMode>)
