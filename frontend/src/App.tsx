import { useEffect, useState } from 'react'
import './App.css'
import { API_URL, apiGet } from './api'
import { formatDate, formatMetric } from './format'
import ShinyText from './components/reactbits/ShinyText'
import Waves from './components/reactbits/Waves'
import LivePipeline from './LivePipeline'
import Predict from './Predict'
import RunDetail from './RunDetail'
import type { RunSummary } from './types'

function useHash() {
  const [hash, setHash] = useState(window.location.hash)
  useEffect(() => {
    const onChange = () => setHash(window.location.hash)
    window.addEventListener('hashchange', onChange)
    return () => window.removeEventListener('hashchange', onChange)
  }, [])
  return hash
}

function runIdFromHash(hash: string): string | null {
  const match = /^#\/runs\/([^/]+)$/.exec(hash)
  if (!match) return null
  try {
    return decodeURIComponent(match[1])
  } catch {
    return null
  }
}

// #/live : run le plus récent ; #/live/<run_id> : un run précis.
function liveRunFromHash(hash: string): string | null | undefined {
  if (hash === '#/live') return null
  const match = /^#\/live\/([^/]+)$/.exec(hash)
  if (!match) return undefined
  try {
    return decodeURIComponent(match[1])
  } catch {
    return undefined
  }
}

function RunsList() {
  const [runs, setRuns] = useState<RunSummary[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

    const [reloadKey, setReloadKey] = useState(0)

  useEffect(() => {
    const controller = new AbortController()
    apiGet<RunSummary[]>('/api/runs', controller.signal)
      .then(setRuns)
      .catch((err: unknown) => {
        if (err instanceof DOMException && err.name === 'AbortError') return
        setError(err instanceof Error ? err.message : 'Impossible de charger les runs.')
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false)
      })
    return () => controller.abort()
  }, [reloadKey])

  const refresh = () => {
    setLoading(true)
    setError('')
    setReloadKey((key) => key + 1)
  }

  return (
    <>
      <section className="intro">
        <div>
          <p className="eyebrow">QUALITY ASSURANCE · MEMBRE 3</p>
          <h1><ShinyText text="Runs de validation" color="#3b0fa0" shineColor="#00e0a4" speed={3} /></h1>
          <p className="intro-copy">Consultez les contrôles qualité avant toute approbation humaine.</p>
        </div>
        <button className="refresh-button" onClick={refresh} disabled={loading}>
          <span aria-hidden="true">↻</span> Actualiser
        </button>
      </section>

      <section className="runs-panel" aria-labelledby="runs-heading">
        <div className="panel-heading">
          <div>
            <h2 id="runs-heading">Historique des runs</h2>
            <p>{loading ? 'Chargement…' : `${runs.length} run${runs.length === 1 ? '' : 's'}`}</p>
          </div>
          <span className="api-label"><span className="api-dot" /> API QA</span>
        </div>

        {error && (
          <div className="notice notice-error" role="alert">
            <strong>Connexion API impossible</strong>
            <span>{error}</span>
            <small>Vérifiez que le backend FastAPI fonctionne sur {API_URL}.</small>
          </div>
        )}

        {!error && !loading && runs.length === 0 && (
          <div className="empty-state">
            <span className="empty-icon" aria-hidden="true">⌁</span>
            <strong>Aucun run disponible</strong>
            <span>Les runs apparaîtront ici dès qu'ils seront enregistrés par le pipeline QA.</span>
          </div>
        )}

        {runs.length > 0 && (
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th>Run</th>
                  <th>Modèle</th>
                  <th>État</th>
                  <th>F1</th>
                  <th>PR-AUC</th>
                  <th>Créé le</th>
                </tr>
              </thead>
              <tbody>
                {runs.map((run) => (
                  <tr key={run.run_id}>
                    <td>
                      <a className="run-link" href={`#/runs/${encodeURIComponent(run.run_id)}`}>
                        <span className="run-name">{run.run_id}</span>
                      </a>
                      {run.demo && <span className="badge badge-demo">DÉMO</span>}
                    </td>
                    <td>{run.model_name || '—'}</td>
                    <td><span className={`badge badge-state state-${run.state.toLowerCase()}`}>{run.state}</span></td>
                    <td className="metric">{formatMetric(run.f1)}</td>
                    <td className="metric">{formatMetric(run.pr_auc)}</td>
                    <td className="date-cell">{formatDate(run.created_at)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </>
  )
}

function App() {
  const hash = useHash()
  const runId = runIdFromHash(hash)
  const liveRun = liveRunFromHash(hash)
  const onLive = liveRun !== undefined
  const onPredict = hash === '#/predict'

  return (
    <main className="app-shell">
      <div className="app-waves" aria-hidden="true">
        <Waves lineColor="#00b37a" accentColor="#ff2e88" backgroundColor="transparent"
          amplitude={40} speed={0.5} spacing={22} opacity={0.45} rotation={-12} intro={false} />
      </div>
      <header className="topbar">
        <a className="brand" href="#/" aria-label="Bank MLOps, accueil">
          <span className="brand-mark">B</span>
          <span>bank<span className="brand-light">/</span>mlops</span>
        </a>
        <nav className="topbar-nav" aria-label="Navigation principale">
          <a href="#/" className={!onLive && !onPredict ? 'nav-active' : undefined}>Runs</a>
          <a href="#/live" className={onLive ? 'nav-active' : undefined}>
            <span className="status-dot" /> Pipeline en direct
          </a>
          <a href="#/predict" className={onPredict ? 'nav-active' : undefined}>Prédire</a>
        </nav>
      </header>

      {onPredict ? (
        <Predict />
      ) : onLive ? (
        <LivePipeline key={liveRun ?? 'latest'} runId={liveRun} />
      ) : runId ? (
        <RunDetail key={runId} runId={runId} />
      ) : (
        <RunsList />
      )}

      <footer className="page-footer">
        <span>Bank Marketing · Pipeline MLOps</span>
        <span>Décision humaine requise avant déploiement</span>
      </footer>
    </main>
  )
}

export default App