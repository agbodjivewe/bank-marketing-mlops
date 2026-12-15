import { useEffect, useState } from 'react'
import './LivePipeline.css'
import { API_URL } from './api'
import ShinyText from './components/reactbits/ShinyText'
import type { PipelineProgress, ProgressStep, StepStatus } from './types'

// Ordre d'affichage des voyants (clés de progress.json).
const STEP_ORDER = ['data', 'training', 'qa', 'gate', 'approval', 'release'] as const
const POLL_MS = 1000

const STATUS_TEXT: Record<StepStatus, string> = {
  pending: 'En attente',
  running: 'En cours',
  ok: 'Réussi',
  failed: 'Échec',
  waiting: 'Attend un humain',
  blocked: 'Non atteint',
}

const STATUS_ICON: Record<StepStatus, string> = {
  pending: '○',
  running: '◌',
  ok: '✓',
  failed: '✕',
  waiting: '⏸',
  blocked: '–',
}

type Banner = { tone: 'info' | 'ok' | 'warn' | 'error'; text: string }

const BANNERS: Record<string, Banner> = {
  running: { tone: 'info', text: 'Pipeline en cours : les agents se passent la main.' },
  gate_failed: {
    tone: 'error',
    text: 'Refusé par le Quality Gate : pipeline arrêté, aucune approbation possible, aucun déploiement.',
  },
  awaiting_approval: { tone: 'warn', text: 'Quality Gate PASS : en attente de la décision humaine.' },
  approved: {
    tone: 'ok',
    text: "Modèle approuvé par un humain : place à l'Agent Release (phase 2), qui revérifie tout avant de déployer.",
  },
  failed: { tone: 'error', text: 'Un agent a échoué : pipeline arrêté et notification écrite (failure.json).' },
  rejected: { tone: 'error', text: "Modèle rejeté par l'humain : déploiement interdit." },
  approval_invalid: { tone: 'error', text: 'Approbation invalide : déploiement interdit.' },
  released: { tone: 'ok', text: 'Modèle déployé sur Kubernetes.' },
  release_authorized: { tone: 'ok', text: 'Release autorisée (aucun cluster ciblé).' },
}

function stepText(key: string, step: ProgressStep): string {
  if (key === 'gate' && step.detail && (step.status === 'ok' || step.status === 'failed')) return step.detail
  if (key === 'approval' && step.status === 'ok') return 'Approuvé'
  if (key === 'approval' && step.status === 'failed') {
    return step.detail === 'REJECTED' ? 'Rejeté' : step.detail === 'INVALID' ? 'Invalide' : 'Échec'
  }
  return STATUS_TEXT[step.status] ?? step.status
}

function seconds(value: number): string {
  return `${value.toLocaleString('fr-FR', { minimumFractionDigits: 2, maximumFractionDigits: 2 })} s`
}

function timing(step: ProgressStep, now: number): string {
  if (step.duration_s !== null) return seconds(step.duration_s)
  if (step.status === 'running' && step.started_at) {
    const elapsed = (now - new Date(step.started_at).getTime()) / 1000
    return Number.isFinite(elapsed) && elapsed >= 0 ? `${Math.floor(elapsed)} s…` : ''
  }
  return ''
}

type LoadState = { data: PipelineProgress | null; error: string; empty: boolean }

function useProgress(runId: string | null): LoadState {
  const [state, setState] = useState<LoadState>({ data: null, error: '', empty: false })

  useEffect(() => {
    const path = runId ? `/api/pipeline/${encodeURIComponent(runId)}/progress` : '/api/live'
    let controller: AbortController | null = null
    let stopped = false

    const load = async () => {
      controller?.abort()
      controller = new AbortController()
      try {
        const response = await fetch(`${API_URL}${path}`, { signal: controller.signal })
        if (stopped) return
        if (response.status === 404) {
          setState({ data: null, error: '', empty: true })
          return
        }
        if (!response.ok) {
          // 503 : fichier remplacé pendant la lecture ; on garde le dernier état affiché.
          setState((prev) => ({ ...prev, error: response.status === 503 ? '' : `Erreur API (${response.status})` }))
          return
        }
        const data = (await response.json()) as PipelineProgress
        if (!stopped) setState({ data, error: '', empty: false })
      } catch (err) {
        if (stopped || (err instanceof DOMException && err.name === 'AbortError')) return
        setState((prev) => ({ ...prev, error: `Connexion à l'API impossible (${API_URL}).` }))
      }
    }

    load()
    const timer = window.setInterval(load, POLL_MS)
    return () => {
      stopped = true
      window.clearInterval(timer)
      controller?.abort()
    }
  }, [runId])

  return state
}

function useNow(active: boolean): number {
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    if (!active) return
    const timer = window.setInterval(() => setNow(Date.now()), 250)
    return () => window.clearInterval(timer)
  }, [active])
  return now
}

export default function LivePipeline({ runId = null }: { runId?: string | null }) {
  const { data, error, empty } = useProgress(runId)
  const running = Boolean(data && Object.values(data.steps).some((s) => s.status === 'running'))
  const now = useNow(running)
  const banner = data ? BANNERS[data.status] : undefined
  const qaDone = data && ['ok', 'failed'].includes(data.steps.qa?.status)

  return (
    <>
      <section className="intro">
        <div>
          <p className="eyebrow">ORCHESTRATION LANGGRAPH · EN DIRECT</p>
          <h1><ShinyText text="Pipeline en direct" color="#3b0fa0" shineColor="#00e0a4" speed={3} /></h1>
          <p className="intro-copy">
            {runId
              ? 'Les voyants suivent chaque étape de ce run.'
              : 'Lancez le pipeline depuis le terminal : cette page suit automatiquement le run le plus récent.'}
          </p>
        </div>
      </section>

      <section className="runs-panel live-panel" aria-labelledby="live-heading">
        <div className="panel-heading">
          <div>
            <h2 id="live-heading">{data ? `Run ${data.pipeline_run_id}` : 'Aucun run suivi'}</h2>
            <p>
              {data
                ? data.phase === 'release'
                  ? 'Phase 2 : approbation → Agent Release'
                  : 'Phase 1 : Agent Data → Agent Training → Agent QA → Quality Gate'
                : 'En attente d’un run'}
            </p>
          </div>
          <span className="api-label">
            <span className={`api-dot ${running ? 'live-dot-on' : ''}`} /> {running ? 'En cours' : 'Actualisé chaque seconde'}
          </span>
        </div>

        {error && (
          <div className="notice notice-error" role="alert">
            <strong>Suivi interrompu</strong>
            <span>{error}</span>
          </div>
        )}

        {!data && empty && (
          <div className="empty-state">
            <span className="empty-icon" aria-hidden="true">⌁</span>
            <strong>Aucun run à suivre</strong>
            <span>
              Lancez <code>python -m src.orchestration.run pipeline</code> : les voyants s'allumeront ici.
            </span>
          </div>
        )}

        {data && (
          <div className="live-body">
            {banner && (
              <div className={`live-banner live-banner-${banner.tone}`} role="status">
                {banner.text}
              </div>
            )}

            <ol className="live-steps" aria-label="Étapes du pipeline">
              {STEP_ORDER.map((key) => {
                const step = data.steps[key]
                if (!step) return null
                return (
                  <li key={key} className={`live-step step-${step.status}`} data-testid={`step-${key}`}>
                    <span className={`lamp lamp-${step.status}`} aria-hidden="true">
                      {STATUS_ICON[step.status]}
                    </span>
                    <span className="live-step-label">{step.label}</span>
                    <span className="live-step-status">{stepText(key, step)}</span>
                    <span className="live-step-time">{timing(step, now)}</span>
                  </li>
                )
              })}
            </ol>

            <div className="live-trace-heading">
              <h3>Trace des agents</h3>
              {qaDone && (
                <a className="live-link" href={`#/runs/${encodeURIComponent(data.pipeline_run_id)}`}>
                  Voir le détail du contrôle qualité →
                </a>
              )}
            </div>
            {data.trace.length === 0 ? (
              <p className="live-muted">Les lignes apparaîtront à la fin de chaque agent.</p>
            ) : (
              <ol className="live-trace">
                {data.trace.map((line, index) => (
                  <li key={index} className={line.startsWith('!') ? 'live-trace-error' : undefined}>
                    {line}
                  </li>
                ))}
              </ol>
            )}
          </div>
        )}
      </section>
    </>
  )
}
