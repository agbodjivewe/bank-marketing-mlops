import { useEffect, useState } from 'react'
import type { ReactNode } from 'react'
import './RunDetail.css'
import { apiGet, apiPost } from './api'
import { formatDate, formatMetric, formatValue } from './format'
import type {
  Approval, Fairness, GateCheck, GateDecision, Leakage, QaReport, Regression, RunDetailData,
} from './types'

type Tone = 'info' | 'ok' | 'warn' | 'error'

const STATE_MESSAGES: Record<string, { tone: Tone; text: string }> = {
  EN_ATTENTE: { tone: 'info', text: 'En attente de décision humaine' },
  GATE_FAIL: { tone: 'error', text: 'Refusé par le Quality Gate : seul un rejet est possible' },
  QA_EN_ERREUR: { tone: 'error', text: "L'Agent QA a échoué : le pipeline doit être relancé" },
  APPROUVE: { tone: 'ok', text: 'Approuvé pour ce modèle précis' },
  REJETE: { tone: 'warn', text: 'Rejeté par un humain' },
  APPROBATION_INVALIDE: { tone: 'error', text: 'Approbation invalide ou illisible' },
  INCOMPLET: { tone: 'error', text: 'Run incomplet : fichiers manquants ou illisibles' },
  INCOHERENT: { tone: 'error', text: 'Run incohérent : le rapport et la décision ne correspondent pas' },
}

const METRICS = [
  ['f1', 'F1'],
  ['precision', 'Precision'],
  ['recall', 'Recall'],
  ['pr_auc', 'PR-AUC'],
  ['roc_auc', 'ROC-AUC'],
] as const

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="rd-section">
      <h2>{title}</h2>
      {children}
    </section>
  )
}

function ModelSection({ report }: { report: QaReport }) {
  return (
    <Section title="Modèle">
      <p className="rd-muted">
        {report.model?.name || 'Modèle sans nom'} · créé le {formatDate(report.created_at)}
      </p>
      <p className="rd-label">Empreinte SHA-256 du modèle</p>
      <code className="rd-hash">{report.model?.sha256 || '—'}</code>
      <p className="rd-label">Empreinte SHA-256 du jeu de test</p>
      <code className="rd-hash">{report.dataset?.test_sha256 || '—'}</code>
    </Section>
  )
}

function MetricsSection({ report }: { report: QaReport }) {
  const metrics = report.metrics
  if (!metrics) {
    return (
      <Section title="Métriques">
        <p className="rd-muted">Aucune métrique disponible (le rapport QA est en erreur).</p>
      </Section>
    )
  }
  return (
    <Section title="Métriques">
      <div className="rd-grid">
        {METRICS.map(([key, label]) => (
          <div className="rd-card" key={key}>
            <span className="rd-card-label">{label}</span>
            <span className="rd-card-value">{formatMetric(metrics[key])}</span>
          </div>
        ))}
      </div>
      <p className="rd-muted">Seuil de décision utilisé : {formatValue(metrics.decision_threshold)}</p>
    </Section>
  )
}

function ChecksTable({ checks }: { checks: GateCheck[] }) {
  if (checks.length === 0) return <p className="rd-muted">Aucune vérification enregistrée.</p>
  return (
    <div className="table-scroll">
      <table className="rd-table">
        <thead>
          <tr>
            <th>Vérification</th>
            <th>Source</th>
            <th>Valeur</th>
            <th>Règle</th>
            <th>Résultat</th>
            <th>Erreur</th>
          </tr>
        </thead>
        <tbody>
          {checks.map((check) => (
            <tr key={check.name}>
              <td>{check.name}</td>
              <td className="rd-mono">{check.source ?? '—'}</td>
              <td>{formatValue(check.value)}</td>
              <td>{check.operator} {formatValue(check.threshold)}</td>
              <td>
                <span className={check.passed ? 'rd-pass' : 'rd-fail'}>
                  {check.passed ? 'OK' : 'ÉCHEC'}
                </span>
              </td>
              <td>{check.error ?? ''}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

function GateSection({ decision }: { decision: GateDecision | null }) {
  if (!decision) {
    return (
      <Section title="Décision du Quality Gate">
        <p className="rd-muted">La décision du gate n'est pas disponible.</p>
      </Section>
    )
  }
  return (
    <Section title="Décision du Quality Gate">
      <p>
        Décision : <strong className={decision.decision === 'PASS' ? 'rd-pass' : 'rd-fail'}>{decision.decision}</strong>
        {' '}(prise le {formatDate(decision.decided_at)})
      </p>
      <ChecksTable checks={decision.checks ?? []} />
      <p className="rd-label">Empreinte des seuils utilisés</p>
      <code className="rd-hash">{decision.config_sha256 || '—'}</code>
    </Section>
  )
}

function LeakageSection({ leakage }: { leakage: Leakage | null | undefined }) {
  return (
    <Section title="Fuite de données">
      {!leakage && <p className="rd-muted">Pas de contrôle de fuite (rapport en erreur).</p>}
      {leakage && leakage.passed && (
        <p className="rd-ok-text">
          Aucune variable interdite trouvée (interdites : {(leakage.forbidden_features ?? []).join(', ') || '—'}).
        </p>
      )}
      {leakage && !leakage.passed && (
        <p className="rd-error-text">
          Variables interdites utilisées par le modèle : {(leakage.found ?? []).join(', ') || '—'}
        </p>
      )}
    </Section>
  )
}

function RegressionSection({ regression }: { regression: Regression | null | undefined }) {
  if (!regression) {
    return (
      <Section title="Régression">
        <p className="rd-muted">Pas de test de régression (rapport en erreur).</p>
      </Section>
    )
  }
  if (!regression.baseline_available) {
    return (
      <Section title="Régression">
        <p className="rd-muted">
          Premier run : aucune baseline, donc aucune vraie comparaison (le test passe par défaut).
        </p>
      </Section>
    )
  }
  const regressed = regression.regressed_metrics ?? []
  return (
    <Section title="Régression">
      <p className="rd-muted">Comparé au run {regression.baseline_run_id ?? 'de référence'}.</p>
      <div className="table-scroll">
        <table className="rd-table">
          <thead>
            <tr><th>Métrique</th><th>Écart vs baseline</th><th>Baisse maximale tolérée</th></tr>
          </thead>
          <tbody>
            {Object.entries(regression.deltas ?? {}).map(([name, delta]) => (
              <tr key={name}>
                <td>{name}</td>
                <td>{formatMetric(delta)}</td>
                <td>{formatValue(regression.tolerances?.[name])}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {regressed.length > 0
        ? <p className="rd-error-text">Métriques en régression : {regressed.join(', ')}</p>
        : <p className="rd-ok-text">Aucune régression au-delà des tolérances.</p>}
    </Section>
  )
}

function FairnessSection({ fairness }: { fairness: Fairness | null | undefined }) {
  if (!fairness) {
    return (
      <Section title="Équité">
        <p className="rd-muted">Pas d'analyse d'équité (rapport en erreur).</p>
      </Section>
    )
  }
  const features = fairness.sensitive_features ?? []
  return (
    <Section title="Équité">
      <div className="table-scroll">
        <table className="rd-table">
          <thead>
            <tr>
              <th>Variable</th>
              <th>Écart de taux de sélection</th>
              <th>Écart de recall</th>
              <th>Groupes trop petits</th>
            </tr>
          </thead>
          <tbody>
            {features.map((feature) => (
              <tr key={feature}>
                <td>{feature}</td>
                <td>{formatMetric(fairness.demographic_parity_difference?.[feature])}</td>
                <td>{formatMetric(fairness.equal_opportunity_difference?.[feature])}</td>
                <td>{(fairness.small_groups?.[feature] ?? []).join(', ') || '—'}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {typeof fairness.min_group_size === 'number' && (
        <p className="rd-muted">
          Un groupe est signalé « trop petit » s'il compte moins de {fairness.min_group_size} clients
          ou aucun « oui » réel : son écart est alors peu fiable.
        </p>
      )}
      {features.map((feature) => {
        const sizes = fairness.group_sizes?.[feature] ?? {}
        const groups = Object.keys(sizes)
        if (groups.length === 0) return null
        return (
          <details className="rd-details" key={feature}>
            <summary>Détail par groupe : {feature}</summary>
            <table className="rd-table">
              <thead>
                <tr><th>Groupe</th><th>Effectif</th><th>Taux de sélection</th><th>Recall</th></tr>
              </thead>
              <tbody>
                {groups.map((group) => (
                  <tr key={group}>
                    <td>{group}</td>
                    <td>{sizes[group]}</td>
                    <td>{formatMetric(fairness.selection_rate_by_group?.[feature]?.[group])}</td>
                    <td>{formatMetric(fairness.recall_by_group?.[feature]?.[group])}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </details>
        )
      })}
    </Section>
  )
}

function ApprovalSection({ approval }: { approval: Approval }) {
  const verdict = approval.verdict === 'APPROVED' ? 'Approuvé'
    : approval.verdict === 'REJECTED' ? 'Rejeté' : approval.verdict
  return (
    <Section title="Décision humaine enregistrée">
      <dl className="rd-dl">
        <dt>Verdict</dt>
        <dd>{verdict}</dd>
        <dt>Approbateur</dt>
        <dd>{approval.approver}</dd>
        <dt>Date</dt>
        <dd>{formatDate(approval.decided_at)}</dd>
        <dt>Commentaire</dt>
        <dd>{approval.comment || '—'}</dd>
        <dt>Modèle concerné</dt>
        <dd><code className="rd-hash">{approval.model_sha256}</code></dd>
      </dl>
    </Section>
  )
}

function ApprovalForm({ run, onDecided }: { run: RunDetailData; onDecided: () => void }) {
  const [approver, setApprover] = useState('')
  const [comment, setComment] = useState('')
  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState('')

  const canApprove = run.state === 'EN_ATTENTE'
  const hasApprover = approver.trim() !== ''
  const hasComment = comment.trim() !== ''

  async function submit(verdict: 'APPROVED' | 'REJECTED') {
    setSubmitting(true)
    setError('')
    try {
      await apiPost(`/api/runs/${encodeURIComponent(run.run_id)}/approval`, {
        verdict,
        approver,
        comment,
      })
      onDecided()
    } catch (err) {
      setError(err instanceof Error ? err.message : "La décision n'a pas pu être enregistrée.")
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <Section title="Décision humaine">
      <p className="rd-label">Votre décision sera liée à ce modèle précis (SHA-256)</p>
      <code className="rd-hash">{run.report?.model?.sha256 || '—'}</code>
      {!canApprove && (
        <p className="rd-muted">
          Le Quality Gate n'a pas rendu PASS : l'approbation est désactivée, seul un rejet est possible.
        </p>
      )}
      <form className="rd-form" onSubmit={(event) => event.preventDefault()}>
        <label className="rd-field">
          <span>Votre nom (approbateur)</span>
          <input
            type="text"
            value={approver}
            onChange={(event) => setApprover(event.target.value)}
            disabled={submitting}
          />
        </label>
        <label className="rd-field">
          <span>Commentaire (obligatoire pour un rejet)</span>
          <textarea
            rows={3}
            value={comment}
            onChange={(event) => setComment(event.target.value)}
            disabled={submitting}
          />
        </label>
        <p className="rd-muted">
          Une décision est définitive pour ce run : pour revenir dessus, il faut un nouveau run.
        </p>
        {error && (
          <div className="rd-banner rd-banner-error" role="alert">{error}</div>
        )}
        <div className="rd-actions">
          <button
            type="button"
            className="rd-btn rd-btn-primary"
            disabled={!canApprove || !hasApprover || submitting}
            onClick={() => void submit('APPROVED')}
          >
            Approuver
          </button>
          <button
            type="button"
            className="rd-btn"
            disabled={!hasApprover || !hasComment || submitting}
            onClick={() => void submit('REJECTED')}
          >
            Rejeter
          </button>
        </div>
      </form>
    </Section>
  )
}

function RunBody({ run, onDecided }: { run: RunDetailData; onDecided: () => void }) {
  const { report, decision } = run
  const state = STATE_MESSAGES[run.state] ?? { tone: 'info' as Tone, text: run.state }
  return (
    <>
      <div className="rd-badges">
        <span className={`badge badge-state state-${run.state.toLowerCase()}`}>{run.state}</span>
        {run.demo && <span className="badge badge-demo">DÉMO</span>}
      </div>

      {run.demo && (
        <div className="rd-banner rd-banner-demo" role="alert">
          <strong>RUN DE DÉMONSTRATION · </strong>
          <span>Données simulées : ne jamais citer ces chiffres comme résultats</span>
        </div>
      )}

      <div className={`rd-banner rd-banner-${state.tone}`}>État : {state.text}</div>

      {run.problems.map((problem) => (
        <div className="rd-banner rd-banner-error" key={problem}>{problem}</div>
      ))}

      {report?.error && (
        <div className="rd-banner rd-banner-error">Erreur de l'Agent QA : {report.error}</div>
      )}

      {report ? (
        <>
          <ModelSection report={report} />
          <MetricsSection report={report} />
          <GateSection decision={decision} />
          <LeakageSection leakage={report.leakage_check} />
          <RegressionSection regression={report.regression} />
          <FairnessSection fairness={report.fairness} />
        </>
      ) : (
        <p className="rd-muted">Le détail n'est pas affichable : le rapport QA est absent ou illisible.</p>
      )}

      {run.approval && <ApprovalSection approval={run.approval} />}

      {(run.state === 'EN_ATTENTE' || run.state === 'GATE_FAIL') && (
        <ApprovalForm run={run} onDecided={onDecided} />
      )}
    </>
  )
}

function RunDetail({ runId }: { runId: string }) {
  const [run, setRun] = useState<RunDetailData | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [reloadKey, setReloadKey] = useState(0)

  useEffect(() => {
    window.scrollTo(0, 0)
  }, [runId])

  useEffect(() => {
    const controller = new AbortController()
    apiGet<RunDetailData>(`/api/runs/${encodeURIComponent(runId)}`, controller.signal)
      .then((data) => {
        setRun(data)
        setError('')
      })
      .catch((err: unknown) => {
        if (err instanceof DOMException && err.name === 'AbortError') return
        setError(err instanceof Error ? err.message : 'Impossible de charger le run.')
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false)
      })
    return () => controller.abort()
  }, [runId, reloadKey])

  return (
    <>
      <nav className="rd-back"><a href="#/">← Retour aux runs</a></nav>
      <section className="rd-panel">
        <h1 className="rd-title">Run {runId}</h1>
        {loading && <p className="rd-muted">Chargement…</p>}
        {error && (
          <div className="rd-banner rd-banner-error" role="alert">
            <strong>Impossible d'afficher ce run : </strong>
            <span>{error}</span>
          </div>
        )}
        {run && <RunBody run={run} onDecided={() => setReloadKey((key) => key + 1)} />}
      </section>
    </>
  )
}

export default RunDetail