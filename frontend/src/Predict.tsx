import { useEffect, useState, type FormEvent } from 'react'
import './Predict.css'
import { apiGet, apiPost } from './api'
import ShinyText from './components/reactbits/ShinyText'
import SpotlightCard from './components/reactbits/SpotlightCard'
import type { PredictionResult, ServingHealth } from './types'

// Valeurs du jeu Bank Marketing (UCI). `duration` est volontairement absente :
// elle n'est connue qu'après l'appel, le service déployé la refuse (fuite de données).
const CHOICES: Record<string, { label: string; values: string[] }> = {
  job: { label: 'Profession', values: ['admin.', 'blue-collar', 'entrepreneur', 'housemaid', 'management', 'retired',
    'self-employed', 'services', 'student', 'technician', 'unemployed', 'unknown'] },
  marital: { label: 'Situation familiale', values: ['married', 'single', 'divorced'] },
  education: { label: 'Éducation', values: ['primary', 'secondary', 'tertiary', 'unknown'] },
  default: { label: 'Défaut de crédit', values: ['no', 'yes'] },
  housing: { label: 'Prêt immobilier', values: ['no', 'yes'] },
  loan: { label: 'Prêt personnel', values: ['no', 'yes'] },
  contact: { label: 'Type de contact', values: ['cellular', 'telephone', 'unknown'] },
  month: { label: 'Mois du dernier contact', values: ['jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug',
    'sep', 'oct', 'nov', 'dec'] },
  poutcome: { label: 'Résultat campagne précédente', values: ['unknown', 'failure', 'other', 'success'] },
}

const NUMBERS: Record<string, { label: string; min: number; max: number }> = {
  age: { label: 'Âge', min: 18, max: 100 },
  balance: { label: 'Solde annuel moyen (€)', min: -10000, max: 200000 },
  day: { label: 'Jour du dernier contact', min: 1, max: 31 },
  campaign: { label: 'Contacts pendant cette campagne', min: 1, max: 70 },
  pdays: { label: 'Jours depuis campagne préc. (-1 = jamais)', min: -1, max: 900 },
  previous: { label: 'Contacts avant cette campagne', min: 0, max: 300 },
}

const ORDER = ['age', 'job', 'marital', 'education', 'default', 'balance', 'housing', 'loan',
  'contact', 'day', 'month', 'campaign', 'pdays', 'previous', 'poutcome']

const EXAMPLE: Record<string, string> = {
  age: '41', job: 'management', marital: 'married', education: 'tertiary', default: 'no', balance: '1200',
  housing: 'no', loan: 'no', contact: 'cellular', day: '15', month: 'may', campaign: '2', pdays: '-1',
  previous: '0', poutcome: 'unknown',
}

const short = (sha?: string | null) => (sha ? sha.slice(0, 12) : '—')

export default function Predict() {
  const [form, setForm] = useState<Record<string, string>>(EXAMPLE)
  const [health, setHealth] = useState<ServingHealth | null>(null)
  const [healthError, setHealthError] = useState('')
  const [result, setResult] = useState<PredictionResult | null>(null)
  const [error, setError] = useState('')
  const [sending, setSending] = useState(false)

  useEffect(() => {
    const controller = new AbortController()
    apiGet<ServingHealth>('/api/serving/health', controller.signal)
      .then(setHealth)
      .catch((err: unknown) => {
        if (err instanceof DOMException && err.name === 'AbortError') return
        setHealthError(err instanceof Error ? err.message : 'Service de prédiction injoignable.')
      })
    return () => controller.abort()
  }, [])

  const submit = async (event: FormEvent) => {
    event.preventDefault()
    setSending(true)
    setError('')
    setResult(null)
    const client = Object.fromEntries(ORDER.map((key) => [key, key in NUMBERS ? Number(form[key]) : form[key]]))
    try {
      setResult(await apiPost<PredictionResult>('/api/predict', { client }))
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Prédiction impossible.')
    } finally {
      setSending(false)
    }
  }

  const set = (key: string, value: string) => setForm((current) => ({ ...current, [key]: value }))

  return (
    <>
      <section className="intro">
        <div>
          <p className="eyebrow">MODÈLE DÉPLOYÉ · KUBERNETES</p>
          <h1><ShinyText text="Prédire la souscription" color="#3b0fa0" shineColor="#00e0a4" speed={3} /></h1>
          <p className="intro-copy">
            Renseignez un client : le modèle en production estime la probabilité qu'il souscrive un dépôt à terme.
          </p>
        </div>
      </section>

      <div className="predict-status" aria-live="polite">
        {health ? (
          <span className="serving-ok">
            <span className="status-dot" /> Modèle servi <code>{short(health.model_sha256)}</code>
            {health.production?.pipeline_run_id && <> · run <code>{health.production.pipeline_run_id}</code></>}
            {health.production?.approver && <> · approuvé par {health.production.approver}</>}
            {!health.matches_registry && <strong className="serving-warn"> · différent du registre production.json</strong>}
          </span>
        ) : healthError ? (
          <div className="notice notice-error" role="alert">
            <strong>Modèle déployé injoignable</strong>
            <span>{healthError}</span>
          </div>
        ) : (
          <span className="serving-wait">Connexion au service de prédiction…</span>
        )}
      </div>

      <div className="predict-grid">
        <SpotlightCard theme="light" spotlightColor="rgba(124, 58, 237, 0.28)" className="predict-card">
          <form onSubmit={submit} aria-label="Profil du client">
            <div className="predict-fields">
              {ORDER.map((key) => (
                <label key={key} className="predict-field">
                  <span>{NUMBERS[key]?.label ?? CHOICES[key].label}</span>
                  {key in NUMBERS ? (
                    <input type="number" name={key} required step={1} min={NUMBERS[key].min} max={NUMBERS[key].max}
                      value={form[key]} onChange={(e) => set(key, e.target.value)} />
                  ) : (
                    <select name={key} value={form[key]} onChange={(e) => set(key, e.target.value)}>
                      {CHOICES[key].values.map((v) => <option key={v} value={v}>{v}</option>)}
                    </select>
                  )}
                </label>
              ))}
            </div>
            <div className="predict-actions">
              <button type="button" className="refresh-button" onClick={() => { setForm(EXAMPLE); setResult(null) }}>
                Exemple
              </button>
              <button type="submit" className="predict-button" disabled={sending}>
                {sending ? 'Prédiction…' : 'Prédire'}
              </button>
            </div>
          </form>
        </SpotlightCard>

        <SpotlightCard theme="light" spotlightColor="rgba(124, 58, 237, 0.28)" className="predict-card predict-result">
          <h2>Résultat</h2>
          {error && (
            <div className="notice notice-error" role="alert">
              <strong>Prédiction refusée</strong>
              <span>{error}</span>
            </div>
          )}
          {!error && !result && <p className="predict-hint">Le résultat du modèle déployé s'affichera ici.</p>}
          {result && (
            <div className={`verdict ${result.subscribe ? 'verdict-yes' : 'verdict-no'}`}>
              <span className="verdict-label">{result.subscribe ? 'Souscrirait' : 'Ne souscrirait pas'}</span>
              <span className="verdict-proba">{(result.probability * 100).toFixed(1)} %</span>
              <div className="proba-bar" aria-hidden="true">
                <span style={{ width: `${Math.min(100, result.probability * 100)}%` }} />
                <i style={{ left: `${Math.min(100, (result.threshold ?? 0.5) * 100)}%` }} />
              </div>
              <small>
                Probabilité de souscription · seuil de décision {((result.threshold ?? 0.5) * 100).toFixed(1)} %
                · modèle <code>{short(result.model_sha256)}</code>
              </small>
            </div>
          )}
        </SpotlightCard>
      </div>
    </>
  )
}
