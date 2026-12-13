import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'
import RunDetail from './RunDetail'
import type { GateDecision, RunDetailData } from './types'

const SHA = 'a'.repeat(64)

function decisionWith(value: string): GateDecision {
  return {
    run_id: 'run-1',
    model_sha256: SHA,
    decision: value,
    config_sha256: 'c'.repeat(64),
    checks: [],
  }
}

// Run d'exemple, fabriqué pour les tests : ce ne sont pas des résultats.
function makeRun(overrides: Partial<RunDetailData> = {}): RunDetailData {
  return {
    run_id: 'run-1',
    state: 'EN_ATTENTE',
    demo: false,
    report: {
      run_id: 'run-1',
      status: 'success',
      created_at: '2026-12-12T10:00:00Z',
      model: { name: 'modele-test', sha256: SHA },
      dataset: { test_sha256: 'b'.repeat(64) },
      metrics: {
        decision_threshold: 0.5,
        f1: 0.8,
        precision: 0.8,
        recall: 0.8,
        pr_auc: 0.85,
        roc_auc: 0.9,
      },
      leakage_check: { forbidden_features: ['duration'], found: [], passed: true },
      regression: { baseline_available: false, passed: true },
      fairness: { sensitive_features: [] },
    },
    decision: decisionWith('PASS'),
    approval: null,
    problems: [],
    ...overrides,
  }
}

type PostResponse = { ok: boolean; status: number; body: unknown }

// Remplace fetch : les GET renvoient le run, les POST la réponse choisie.
function mockApi(run: RunDetailData, post: PostResponse = { ok: true, status: 200, body: {} }) {
  const fetchMock = vi.fn(async (_url: string, init?: RequestInit) => {
    if (init?.method === 'POST') {
      return { ok: post.ok, status: post.status, json: async () => post.body }
    }
    return { ok: true, status: 200, json: async () => run }
  })
  vi.stubGlobal('fetch', fetchMock)
  return fetchMock
}

describe('RunDetail', () => {
  it('affiche le bandeau de démonstration pour un run simulé', async () => {
    mockApi(makeRun({ demo: true }))
    render(<RunDetail runId="run-1" />)

    expect(await screen.findByText(/ne jamais citer ces chiffres/i)).toBeInTheDocument()
  })

  it("n'affiche pas le bandeau pour un run non simulé", async () => {
    mockApi(makeRun())
    render(<RunDetail runId="run-1" />)

    await screen.findByRole('button', { name: 'Approuver' })
    expect(screen.queryByText(/ne jamais citer ces chiffres/i)).not.toBeInTheDocument()
  })

  it('désactive Approuver quand le Quality Gate a refusé le modèle', async () => {
    mockApi(makeRun({ state: 'GATE_FAIL', decision: decisionWith('FAIL') }))
    const user = userEvent.setup()
    render(<RunDetail runId="run-1" />)

    const approuver = await screen.findByRole('button', { name: 'Approuver' })
    await user.type(screen.getByLabelText(/Votre nom/), 'Mouhamed')

    expect(approuver).toBeDisabled()
  })

  it("n'active Approuver qu'avec un nom sur un run en attente", async () => {
    mockApi(makeRun())
    const user = userEvent.setup()
    render(<RunDetail runId="run-1" />)

    const approuver = await screen.findByRole('button', { name: 'Approuver' })
    expect(approuver).toBeDisabled()

    await user.type(screen.getByLabelText(/Votre nom/), 'Mouhamed')
    expect(approuver).toBeEnabled()
  })

  it('exige un commentaire pour rejeter', async () => {
    mockApi(makeRun())
    const user = userEvent.setup()
    render(<RunDetail runId="run-1" />)

    const rejeter = await screen.findByRole('button', { name: 'Rejeter' })
    await user.type(screen.getByLabelText(/Votre nom/), 'Mouhamed')
    expect(rejeter).toBeDisabled()

    await user.type(screen.getByLabelText(/Commentaire/), 'Modèle non conforme')
    expect(rejeter).toBeEnabled()
  })

  it("n'envoie au serveur que le verdict, le nom et le commentaire", async () => {
    const fetchMock = mockApi(makeRun())
    const user = userEvent.setup()
    render(<RunDetail runId="run-1" />)

    const approuver = await screen.findByRole('button', { name: 'Approuver' })
    await user.type(screen.getByLabelText(/Votre nom/), 'Mouhamed')
    await user.click(approuver)

    await waitFor(() => {
      expect(fetchMock.mock.calls.some(([, init]) => init?.method === 'POST')).toBe(true)
    })
    const post = fetchMock.mock.calls.find(([, init]) => init?.method === 'POST')
    expect(String(post?.[0])).toContain('/api/runs/run-1/approval')

    const body = JSON.parse(String(post?.[1]?.body))
    expect(Object.keys(body).sort()).toEqual(['approver', 'comment', 'verdict'])
    expect(body.verdict).toBe('APPROVED')
    expect(body.approver).toBe('Mouhamed')
  })

  it("affiche tel quel le message d'erreur du serveur", async () => {
    mockApi(makeRun(), {
      ok: false,
      status: 409,
      body: { detail: 'Une décision existe déjà pour ce run' },
    })
    const user = userEvent.setup()
    render(<RunDetail runId="run-1" />)

    const approuver = await screen.findByRole('button', { name: 'Approuver' })
    await user.type(screen.getByLabelText(/Votre nom/), 'Mouhamed')
    await user.click(approuver)

    expect(await screen.findByText('Une décision existe déjà pour ce run')).toBeInTheDocument()
  })

  it("n'affiche pas le formulaire pour un run déjà approuvé", async () => {
    mockApi(
      makeRun({
        state: 'APPROUVE',
        approval: { run_id: 'run-1', model_sha256: SHA, verdict: 'APPROVED', approver: 'Mouhamed' },
      }),
    )
    render(<RunDetail runId="run-1" />)

    expect(
      await screen.findByRole('heading', { name: 'Décision humaine enregistrée' }),
    ).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Approuver' })).not.toBeInTheDocument()
  })
})