import { render, screen, waitFor, within } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'
import LivePipeline from './LivePipeline'
import type { PipelineProgress, ProgressStep, StepStatus } from './types'

// Progression d'exemple, fabriquée pour les tests : ce ne sont pas des résultats.
function step(label: string, status: StepStatus, extra: Partial<ProgressStep> = {}): ProgressStep {
  return { label, status, duration_s: null, started_at: null, detail: null, ...extra }
}

function makeProgress(overrides: Partial<PipelineProgress> = {}): PipelineProgress {
  return {
    pipeline_run_id: '20261215T100000Z-abc123',
    phase: 'pipeline',
    status: 'gate_failed',
    steps: {
      data: step('Agent Data', 'ok', { duration_s: 0.61 }),
      training: step('Agent Training', 'ok', { duration_s: 10.1 }),
      qa: step('Agent QA', 'ok', { duration_s: 0.59 }),
      gate: step('Quality Gate', 'failed', { detail: 'FAIL' }),
      approval: step('Approbation humaine', 'blocked'),
      release: step('Agent Release', 'blocked'),
    },
    trace: ['Agent Data : OK (0.61 s)', "Quality Gate FAIL : pas d'approbation possible, pas de déploiement"],
    ...overrides,
  }
}

function mockFetch(status: number, body: unknown) {
  const fetchMock = vi.fn(async (_url: string) => ({ ok: status < 400, status, json: async () => body }))
  vi.stubGlobal('fetch', fetchMock)
  return fetchMock
}

describe('LivePipeline', () => {
  it('suit le run le plus récent et affiche un voyant par étape', async () => {
    const fetchMock = mockFetch(200, makeProgress())
    render(<LivePipeline />)

    expect(await screen.findByText('Run 20261215T100000Z-abc123')).toBeInTheDocument()
    expect(fetchMock.mock.calls[0][0]).toMatch(/\/api\/live$/)
    expect(within(screen.getByTestId('step-data')).getByText('Réussi')).toBeInTheDocument()
    expect(within(screen.getByTestId('step-data')).getByText('0,61 s')).toBeInTheDocument()
    expect(within(screen.getByTestId('step-gate')).getByText('FAIL')).toBeInTheDocument()
    expect(within(screen.getByTestId('step-release')).getByText('Non atteint')).toBeInTheDocument()
    expect(screen.getByRole('status')).toHaveTextContent('Refusé par le Quality Gate')
    expect(screen.getByText(/pas d'approbation possible/)).toBeInTheDocument()
  })

  it("montre l'attente de la décision humaine et le lien vers le run", async () => {
    mockFetch(200, makeProgress({
      status: 'awaiting_approval',
      steps: {
        ...makeProgress().steps,
        gate: step('Quality Gate', 'ok', { detail: 'PASS' }),
        approval: step('Approbation humaine', 'waiting'),
        release: step('Agent Release', 'pending'),
      },
    }))
    render(<LivePipeline />)

    expect(await screen.findByText('Attend un humain')).toBeInTheDocument()
    expect(within(screen.getByTestId('step-gate')).getByText('PASS')).toBeInTheDocument()
    expect(screen.getByRole('link', { name: /détail du contrôle qualité/ }))
      .toHaveAttribute('href', '#/runs/20261215T100000Z-abc123')
  })

  it("signale l'agent en cours et l'échec d'un agent", async () => {
    mockFetch(200, makeProgress({
      status: 'running',
      steps: {
        ...makeProgress().steps,
        training: step('Agent Training', 'running', { started_at: new Date().toISOString() }),
        qa: step('Agent QA', 'pending'),
        gate: step('Quality Gate', 'pending'),
      },
      trace: ['Agent Data : OK (0.61 s)'],
    }))
    render(<LivePipeline />)

    expect(await screen.findByText('En cours', { selector: '.live-step-status' })).toBeInTheDocument()
    expect(screen.getByRole('status')).toHaveTextContent('Pipeline en cours')
  })

  it('suit un run précis quand son identifiant est donné', async () => {
    const fetchMock = mockFetch(200, makeProgress())
    render(<LivePipeline runId="20261215T100000Z-abc123" />)

    await screen.findByText('Run 20261215T100000Z-abc123')
    expect(fetchMock.mock.calls[0][0]).toMatch(/\/api\/pipeline\/20261215T100000Z-abc123\/progress$/)
  })

  it("explique quoi faire quand aucun run n'existe", async () => {
    mockFetch(404, { detail: 'Aucun run' })
    render(<LivePipeline />)

    expect(await screen.findByText('Aucun run à suivre')).toBeInTheDocument()
  })

  it("prévient quand l'API ne répond pas", async () => {
    vi.stubGlobal('fetch', vi.fn(async () => { throw new TypeError('Failed to fetch') }))
    render(<LivePipeline />)

    await waitFor(() => expect(screen.getByRole('alert')).toHaveTextContent('Connexion à l'))
  })
})
