import { fireEvent, render, screen } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'
import Predict from './Predict'

const SHA = 'a'.repeat(64)
const HEALTH = {
  status: 'ok', model_sha256: SHA, threshold: 0.5, features: [], matches_registry: true,
  production: { pipeline_run_id: '20261215T120000Z-abc123', model_sha256: SHA, approver: 'wil' },
}

function json(status: number, body: unknown) {
  return Promise.resolve(new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } }))
}

function mockApi(predict: (body: { client: Record<string, unknown> }) => Promise<Response>) {
  const fetchMock = vi.fn((url: string, init?: RequestInit) => {
    if (url.endsWith('/api/serving/health')) return json(200, HEALTH)
    return predict(JSON.parse(String(init?.body)))
  })
  vi.stubGlobal('fetch', fetchMock)
  return fetchMock
}

describe('Predict', () => {
  it('shows which deployed model answers', async () => {
    mockApi(() => json(500, {}))
    render(<Predict />)
    expect(await screen.findByText('aaaaaaaaaaaa')).toBeInTheDocument()
    expect(screen.getByText(/approuvé par wil/)).toBeInTheDocument()
  })

  it('sends the client without duration and shows the probability', async () => {
    const fetchMock = mockApi(() => json(200, {
      model_sha256: SHA, threshold: 0.5, probability: 0.734, subscribe: true, production: null,
    }))
    render(<Predict />)
    fireEvent.change(screen.getByLabelText('Âge'), { target: { value: '35' } })
    fireEvent.click(screen.getByRole('button', { name: 'Prédire' }))

    expect(await screen.findByText('73.4 %')).toBeInTheDocument()
    expect(screen.getByText('Souscrirait')).toBeInTheDocument()
    const sent = JSON.parse(String(fetchMock.mock.calls.find(([url]) => url.endsWith('/api/predict'))![1]!.body))
    expect(sent.client.age).toBe(35)
    expect(sent.client.job).toBe('management')
    expect(sent.client).not.toHaveProperty('duration')
    expect(Object.keys(sent.client)).toHaveLength(15)
  })

  it('explains when the deployed model is unreachable', async () => {
    vi.stubGlobal('fetch', vi.fn(() => json(503, { detail: 'Service de prédiction injoignable. kubectl port-forward' })))
    render(<Predict />)
    expect(await screen.findByText('Modèle déployé injoignable')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Prédire' }))
    expect(await screen.findByText('Prédiction refusée')).toBeInTheDocument()
  })
})
