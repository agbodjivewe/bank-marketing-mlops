import '@testing-library/jest-dom/vitest'
import { cleanup } from '@testing-library/react'
import { afterEach, vi } from 'vitest'

// jsdom n'implémente pas window.scrollTo, que la page de détail appelle.
window.scrollTo = vi.fn() as unknown as typeof window.scrollTo

// jsdom n'implémente pas ces observateurs, utilisés par les composants animés React Bits.
class NoopObserver {
  observe() {}
  unobserve() {}
  disconnect() {}
  takeRecords() { return [] }
}
window.IntersectionObserver ??= NoopObserver as unknown as typeof IntersectionObserver
window.ResizeObserver ??= NoopObserver as unknown as typeof ResizeObserver

// Pas de canvas dans jsdom : le fond animé Waves (WebGL) s'arrête proprement sans contexte.
HTMLCanvasElement.prototype.getContext = (() => null) as unknown as typeof HTMLCanvasElement.prototype.getContext

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})