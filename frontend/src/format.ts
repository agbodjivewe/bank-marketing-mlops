export function formatDate(value: string | null | undefined): string {
  if (!value) return 'Date non renseignée'
  const date = new Date(value)
  return Number.isNaN(date.getTime())
    ? value
    : new Intl.DateTimeFormat('fr-FR', { dateStyle: 'medium', timeStyle: 'short' }).format(date)
}

export function formatMetric(value: number | null | undefined): string {
  return typeof value === 'number' ? value.toFixed(3) : '—'
}

export function formatValue(value: unknown): string {
  if (value === null || value === undefined) return '—'
  if (typeof value === 'number') return String(Number(value.toFixed(4)))
  if (typeof value === 'boolean') return value ? 'true' : 'false'
  return String(value)
}