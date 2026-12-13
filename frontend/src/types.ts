export type RunSummary = {
  run_id: string
  state: string
  demo: boolean
  created_at: string | null
  model_name: string | null
  model_sha256: string | null
  gate: string | null
  f1: number | null
  pr_auc: number | null
}

export type Metrics = {
  decision_threshold?: number
  f1?: number
  precision?: number
  recall?: number
  pr_auc?: number
  roc_auc?: number
}

type NumberMap = Record<string, number>

export type Leakage = {
  forbidden_features?: string[]
  found?: string[]
  passed?: boolean
}

export type Regression = {
  baseline_run_id?: string | null
  baseline_available?: boolean
  tolerances?: NumberMap
  deltas?: NumberMap
  regressed_metrics?: string[]
  passed?: boolean
}

export type Fairness = {
  sensitive_features?: string[]
  min_group_size?: number
  demographic_parity_difference?: NumberMap
  equal_opportunity_difference?: NumberMap
  selection_rate_by_group?: Record<string, NumberMap>
  recall_by_group?: Record<string, NumberMap>
  group_sizes?: Record<string, NumberMap>
  small_groups?: Record<string, string[]>
}

export type QaReport = {
  run_id: string
  status: string
  created_at?: string | null
  error?: string | null
  model?: { name?: string | null; sha256?: string | null } | null
  dataset?: { test_sha256?: string | null } | null
  metrics?: Metrics | null
  leakage_check?: Leakage | null
  regression?: Regression | null
  fairness?: Fairness | null
}

export type GateCheck = {
  name: string
  source?: string
  value?: unknown
  operator: string
  threshold: unknown
  passed: boolean
  error?: string | null
}

export type GateDecision = {
  run_id: string
  model_sha256: string
  decision: string
  decided_at?: string
  config_sha256?: string
  checks?: GateCheck[]
}

export type Approval = {
  run_id: string
  model_sha256: string
  verdict: string
  approver: string
  comment?: string
  decided_at?: string
  gate_decision?: string
}

export type RunDetailData = {
  run_id: string
  state: string
  demo: boolean
  report: QaReport | null
  decision: GateDecision | null
  approval: Approval | null
  problems: string[]
}