export type ClassName = "CN" | "MCI" | "AD";
export type TierId = "inclusive" | "cognitive" | "restricted";
export type Probabilities = Record<ClassName, number>;

export const CLASSES: ClassName[] = ["CN", "MCI", "AD"];
export const CLASS_LABELS: Record<ClassName, string> = {
  CN: "Cognitively normal",
  MCI: "Mild cognitive impairment",
  AD: "Alzheimer’s disease",
};

export interface Field {
  name: string;
  label: string;
  section: "person" | "diagnostic" | "cognitive" | "exam";
  low: number;
  high: number;
  unit: string;
  kind: "number" | "sex" | "finding";
  required: boolean;
}

export interface Tier {
  id: TierId;
  label: string;
  description: string;
  fields: string[];
}

export interface Schema {
  genotypes: string[];
  tiers: Tier[];
  fields: Field[];
}

export interface CaseSummary {
  id: number;
  name: string;
  age: number;
  sex: string;
  has_mri: boolean;
}

export interface CaseDetail {
  id: number;
  has_mri: boolean;
  genotype: string;
  inputs: Record<string, number | null>;
}

export interface Modality {
  name: "mri" | "genetic" | "clinical";
  available: boolean;
  predicted: ClassName | null;
  probabilities: Probabilities | null;
}

export interface Prediction {
  tier: TierId;
  predicted: ClassName;
  probabilities: Probabilities;
  modalities: Modality[];
  influences: { label: string; value: string; typical: string; change: number }[];
  missing: string[];
  mri_missing: boolean;
  warnings: string[];
}

export interface TestRow {
  model: string;
  accuracy: number;
  balanced_accuracy: number;
  macro_f1: number;
  macro_auc: number;
  accuracy_ci_low: number;
  accuracy_ci_high: number;
  recall_CN: number;
  recall_MCI: number;
  recall_AD: number;
}

export interface Metrics {
  test: TestRow[];
  old: { model: string; accuracy: number; balanced_accuracy: number; macro_f1: number }[];
  confusion: Record<string, number[][]>;
  ablation: Record<TierId, Record<string, number>>;
  leakage: Record<string, number>;
}

export class ApiError extends Error {
  constructor(message: string, readonly fields: Record<string, string> = {}) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`/api${path}`, init);
  } catch {
    throw new ApiError("The server is not responding. Check that app.py is still running.");
  }
  const body = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = typeof body?.detail === "string" ? body.detail : "The request failed.";
    throw new ApiError(detail, body?.errors);
  }
  return body as T;
}

export const api = {
  schema: () => request<Schema>("/schema"),
  cases: () => request<CaseSummary[]>("/cases"),
  case: (id: number) => request<CaseDetail>(`/cases/${id}`),
  diagnosis: (id: number) =>
    request<{ diagnosis: ClassName }>(`/cases/${id}/diagnosis`).then((r) => r.diagnosis),
  metrics: () => request<Metrics>("/metrics"),
  predict: (body: {
    tier: TierId;
    case_id: number | null;
    genotype: string;
    inputs: Record<string, number | null>;
  }) =>
    request<Prediction>("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
};

export const percent = (value: number, digits = 0) => `${(value * 100).toFixed(digits)}%`;
export const messageOf = (error: unknown) =>
  error instanceof Error ? error.message : "Something went wrong.";
