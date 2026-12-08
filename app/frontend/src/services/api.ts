// Typed client for the FastAPI backend. Types mirror backend/app/schemas/response.py.

export interface Check {
  name: string;
  passed: boolean;
  description: string;
  details: string[];
}

export interface Validation {
  passed: boolean;
  intent_preserved: boolean;
  constraints_preserved: boolean;
  requirements_preserved: boolean;
  missing_information: string[];
  checks: Check[];
}

export interface Candidate {
  text: string;
  source: "model" | "rule_based_cleanup";
  accepted: boolean;
  optimized_tokens: number;
  tokens_saved: number;
  reduction_percentage: number;
  semantic_score: number | null;
  reasons: string[];
  model: string | null;
  quality_score: number | null;
}

export type Mode = "token_efficient" | "balanced" | "performance";
export type Role = "auto" | "developer" | "student" | "writer" | "researcher" | "business" | "general";

export const MODES: { id: Mode; icon: string; label: string; hint: string; similarity: number }[] = [
  { id: "token_efficient", icon: "⚡", label: "Token-efficient", hint: "Shortest safe prompt (saves ≥ 15%)", similarity: 0.85 },
  { id: "balanced", icon: "⚖️", label: "Balanced", hint: "Light trim, keeps wording close", similarity: 0.9 },
  { id: "performance", icon: "🚀", label: "Performance", hint: "Rewrites and adds role guidance (longer)", similarity: 0.7 },
];

export const ROLES: { id: Role; label: string }[] = [
  { id: "auto", label: "Auto-detect" },
  { id: "developer", label: "Developer" },
  { id: "student", label: "Student" },
  { id: "writer", label: "Writer" },
  { id: "researcher", label: "Researcher" },
  { id: "business", label: "Business" },
  { id: "general", label: "General" },
];

export interface OptimizeResponse {
  original_prompt: string;
  optimized_prompt: string;
  original_tokens: number;
  optimized_tokens: number;
  tokens_saved: number;
  reduction_percentage: number;
  semantic_score: number | null;
  accepted: boolean;
  reason: string;
  source: "model" | "rule_based_cleanup" | "original";
  token_encoding: string;
  validation: Validation | null;
  rejection_reasons: string[];
  best_candidate: Candidate | null;
  candidates: Candidate[];
  notes: string[];
  timings_ms: Record<string, number>;
  mode: Mode;
  role: Exclude<Role, "auto">;
  role_source: "user" | "classifier" | "default";
  role_confidence: number | null;
}

export interface Health {
  status: "ok" | "degraded";
  model_loaded: boolean;
  semantic_model_loaded: boolean;
  device: string;
  semantic_device: string;
  compress_loaded: boolean;
  enhance_loaded: boolean;
  enhance_available: boolean;
  classifier_loaded: boolean;
  classifier_version: number;
  modes: Mode[];
  token_encoding: string;
  errors: string[];
}

// Empty base = same origin; Vite proxies /api to the backend. Override with VITE_API_BASE_URL.
const BASE_URL: string = import.meta.env.VITE_API_BASE_URL ?? "";

export class ApiError extends Error {
  constructor(message: string, public status?: number) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit, timeoutMs = 120_000): Promise<T> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  let res: Response;
  try {
    res = await fetch(`${BASE_URL}${path}`, { ...init, signal: controller.signal });
  } catch (err) {
    const aborted = err instanceof DOMException && err.name === "AbortError";
    throw new ApiError(aborted ? "The request timed out." : "Cannot reach the backend. Is it running on port 8000?");
  } finally {
    clearTimeout(timer);
  }
  if (!res.ok) {
    let detail = `Request failed with status ${res.status}`;
    try {
      const body = await res.json();
      if (typeof body.detail === "string") detail = body.detail;
      else if (Array.isArray(body.detail)) detail = body.detail.map((d: { msg: string }) => d.msg).join("; ");
    } catch {
      /* keep default message */
    }
    throw new ApiError(detail, res.status);
  }
  return (await res.json()) as T;
}

export function optimizePrompt(prompt: string, mode: Mode = "balanced", role: Role = "auto"): Promise<OptimizeResponse> {
  // Performance mode loads its model on the first request, so allow it more time.
  return request<OptimizeResponse>("/api/optimize", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ prompt, mode, role }),
  }, mode === "performance" ? 240_000 : 120_000);
}

export function getHealth(): Promise<Health> {
  return request<Health>("/api/health", undefined, 10_000);
}
