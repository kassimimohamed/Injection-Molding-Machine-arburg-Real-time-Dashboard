import type { CycleRow, Curves, Explanation, RangeInfo, Summary, T2SpeReference } from "./types";

async function readJson<T>(path: string): Promise<T> {
  const response = await fetch(path);
  if (!response.ok) {
    let detail = `${response.status}`;
    try {
      detail = (await response.json()).detail ?? detail;
    } catch {
      /* Antwort ohne JSON */
    }
    throw new Error(detail);
  }
  return response.json() as Promise<T>;
}

function period(from: string, to: string, extra: Record<string, string> = {}) {
  return new URLSearchParams({ from, to, ...extra }).toString();
}

export const fetchRange = () => readJson<RangeInfo>("/api/range");
export const fetchCycles = (from: string, to: string, includeSynthetic = false) =>
  readJson<{ tau: number; cycles: CycleRow[] }>(
    `/api/cycles?${period(from, to, includeSynthetic ? { include_synthetic: "true" } : {})}`,
  );
export const fetchSummary = (from: string, to: string) => readJson<Summary>(`/api/summary?${period(from, to)}`);
export const fetchCurves = (id: string, peers: "ok" | "all" = "all") =>
  readJson<Curves>(`/api/cycles/${encodeURIComponent(id)}/curves?peers=${peers}`);
export const fetchExplanation = (id: string, shap: boolean) =>
  readJson<Explanation>(`/api/cycles/${encodeURIComponent(id)}/explain${shap ? "?shap=true" : ""}`);
export const fetchHealth = () => readJson<{ ready: boolean; error: string | null }>("/api/health");
export const fetchT2SpeReference = () => readJson<T2SpeReference>("/api/t2spe/reference");
