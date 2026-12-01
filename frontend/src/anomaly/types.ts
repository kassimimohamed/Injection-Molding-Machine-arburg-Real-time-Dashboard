export type Status = "OK" | "Auffällig" | "Nicht bewertet";

export interface CycleRow {
  cycle_id: string;
  origin: "historisch" | "live" | "synthetisch";
  machine_cycle: number | null;
  split: string | null;
  cycle_start: string;
  cycle_end: string | null;
  recipe: string | null;
  recipe_known: boolean | null;
  score: number | null;
  tau: number;
  status: Status;
  reason: string | null;
  latency_s: number | null;
  recipe_cycles: number | null;          // Zyklen dieser Rezeptur in der Datenbank
  recipe_train_cycles: number | null;    // davon in den Trainingsdaten des Modells
  t2_spe: T2Spe | null;                  // nur Zusatzinformation, Alarm bleibt A / Autoencoder
}

// Hotelling-T² und SPE der PCA mit Grenzwerten (Konfiguration B / T² + SPE der Validierung)
export interface T2Spe {
  t2: number;
  spe: number;
  t2_limit: number;
  spe_limit: number;
  q: number;
  t2_over: boolean;
  spe_over: boolean;
}

export interface Summary {
  cycles: number;
  flagged: number;
  not_rated: number;
  rated: number;
  alarm_rate: number | null;
}

export interface SignalCurves {
  cycle: (number | null)[];
  median: (number | null)[];
  peers: (number | null)[][];
}

export interface Curves {
  cycle_id: string;
  recipe: string | null;
  recipe_known: boolean | null;
  time_s: (number | null)[];
  peer_ids: string[];
  signals: Record<string, SignalCurves>;
}

export interface FeatureContribution {
  feature: string;
  shap: number | null;
  z: number;
}

export interface SignalContribution {
  signal: string;
  shap: number;
  z: number;
  features: FeatureContribution[];
}

export interface SubsystemContribution {
  subsystem: string;
  n_features: number;
  shap: number;
  z: number;
  signals: SignalContribution[];
}

export interface Explanation {
  cycle_id: string;
  status: Status;
  reason: string | null;
  score: number | null;
  tau: number;
  recipe: string | null;
  recipe_known: boolean | null;
  origin: string;
  cycle_start: string;
  shap_status: "fertig" | "läuft" | "nicht angefordert" | "nicht verfügbar";
  shap_seconds?: number;
  recipe_cycles: number | null;
  recipe_train_cycles: number | null;
  t2_spe: T2Spe | null;
  subsystems: SubsystemContribution[] | null;
}

export type RangeInfo = Record<string, { first: string; last: string; cycles: number }>;

// Vergleichspunkte [T², SPE] der normalen Zyklen für das T²/SPE-Diagramm
export interface T2SpeReference {
  limits: { q: number; t2: number; spe: number };
  training: [number, number][];
  validation: [number, number][];
}
