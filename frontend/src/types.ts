export type Machine = {
  machine_id: string;
  machine_name: string;
  machine_type: string;
};

export type AuthUser = {
  id: number;
  username: string;
  role: "admin" | "technician" | "viewer";
  allowed_tabs: string[];
  allowed_machines: string[];
};

export type ManagedUser = AuthUser & {
  active: boolean;
  created_at: string;
  updated_at: string;
};

export type MachineNotification = {
  id: string;
  code: string | null;
  message: string;
  severity: "critical" | "warning" | "info";
  category: string;
  event_type: string;
  timestamp: string;
  node_id: string | null;
  active: boolean;
};

export type NotificationOverview = {
  machine_id: string;
  active: MachineNotification[];
  history: MachineNotification[];
  counts: { total: number; critical: number; warning: number; info: number };
  source_stale: boolean;
  last_update: string | null;
  refreshed_at: string;
};


export type Cycle = {
  machine_cycle: number;
  cycle_start: string;

  heater_zone_5_setpoint_degc: number | null;
  cooling_setpoint_degc: number | null;

  data_quality_status: string;
  data_quality_reason: string | null;

  sample_count: number | null;
  cycle_duration_s: number | null;
  median_sampling_interval_s: number | null;
  p95_sampling_interval_s: number | null;
  minimum_field_coverage_percent: number | null;

  recipe_context_ready: boolean;
  ready_for_anomaly_scoring: boolean;

  anomaly_score: number | null;
  anomaly_threshold: number | null;
  anomaly_margin_iqr?: number | null;
  anomaly_probability?: number | null;
  confidence_class?: string | null;
  requires_review?: boolean | null;
  detector_status: string;

  shadow_model?: string | null;
  shadow_score?: number | null;
  shadow_threshold?: number | null;
  shadow_margin_iqr?: number | null;
  shadow_status?: string | null;
  shadow_anomaly_probability?: number | null;
  regime_status?: string | null;

  support_aware_score?: number | null;
  support_aware_threshold?: number | null;
  support_aware_status?: string | null;
  support_aware_route?: string | null;
  support_aware_recipe_supported?: boolean | null;

  operational_status: string;

  quality_probability: number | null;
  predicted_quality: number | null;
  actual_quality_label?: number | null;
  actual_quality_source?: string | null;
  quality_status: string;
  quality_model_version: string | null;

  model_version: string;
  node_mapping_version: string;
};


export type Overview = {
  machine: Machine;
  health_data_source: string;
  live_input_mapping_status: string;

  latest: Cycle | null;
  live_latest: Cycle | null;

  summary: {
    cycles_in_view: number;

    anomaly_count: number;
    normal_count: number;
    not_evaluated_count: number;

    data_quality_ready_count: number;
    data_quality_rejected_count: number;

    ready_for_anomaly_scoring_count: number;

    quality_model_status: string;
  };

  cycles: Cycle[];
};

export type QualityDeviation = {
  parameter: string;
  behavior: string;
  unit: string;
  actual_value: number;
  reference_median: number;
  reference_low: number;
  reference_high: number;
  deviation_direction: string;
  standardized_deviation: number;
  recommended_adjustment: string;
};

export type QualityDiagnosis = {
  machine_id: string;
  machine_cycle: number;
  cycle_start: string;
  quality: number | null;
  status: "NOT_BAD" | "TARGET_DATA_UNAVAILABLE" | "NO_GOOD_REFERENCE" | "COMPARISON_AVAILABLE";
  reference_count: number;
  reference_scope?: "exact_recipe" | "same_melt_temperature" | "all_good_cycles";
  deviations: QualityDeviation[];
  curves?: QualityCurveProfile[];
  interpretation_limit?: string;
};

export type QualityCurveProfile = {
  field: string;
  label: string;
  unit: string;
  points: { t: number; cycle: number; median: number; band: [number, number] }[];
};

export type CycleSensorSample = {
  sample_time: string;
  sample_index: number;
  sensor_values: Record<string, number | null>;
};

export type CycleSensorSamples = {
  machine_id: string;
  machine_cycle: number;
  source: "influxdb" | "postgresql_raw_samples";
  sampling: string;
  window_duration_s: number;
  window_anchor: string;
  window_start: string;
  operating_mode_available: boolean;
  count: number;
  samples: CycleSensorSample[];
};

export type DiagnosticContributor = {
  feature: string;
  subsystem: string;
  behavior: string;
  normalized_value: number;
  actual_value?: number | null;
  reference_median?: number | null;
  reference_low?: number | null;
  reference_high?: number | null;
  robust_deviation_iqr?: number | null;
  deviation_direction: string;
  occlusion_score_reduction: number;
  relative_contribution_percent: number;
  possible_interpretation: string;
  recommended_check: string;
  maintenance_rule_status: string;
};

export type Diagnosis = {
  machine_id: string;
  cycle: {
    machine_cycle: number;
    cycle_start: string;
    anomaly_score: number;
    anomaly_threshold: number;
    detector_status: string;
    confidence_class: string | null;
    regime_status: string | null;
  };
  persistence: {
    consecutive_anomalies: number;
    classification: string;
  };
  assessment: {
    classification: string;
    explanation: string;
    data_quality_usable: boolean;
    known_context: boolean;
    high_decision_confidence: boolean;
  };
  method: string;
  score_consistent: boolean;
  causality_warning: string;
  reference_scope?: string;
  reference_count?: number | null;
  contributors: DiagnosticContributor[];
  group_explanation?: {
    method: string;
    original_score: number;
    threshold: number;
    route: string;
    recipe_supported: boolean;
    reference_mode: string;
    reference_count: number;
    confidence: string;
    groups: Array<{
      group: string;
      label: string;
      feature_count: number;
      counterfactual_score: number;
      score_reduction: number;
      relative_contribution_percent: number;
    }>;
    signal_groups: Array<{
      group: string;
      label: string;
      feature_count: number;
      counterfactual_score: number;
      score_reduction: number;
      relative_contribution_percent: number;
    }>;
    top_group_clusters: Record<string, Array<{
      cluster: string;
      label: string;
      feature_count: number;
      features: string[];
      counterfactual_score: number;
      score_reduction: number;
    }>>;
    top_group_features: Record<string, Array<{
      feature: string;
      signal_group: string;
      signal_label: string;
      behavior: "amplitude" | "timing" | "shape";
      reference_deviation: number;
      counterfactual_score: number;
      score_reduction: number;
      relative_contribution_percent: number;
    }>>;
    correlation_threshold: number;
    interpretation_limit: string;
    explanation_confidence?: {
      overall: "high" | "limited" | "insufficient";
      reason?: string;
      fidelity?: { passed: boolean; score_reduction: number; counterfactual_score: number };
      stability?: { status: string; top_group_agreement: number | null };
      specificity?: { passed: boolean; margin: number; ratio_to_next: number | null };
      bootstrap?: { status: string; samples: number; ci_low: number | null; ci_high: number | null };
    };
  };
};

export type HealthTrend = {
  machine_id: string;
  recipe_scope?: "all" | "known" | "unknown";
  timeline_scope?: string;
  known_anomalies_excluded_from_reference?: boolean;
  status: string;
  classification: string;
  cycle_count?: number;
  reference_count?: number;
  reference_definition?: string;
  block_size_cycles: number;
  block_count: number;
  current_drift_index_mad: number;
  normal_band: { low: number; high: number };
  persistence: {
    current_run_blocks: number;
    outside_band_blocks: number;
    outside_band_percent: number;
  };
  coverage: {
    supported_cycles: number;
    unsupported_cycles: number;
    supported_percent: number;
    feature_cycles: number;
    explanation_cycles: number;
    explanation_percent: number;
  };
  /* Legacy fields remain typed while the old component is retained for audit only. */
  warning_percentile?: number;
  current_condition_index?: number;
  current_persistence_cycles?: number;
  explanation_coverage_percent?: number;
  interpretation_limit?: string;
  method_limits?: string[];
  trend_statistics: {
    status: string;
    method?: string;
    slope_per_100_cycles?: number;
    ci_low_per_100_cycles?: number;
    ci_high_per_100_cycles?: number;
    kendall_tau?: number;
    p_value?: number;
    significant?: boolean;
    direction?: string;
  };
  change_points: Array<{ block_index: number; machine_cycle: number; cycle_start: string; before_median: number; after_median: number }>;
  signal_heatmap: Array<{ machine_cycle: number; signal: string; deviation: number | null }>;
  signal_trend_ranking: Array<{
    signal: string; cycle_count: number; slope_per_100_cycles: number; ci_low: number; ci_high: number;
  }>;
  blocks: Array<{
    block_index: number;
    start_cycle: number;
    end_cycle: number;
    cycle_start: string;
    cycle_end: string;
    cycle_count: number;
    drift_index: number;
    q25: number;
    q75: number;
    normal_low: number;
    normal_high: number;
    supported_percent: number;
  }>;
  feature_trend_ranking: Array<{
    feature: string;
    group: string;
    block_count: number;
    current_deviation_mad: number;
    slope_per_100_cycles: number;
    p_value: number;
    q_value: number;
    significant: boolean;
  }>;
  group_trend_ranking: Array<{
    group: string;
    feature_count: number;
    significant_feature_count: number;
    maximum_current_deviation_mad: number;
    median_slope_per_100_cycles: number;
  }>;
  multivariate: {
    status: string;
    component_count?: number;
    explained_variance_percent?: number;
    t2_limit?: number;
    spe_limit?: number;
    current_t2?: number;
    current_spe?: number;
    interpretation?: string;
    points?: Array<{ block_index: number; end_cycle: number; t2: number; spe: number }>;
  };
  forecast: Array<{
    horizon_blocks: number;
    projected_after_cycle: number;
    horizon?: number;
    machine_cycle?: number;
    cycle_start?: string;
    predicted_index: number;
    lower_95: number;
    upper_95: number;
  }>;
  forecast_validation: {
    status: string;
    method?: string;
    horizon_blocks?: number;
    mase?: number;
    reason?: string;
  };
  points: Array<{
    machine_cycle: number;
    cycle_start: string;
    condition_index: number;
    rolling_median: number;
    band_low: number;
    band_high: number;
    detector_status: string;
    recipe_supported: boolean;
  }>;
};

export type RecipeTrend = {
  status: "AVAILABLE" | "INSUFFICIENT_DATA";
  machine_id: string;
  upto: number | null;
  latest_cycle?: number;
  config: { lambda: number; cusum_k: number; cusum_h: number; alarm_sigma: number; window_cycles: number; persistence_cycles: number; minimum_segment_cycles: number };
  points: Array<{ cycle: number; cycle_start: string; recipe_id: string; recipe_label: string; score: number; threshold: number; z: number; ewma: number; cusum: number; cusum_alarm: boolean }>;
  recipes?: Array<{ recipe_id: string; recipe_label: string }>;
  summary?: { condition: "Stabil" | "Beobachten" | "Auffällig"; condition_icon: string; current_z: number; current_ewma: number; alarm_limit: number; persistence: number; cusum_alarm_count: number; last_change_cycle: number | null };
  trends?: Array<RecipeTrendStatistic>;
  pooled_trend?: RecipeTrendStatistic;
  recipes_disagree?: boolean;
  machine_statement?: string;
  stages?: Array<{ start_cycle: number; end_cycle: number; mean_ewma: number; cycle_count: number }>;
  change_point_method?: string;
  coverage: { available_cycles: number; included_cycles: number; unsupported_cycles: number; excluded_experimental_anomalies: number; reference_cycles?: number };
  limitations?: string[];
  reference_definition?: string;
  recipe_definition?: string;
};

export type RecipeTrendStatistic = {
  recipe_id: string; recipe_label: string; cycle_count: number; sen_slope_per_100_cycles: number;
  kendall_s: number; variance: number; z_value: number; p_value: number; significant: boolean;
  direction: string; hamed_rao_p_value?: number | null;
};

export type DiagnosisCurvePoint = {
  time_s: number;
  actual: number | null;
  actual_outside?: number | null;
  reference_median?: number | null;
  reference_band?: [number, number] | null;
  [referenceKey: `reference_${number}`]: number | null;
};

export type DiagnosisCurveComparison = {
  status: string;
  machine_cycle?: number;
  reference_machine_cycles?: number[];
  reference_count?: number;
  reference_scope?: string;
  reference_confidence?: string;
  reference_score_summary?: {
    normal_cycle_count: number;
    mean: number | null;
    median: number | null;
    q95: number | null;
    selected_cycle_score: number;
    selected_percentile: number | null;
    comparison: "reference_like" | "above_normal_reference" | "limited_reference";
  };
  available_reference_signals?: number;
  signals: Array<{
    field: string;
    label: string;
    unit: string;
    points: DiagnosisCurvePoint[];
  }>;
};

export type RagEvidence = {
  citation_id: string;
  document: string;
  page: number;
  similarity: number;
  text: string;
};

export type RagAnswer = {
  machine_id: string;
  question: string;
  status: "answered" | "answer_missing_citations" | "insufficient_evidence";
  answer: string;
  best_similarity: number;
  model?: string;
  evidence: RagEvidence[];
  machine_cycle?: number;
  diagnostic_context?: {
    consecutive_anomalies: number;
    top_drivers: DiagnosticContributor[];
  };
};

export type DiagnosticChatMessage = {
  role: "user" | "assistant";
  content: string;
};

export type KpiSummary = {
  total_completed_cycles: number;

  ready_cycles: number;

  rejected_cycles: number;

  normal_cycles: number;

  anomalous_cycles: number;

  average_cycle_time_s: number | null;

  median_cycle_time_s: number | null;

  cycles_per_operating_hour: number | null;

  idle_time_h: number | null;

  anomaly_rate_percent: number | null;

  data_quality_ready_percent: number | null;

  cycle_operating_time_h: number | null;

  operating_time_h: number | null;

  available_time_h: number | null;

  downtime_h: number | null;

  downtime_event_count: number;

  availability_percent: number | null;

  utilization_percent: number | null;

  mtbf_h: number | null;

  mttr_h: number | null;

  performance_percent: number | null;

  quality_percent: number | null;

  quality_evaluated_cycles: number;

  quality_good_cycles: number;

  quality_bad_cycles: number;

  oee_recipe_matched_cycles: number;

  oee_frozen_reference_cycles: number;

  oee_provisional_reference_cycles: number;

  oee_quality_evaluated_cycles: number;

  oee_quality_percent: number | null;

  oee_percent: number | null;


};

export type KpiTrendPoint = {
  date: string;
  completed_cycles: number;
  average_cycle_time_s: number | null;
  anomaly_rate_percent: number | null;
  data_quality_ready_percent: number | null;
  running_time_h: number | null;
  operating_time_h: number | null;
  idle_time_h: number | null;
  downtime_h: number;
  availability_percent: number | null;
  utilization_percent: number | null;
  mtbf_h: number | null;
  mttr_h: number | null;
  performance_percent: number | null;
  quality_percent: number | null;
  quality_evaluated_cycles: number;
  quality_good_cycles: number;
  quality_bad_cycles: number;
  oee_percent: number | null;
};

export type KpiOverview = {
  machine_id: string;
  period_start: string;
  period_end: string;
  source: string;
  summary: KpiSummary;
  trend: KpiTrendPoint[];
  unavailable_requirements: Record<string, string>;
};

export type MaintenanceStatus =
  | "NOT_RELEASED"
  | "RELEASED"
  | "IN_PROGRESS"
  | "COMPLETED"
  | "OVERDUE";


export type MaintenancePeriodType =
  | "OPERATING_HOURS"
  | "MACHINE_CYCLES"
  | "MONTHS"
  | "YEARS"
  | "SHIFT"
  | "WEEKLY"
  | "EVENT"
  | "CONDITION"
  | "MACHINE_PLAN";


export type MaintenanceAction = {
  maintenance_id: string;

  name: string;

  component: string;

  period_type: MaintenancePeriodType;

  period_value: number;

  period_label: string;

  current_operating_hours: number;

  last_completed_operating_hours:
    number | null;

  target_operating_hours:
    number | null;

  predicted_due_operating_hours:
    number | null;

  last_completed_at:
    string | null;

  due_at:
    string | null;

  progress_percent: number;

  remaining_hours:
    number | null;

  status: MaintenanceStatus;

  completion_allowed: boolean;

  accomplishment:
    boolean | null;

  feedback: string;

  manual_reference: string;

  data_source_status:
    | "PREVIEW"
    | "SELOGICA_PENDING"
    | "MANUAL_PENDING";
};


export type MaintenanceGroup = {
  group_id: string;

  title: string;

  period_type: MaintenancePeriodType;

  period_value: number;

  period_label: string;

  actions: MaintenanceAction[];
};


export type MaintenanceStatusSummary = {
  not_released: number;

  released: number;

  in_progress: number;

  completed: number;

  overdue: number;
};


export type MaintenanceOverview = {
  machine_id: string;

  current_operating_hours: number;

  average_operating_hours_per_day: number;

  groups: MaintenanceGroup[];

  status_summary:
    MaintenanceStatusSummary;
};


export type MaintenanceFeedbackRequest = {
  maintenance_id: string;

  machine_id: string;

  accomplished: boolean;

  feedback: string;

  submitted_at: string;
};

export type MaintenanceDueStatus = "NOT_DUE" | "UPCOMING" | "DUE" | "OVERDUE" | "COUNTER_UNAVAILABLE" | "COUNTER_STALE" | "COUNTER_RESET" | "CONDITION_REQUIRED";
export type MaintenanceWorkflowStatus = "NOT_STARTED" | "PREPARATION" | "PLANNED" | "SCHEDULED" | "RELEASED" | "IN_PROGRESS" | "ON_HOLD" | "COMPLETED" | "CLOSED" | "CANCELLED";
export type MaintenanceTask = {
  id: number; machine_id: string; arburg_job_number: string | null; task_name: string;
  component_subsystem: string; description: string | null; source_classification: string;
  interval_value: number | null; interval_unit: string | null; counter_basis: string;
  condition_code: string | null; effect: string | null; document_name: string | null;
  document_page: string | null; supporting_excerpt: string | null;
  workflow_status: MaintenanceWorkflowStatus; last_completed_at: string | null;
  last_completed_counter: number | null; next_due_counter?: number | null;
  next_due_date?: string | null; assigned_to: string | null; planned_date: string | null;
  due_status: MaintenanceDueStatus; remaining: number | null; overdue_by: number | null; current_counter: number | null;
  counter_timestamp: string | null; periodicity: string;
  operational: boolean; superseded_by_task_id: number | null; mapping_status: string;
  manufacturer_job_number: number | null; instruction_available: boolean;
  instruction_url: string | null; instruction_source: string | null;
  instruction_source_pages: number[] | null;
};
export type MaintenanceSummary = {
  machine_id: string; total_active: number; completed_in_period: number;
  due: Record<string, number>; workflow: Record<string, number>;
  due_status: Record<string, number>; workflow_status: Record<string, number>;
  remaining_hours_buckets: Record<string, number>;
  completion_by_month: Array<{month:string;count:number}>; due_soon_hours: number;
  counters: Record<string, {value:number|null; timestamp:string|null; available:boolean; stale:boolean; reset:boolean; source_field:string}>;
};
