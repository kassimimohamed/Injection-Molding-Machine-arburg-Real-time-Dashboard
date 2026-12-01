import type {
  KpiOverview,
  Diagnosis,
  DiagnosticChatMessage,
  CycleSensorSamples,
  Machine,
  MaintenanceAction,
  MaintenanceFeedbackRequest,
  MaintenanceOverview,
  Overview,
  RagAnswer,
  QualityDiagnosis,
  MaintenanceSummary,
  MaintenanceTask,
  NotificationOverview,
  AuthUser,
  ManagedUser,
} from "./types";

const PREVIEW_MODE = false;

const API_BASE = "";


async function readJson<T>(
  url: string
): Promise<T> {
  const response = await fetch(
    `${API_BASE}${url}`
  );

  if (!response.ok) {
    throw new Error(
      `Request failed (${response.status})`
    );
  }

  return response.json() as Promise<T>;
}

export async function login(username: string, password: string) {
  const response = await fetch(`${API_BASE}/api/v1/auth/login`, {method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({username,password})});
  if (!response.ok) throw new Error((await response.json().catch(() => null))?.detail || "Anmeldung fehlgeschlagen.");
  return response.json() as Promise<{user:AuthUser}>;
}
export const fetchCurrentUser=()=>readJson<{user:AuthUser}>("/api/v1/auth/me");
export async function logout(){await fetch(`${API_BASE}/api/v1/auth/logout`,{method:"POST"});}
export const fetchUsers=()=>readJson<{users:ManagedUser[]}>("/api/v1/auth/users");
export type UserWrite={username:string;password?:string;role:AuthUser["role"];allowed_tabs:string[];allowed_machines:string[];active:boolean};
async function authWrite(path:string,method:string,body?:unknown){const response=await fetch(`${API_BASE}${path}`,{method,headers:{"Content-Type":"application/json"},body:body===undefined?undefined:JSON.stringify(body)});if(!response.ok)throw new Error((await response.json().catch(()=>null))?.detail||`Benutzerverwaltung fehlgeschlagen (${response.status})`);return response.json();}
export const createUser=(body:UserWrite)=>authWrite("/api/v1/auth/users","POST",body);
export const updateUser=(id:number,body:UserWrite)=>authWrite(`/api/v1/auth/users/${id}`,"PUT",body);
export const deleteUser=(id:number)=>authWrite(`/api/v1/auth/users/${id}`,"DELETE");

export type MaintenanceFilters = {periodicity?:string; subsystem?:string; due_status?:string; workflow_status?:string; source_classification?:string; record_scope?:string; from?:string; to?:string; due_soon?:string; sort_by?:string; sort_direction?:string};
function maintenanceQuery(machineId:string, filters:MaintenanceFilters={}) {
  const q=new URLSearchParams({machine_id:machineId});
  Object.entries(filters).forEach(([k,v])=>{if(v) q.set(k,v)}); return q.toString();
}
export function fetchMaintenanceTasks(machineId:string, filters:MaintenanceFilters={}) {
  return readJson<{machine_id:string;tasks:MaintenanceTask[]}>(`/api/maintenance/tasks?${maintenanceQuery(machineId,filters)}`);
}
export function fetchMaintenanceSummary(machineId:string, filters:MaintenanceFilters={}) {
  return readJson<MaintenanceSummary>(`/api/maintenance/summary?${maintenanceQuery(machineId,filters)}`);
}
export function fetchMaintenancePeriodicities(machineId:string) {
  return readJson<string[]>(`/api/maintenance/periodicities?machine_id=${encodeURIComponent(machineId)}`);
}
export function fetchMaintenanceTaskDetail(id:number) {
  return readJson<{task:MaintenanceTask;history:Array<Record<string,unknown>>;supporting_documentation:Array<Record<string,unknown>>}>(`/api/maintenance/tasks/${id}`);
}
async function maintenanceWrite(path:string, method:string, body:unknown) {
  const response=await fetch(`${API_BASE}${path}`,{method,headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
  if(!response.ok) throw new Error(`Maintenance update failed (${response.status}): ${await response.text()}`);
  return response.json();
}
export const changeMaintenanceStatus=(id:number,body:unknown)=>maintenanceWrite(`/api/maintenance/tasks/${id}/status`,"PATCH",body);
export const planMaintenance=(id:number,body:unknown)=>maintenanceWrite(`/api/maintenance/tasks/${id}/planning`,"PATCH",body);
export const commentMaintenance=(id:number,body:unknown)=>maintenanceWrite(`/api/maintenance/tasks/${id}/comments`,"POST",body);
export const completeMaintenance=(id:number,body:unknown)=>maintenanceWrite(`/api/maintenance/tasks/${id}/complete`,"POST",body);

export type DataExportSource="influx_raw"|"postgres_cycles";
export type DataExportField={name:string;group:string};
export type DataExportRequest={machine_id:string;source:DataExportSource;start:string;end:string;fields:string[];format:"csv"|"xlsx";preview_limit:number};
export type DataExportPreview={row_count:number;has_more:boolean;columns:string[];rows:Array<Record<string,unknown>>};
export function fetchDataExportFields(source:DataExportSource){return readJson<{source:DataExportSource;fields:DataExportField[]}>(`/api/v1/data-export/fields?source=${source}`)}
export async function previewDataExport(body:DataExportRequest):Promise<DataExportPreview>{const response=await fetch(`${API_BASE}/api/v1/data-export/preview`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});if(!response.ok)throw new Error(`Vorschau fehlgeschlagen (${response.status}): ${await response.text()}`);return response.json()}
export async function downloadDataExport(body:DataExportRequest):Promise<void>{const response=await fetch(`${API_BASE}/api/v1/data-export/download`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});if(!response.ok)throw new Error(`Export fehlgeschlagen (${response.status}): ${await response.text()}`);const blob=await response.blob();const disposition=response.headers.get("Content-Disposition")||"";const filename=/filename="?([^";]+)"?/.exec(disposition)?.[1]||`datenexport.${body.format}`;const url=URL.createObjectURL(blob);const link=document.createElement("a");link.href=url;link.download=filename;document.body.appendChild(link);link.click();link.remove();URL.revokeObjectURL(url)}

export type EnergyOverview={machine_id:string;period_start:string;period_end:string;energy_method:string;power_unit:string;energy_unit:string;energiebedarf_assessment:string;price_eur_per_kwh:number|null;current_power_kw:number|null;current_power_timestamp:string|null;current_power_stale:boolean;energy_today_kwh:number|null;energy_week_kwh:number|null;energy_month_kwh:number|null;selected_energy_kwh:number|null;average_operating_power_kw:number|null;peak_power_kw:number|null;cycle_count:number|null;energy_per_cycle_kwh:number|null;idle_energy_kwh:number|null;production_energy_kwh:number|null;idle_energy_percent:number|null;selected_cost_eur:number|null;cost_per_cycle_eur:number|null;baseline_energy_per_cycle_kwh:number|null;baseline_difference_percent:number|null;trend:Array<{time:string;netzleistung_istwert?:number;netzspannung_istwert?:number;zwischenkreisspannung_istwert?:number;effektivstrom_netz_istwert?:number;cumulative_energy_kwh:number;production_fraction:number|null}>;energy_buckets:Array<{time:string;energy_kwh:number;cost_eur:number|null;period:string}>};
export function fetchEnergyOverview(machineId:string,start:string,end:string){const query=new URLSearchParams({machine_id:machineId,start,end});return readJson<EnergyOverview>(`/api/v1/energy/overview?${query}`)}
export function fetchEnergySettings(machineId:string){return readJson<{machine_id:string;price_eur_per_kwh:number|null}>(`/api/v1/energy/settings/${encodeURIComponent(machineId)}`)}
export async function saveEnergySettings(machineId:string,price:number){const response=await fetch(`${API_BASE}/api/v1/energy/settings/${encodeURIComponent(machineId)}`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({price_eur_per_kwh:price})});if(!response.ok)throw new Error(`Energiepreis konnte nicht gespeichert werden (${response.status})`);return response.json() as Promise<{machine_id:string;price_eur_per_kwh:number|null}>}

export function fetchNotifications(machineId: string, historyLimit = 100) {
  return readJson<NotificationOverview>(
    `/api/v1/machines/${encodeURIComponent(machineId)}/notifications?history_limit=${historyLimit}`
  );
}


const previewMachines: Machine[] = [
  {
    machine_id: "arburg_01",
    machine_name: "Arburg",
    machine_type: "injection_molding",
  },
  {
    machine_id: "frais_01",
    machine_name: "Frais",
    machine_type: "cnc_milling",
  },
];

const previewKpis = {
  machine_id: "arburg_01",

  period_start: "2026-08-01T00:00:00",
  period_end: "2026-08-16T23:59:59",

  summary: {
    running_time_h: 214.6,
    downtime_h: 21.4,
    availability_percent: 90.9,
    utilization_percent: 55.9,
    mtbf_h: 53.7,
    mttr_h: 2.1,
    oee_percent: 78.4,
  },

  trend: [
    {
      date: "01.08",
      running_time_h: 14.2,
      downtime_h: 1.8,
      availability_percent: 88.8,
      utilization_percent: 59.2,
      oee_percent: 76.1,
    },
    {
      date: "02.08",
      running_time_h: 15.1,
      downtime_h: 0.9,
      availability_percent: 94.4,
      utilization_percent: 62.9,
      oee_percent: 81.3,
    },
    {
      date: "03.08",
      running_time_h: 13.8,
      downtime_h: 2.2,
      availability_percent: 86.3,
      utilization_percent: 57.5,
      oee_percent: 73.8,
    },
    {
      date: "04.08",
      running_time_h: 15.5,
      downtime_h: 0.5,
      availability_percent: 96.9,
      utilization_percent: 64.6,
      oee_percent: 83.2,
    },
    {
      date: "05.08",
      running_time_h: 14.7,
      downtime_h: 1.3,
      availability_percent: 91.9,
      utilization_percent: 61.3,
      oee_percent: 79.8,
    },
    {
      date: "06.08",
      running_time_h: 12.9,
      downtime_h: 3.1,
      availability_percent: 80.6,
      utilization_percent: 53.8,
      oee_percent: 68.5,
    },
    {
      date: "07.08",
      running_time_h: 15.6,
      downtime_h: 0.4,
      availability_percent: 97.5,
      utilization_percent: 65.0,
      oee_percent: 84.1,
    },
  ],
} as unknown as KpiOverview;

/* ==========================================================================
   PREVIEW PREVENTIVE MAINTENANCE MASTER PLAN
   ========================================================================== */


/*
 * IMPORTANT
 *
 * The values below such as:
 *
 * current operating hours
 * progress
 * completed status
 * due dates
 *
 * are TEST DATA for dashboard visual validation.
 *
 * The maintenance ACTION NAMES and PERIODICITY CATEGORIES
 * are based on the ARBURG documentation.
 *
 * Real counters / dates / statuses will later come from:
 *
 * - SELOGICA
 * - OPC UA
 * - InfluxDB
 * - PostgreSQL maintenance history
 */


const CURRENT_HOURS = 19820;


/* --------------------------------------------------------------------------
   Helper
   -------------------------------------------------------------------------- */

function previewMaintenanceAction(
  input: {
    id: string;

    name: string;

    component: string;

    periodType: MaintenanceAction["period_type"];

    periodValue: number;

    periodLabel: string;

    manualReference: string;

    progress?: number;

    targetHours?: number | null;

    predictedHours?: number | null;

    remainingHours?: number | null;

    status?: MaintenanceAction["status"];

    lastCompletedHours?: number | null;

    lastCompletedAt?: string | null;

    dueAt?: string | null;

    accomplishment?: boolean | null;

    feedback?: string;
  }
): MaintenanceAction {
  const progress =
    input.progress ?? 25;

  return {
    maintenance_id:
      input.id,

    name:
      input.name,

    component:
      input.component,

    period_type:
      input.periodType,

    period_value:
      input.periodValue,

    period_label:
      input.periodLabel,

    current_operating_hours:
      CURRENT_HOURS,

    last_completed_operating_hours:
      input.lastCompletedHours ??
      null,

    target_operating_hours:
      input.targetHours ??
      null,

    predicted_due_operating_hours:
      input.predictedHours ??
      null,

    last_completed_at:
      input.lastCompletedAt ??
      null,

    due_at:
      input.dueAt ??
      null,

    progress_percent:
      progress,

    remaining_hours:
      input.remainingHours ??
      null,

    status:
      input.status ??
      "NOT_RELEASED",

    completion_allowed:
      progress >= 95 &&
      progress <= 105,

    accomplishment:
      input.accomplishment ??
      null,

    feedback:
      input.feedback ??
      "",

    manual_reference:
      input.manualReference,

    data_source_status:
      "PREVIEW",
  };
}


/* ==========================================================================
   MASTER PLAN
   ========================================================================== */

const previewMaintenance: MaintenanceOverview = {
  machine_id:
    "arburg_01",

  current_operating_hours:
    CURRENT_HOURS,

  average_operating_hours_per_day:
    14.2,

  status_summary: {
    not_released: 0,
    released: 0,
    in_progress: 0,
    completed: 0,
    overdue: 0,
  },


  groups: [

    /* ======================================================================
       DAILY / START-UP
       ====================================================================== */

    {
      group_id:
        "daily_startup",

      title:
        "Daily / machine start-up",

      period_type:
        "SHIFT",

      period_value:
        1,

      period_label:
        "Daily / before start-up",

      actions: [

        previewMaintenanceAction({
          id:
            "daily_hydraulic_oil_level",

          name:
            "Check hydraulic oil level",

          component:
            "Hydraulic system",

          periodType:
            "SHIFT",

          periodValue:
            1,

          periodLabel:
            "Daily / before start-up",

          manualReference:
            "7.1.1",

          progress:
            50,
        }),


        previewMaintenanceAction({
          id:
            "daily_electrical_cabinet",

          name:
            "Check electrical cabinet doors are completely closed",

          component:
            "Electrical system",

          periodType:
            "SHIFT",

          periodValue:
            1,

          periodLabel:
            "Daily / before start-up",

          manualReference:
            "7.1.1",

          progress:
            100,

          status:
            "COMPLETED",

          accomplishment:
            true,

          feedback:
            "Cabinet closed correctly.",
        }),


        previewMaintenanceAction({
          id:
            "daily_intervention_guards",

          name:
            "Check machine-frame intervention guards are correctly installed",

          component:
            "Safety system",

          periodType:
            "SHIFT",

          periodValue:
            1,

          periodLabel:
            "Daily / before start-up",

          manualReference:
            "7.1.1",

          progress:
            95,

          status:
            "RELEASED",
        }),


        previewMaintenanceAction({
          id:
            "daily_cooling_supply",

          name:
            "Check cooling-water supply is open",

          component:
            "Cooling system",

          periodType:
            "SHIFT",

          periodValue:
            1,

          periodLabel:
            "Daily / before start-up",

          manualReference:
            "7.1.1",

          progress:
            50,
        }),


        previewMaintenanceAction({
          id:
            "daily_control_accumulator",

          name:
            "Check control-oil accumulator pre-charge pressure",

          component:
            "Hydraulic accumulator",

          periodType:
            "SHIFT",

          periodValue:
            1,

          periodLabel:
            "Daily / before start-up",

          manualReference:
            "7.1.1",

          progress:
            50,
        }),


        previewMaintenanceAction({
          id:
            "daily_hydraulic_accumulator",

          name:
            "Check hydraulic accumulator pre-charge pressure",

          component:
            "Hydraulic accumulator",

          periodType:
            "SHIFT",

          periodValue:
            1,

          periodLabel:
            "Daily / before start-up",

          manualReference:
            "7.1.1",

          progress:
            50,
        }),
      ],
    },


    /* ======================================================================
       SAFETY CHECKS — SHIFT / WEEKLY / TOOL CHANGE
       ====================================================================== */

    {
      group_id:
        "safety_checks",

      title:
        "Safety inspection",

      period_type:
        "EVENT",

      period_value:
        0,

      period_label:
        "Every shift / weekly / after mold change",

      actions: [

        previewMaintenanceAction({
          id:
            "safety_clamp_guard",

          name:
            "Inspect clamping-unit safety guard",

          component:
            "Clamping unit",

          periodType:
            "EVENT",

          periodValue:
            0,

          periodLabel:
            "Shift / weekly / mold change",

          manualReference:
            "1.2.2 checklist",

          progress:
            90,
        }),


        previewMaintenanceAction({
          id:
            "safety_clamp_windows",

          name:
            "Inspect clamping-unit guard viewing windows and mounting",

          component:
            "Clamping unit",

          periodType:
            "EVENT",

          periodValue:
            0,

          periodLabel:
            "Shift / weekly / mold change",

          manualReference:
            "1.2.2 checklist",

          progress:
            90,
        }),


        previewMaintenanceAction({
          id:
            "safety_clamp_guide_rods",

          name:
            "Inspect safety-guard guide rods",

          component:
            "Clamping unit",

          periodType:
            "EVENT",

          periodValue:
            0,

          periodLabel:
            "Shift / weekly / mold change",

          manualReference:
            "1.2.2 checklist",

          progress:
            90,
        }),


        previewMaintenanceAction({
          id:
            "safety_front_switches",

          name:
            "Test front safety-guard switches",

          component:
            "Safety system",

          periodType:
            "EVENT",

          periodValue:
            0,

          periodLabel:
            "Shift / weekly / mold change",

          manualReference:
            "1.2.2 / S151A S151B S152",

          progress:
            97,

          status:
            "RELEASED",
        }),


        previewMaintenanceAction({
          id:
            "safety_rear_switches",

          name:
            "Test rear safety-guard switches",

          component:
            "Safety system",

          periodType:
            "EVENT",

          periodValue:
            0,

          periodLabel:
            "Shift / weekly / mold change",

          manualReference:
            "1.2.2 / S153A S153B S154",

          progress:
            97,

          status:
            "RELEASED",
        }),


        previewMaintenanceAction({
          id:
            "safety_edges",

          name:
            "Test safety edges on powered guard",

          component:
            "Safety system",

          periodType:
            "EVENT",

          periodValue:
            0,

          periodLabel:
            "Shift / weekly / mold change",

          manualReference:
            "1.2.2 / S161 S162",

          progress:
            70,
        }),


        previewMaintenanceAction({
          id:
            "safety_clamping_covers",

          name:
            "Inspect clamping-unit protective covers and intervention plates",

          component:
            "Clamping unit",

          periodType:
            "EVENT",

          periodValue:
            0,

          periodLabel:
            "Shift / weekly / mold change",

          manualReference:
            "1.2.2 checklist",

          progress:
            70,
        }),


        previewMaintenanceAction({
          id:
            "safety_guard_interlock",

          name:
            "Test safety-guard locking / interlock",

          component:
            "Safety system",

          periodType:
            "EVENT",

          periodValue:
            0,

          periodLabel:
            "Shift / weekly / mold change",

          manualReference:
            "1.2.2 checklist",

          progress:
            70,
        }),


        previewMaintenanceAction({
          id:
            "safety_movement_lock",

          name:
            "Verify guards remain locked during machine movement",

          component:
            "Safety system",

          periodType:
            "EVENT",

          periodValue:
            0,

          periodLabel:
            "Shift / weekly / mold change",

          manualReference:
            "1.2.2 checklist",

          progress:
            70,
        }),


        previewMaintenanceAction({
          id:
            "safety_nozzle_cover",

          name:
            "Inspect nozzle safety cover",

          component:
            "Injection unit",

          periodType:
            "EVENT",

          periodValue:
            0,

          periodLabel:
            "Shift / weekly / mold change",

          manualReference:
            "1.2.3 / S202",

          progress:
            70,
        }),


        previewMaintenanceAction({
          id:
            "safety_nozzle_cover_actuator",

          name:
            "Inspect nozzle-cover actuator engagement",

          component:
            "Injection unit",

          periodType:
            "EVENT",

          periodValue:
            0,

          periodLabel:
            "Shift / weekly / mold change",

          manualReference:
            "1.2.3",

          progress:
            70,
        }),


        previewMaintenanceAction({
          id:
            "safety_nozzle_switch",

          name:
            "Inspect nozzle-cover safety switch mounting",

          component:
            "Safety system",

          periodType:
            "EVENT",

          periodValue:
            0,

          periodLabel:
            "Shift / weekly / mold change",

          manualReference:
            "1.2.3",

          progress:
            70,
        }),


        previewMaintenanceAction({
          id:
            "safety_screw_cover",

          name:
            "Inspect screw safety cover",

          component:
            "Injection unit",

          periodType:
            "EVENT",

          periodValue:
            0,

          periodLabel:
            "Shift / weekly / mold change",

          manualReference:
            "1.2.3 / S204",

          progress:
            70,
        }),


        previewMaintenanceAction({
          id:
            "safety_screw_connector",

          name:
            "Inspect screw-cover safety connector",

          component:
            "Injection unit",

          periodType:
            "EVENT",

          periodValue:
            0,

          periodLabel:
            "Shift / weekly / mold change",

          manualReference:
            "1.2.3",

          progress:
            70,
        }),


        previewMaintenanceAction({
          id:
            "safety_injection_interlock",

          name:
            "Verify injection-unit safety interlock function",

          component:
            "Safety system",

          periodType:
            "EVENT",

          periodValue:
            0,

          periodLabel:
            "Shift / weekly / mold change",

          manualReference:
            "1.2.3",

          progress:
            70,
        }),


        previewMaintenanceAction({
          id:
            "safety_cylinder_nut",

          name:
            "Inspect cylinder retaining nut",

          component:
            "Injection unit",

          periodType:
            "EVENT",

          periodValue:
            0,

          periodLabel:
            "Shift / weekly / mold change",

          manualReference:
            "1.2.3",

          progress:
            70,
        }),


        previewMaintenanceAction({
          id:
            "safety_screw_cover_panels",

          name:
            "Inspect screw-cover panels and fastening",

          component:
            "Injection unit",

          periodType:
            "EVENT",

          periodValue:
            0,

          periodLabel:
            "Shift / weekly / mold change",

          manualReference:
            "1.2.3",

          progress:
            70,
        }),


        previewMaintenanceAction({
          id:
            "safety_upper_cylinder_cover",

          name:
            "Inspect upper plasticizing-cylinder cover",

          component:
            "Injection unit",

          periodType:
            "EVENT",

          periodValue:
            0,

          periodLabel:
            "Shift / weekly / mold change",

          manualReference:
            "1.2.3",

          progress:
            70,
        }),


        previewMaintenanceAction({
          id:
            "safety_lower_cylinder_cover",

          name:
            "Inspect lower plasticizing-cylinder cover",

          component:
            "Injection unit",

          periodType:
            "EVENT",

          periodValue:
            0,

          periodLabel:
            "Shift / weekly / mold change",

          manualReference:
            "1.2.3",

          progress:
            70,
        }),
      ],
    },


    /* ======================================================================
       EVERY 3 MONTHS
       ====================================================================== */

    {
      group_id:
        "3months",

      title:
        "Every 3 months",

      period_type:
        "MONTHS",

      period_value:
        3,

      period_label:
        "3 months",

      actions: [

        previewMaintenanceAction({
          id:
            "safety_labels",

          name:
            "Inspect safety labels for completeness and readability",

          component:
            "Safety markings",

          periodType:
            "MONTHS",

          periodValue:
            3,

          periodLabel:
            "At least every 3 months",

          manualReference:
            "1.2.7",

          progress:
            82,

          dueAt:
            "2026-09-01T00:00:00",
        }),
      ],
    },


    /* ======================================================================
       EVERY 5,000 OPERATING HOURS
       ====================================================================== */

    {
      group_id:
        "5000h",

      title:
        "Every 5,000 operating hours",

      period_type:
        "OPERATING_HOURS",

      period_value:
        5000,

      period_label:
        "5,000 h",

      actions: [

        previewMaintenanceAction({
          id:
            "hydraulic_hose_inspection",

          name:
            "Inspect all hydraulic hose lines",

          component:
            "Hydraulic system",

          periodType:
            "OPERATING_HOURS",

          periodValue:
            5000,

          periodLabel:
            "Every 5,000 h",

          manualReference:
            "1.2.5",

          progress:
            96.4,

          targetHours:
            20000,

          predictedHours:
            20000,

          remainingHours:
            180,

          lastCompletedHours:
            15000,

          status:
            "RELEASED",
        }),


        previewMaintenanceAction({
          id:
            "cooling_hose_inspection",

          name:
            "Inspect all cooling-water hoses",

          component:
            "Cooling system",

          periodType:
            "OPERATING_HOURS",

          periodValue:
            5000,

          periodLabel:
            "At least every 5,000 h",

          manualReference:
            "1.2.5",

          progress:
            96.4,

          targetHours:
            20000,

          predictedHours:
            20000,

          remainingHours:
            180,

          lastCompletedHours:
            15000,

          status:
            "RELEASED",
        }),


        previewMaintenanceAction({
          id:
            "hydraulic_filter",

          name:
            "Replace hydraulic oil filter element",

          component:
            "Hydraulic system",

          periodType:
            "OPERATING_HOURS",

          periodValue:
            5000,

          periodLabel:
            "5,000 h / annual / contamination warning",

          manualReference:
            "9.8.3",

          progress:
            96.4,

          targetHours:
            20000,

          predictedHours:
            20000,

          remainingHours:
            180,

          lastCompletedHours:
            15000,

          status:
            "IN_PROGRESS",
        }),


        previewMaintenanceAction({
          id:
            "form_height_lubrication",

          name:
            "Lubricate form-height adjustment",

          component:
            "Clamping unit",

          periodType:
            "OPERATING_HOURS",

          periodValue:
            5000,

          periodLabel:
            "Every 5,000 h",

          manualReference:
            "9.8.14",

          progress:
            96.4,

          targetHours:
            20000,

          predictedHours:
            20000,

          remainingHours:
            180,

          lastCompletedHours:
            15000,

          status:
            "RELEASED",
        }),
      ],
    },


    /* ======================================================================
       EVERY 6 MONTHS
       ====================================================================== */

    {
      group_id:
        "6months",

      title:
        "Every 6 months",

      period_type:
        "MONTHS",

      period_value:
        6,

      period_label:
        "6 months",

      actions: [

        previewMaintenanceAction({
          id:
            "pump_motor_fan",

          name:
            "Inspect and clean pump-motor fan cover",

          component:
            "Pump motor",

          periodType:
            "MONTHS",

          periodValue:
            6,

          periodLabel:
            "Every 6 months",

          manualReference:
            "9.8.11",

          progress:
            98,

          predictedHours:
            19920,

          remainingHours:
            100,

          dueAt:
            "2026-08-20T09:00:00",

          status:
            "RELEASED",
        }),
      ],
    },


    /* ======================================================================
       ANNUAL
       ====================================================================== */

    {
      group_id:
        "annual",

      title:
        "Annual maintenance",

      period_type:
        "MONTHS",

      period_value:
        12,

      period_label:
        "12 months",

      actions: [

        previewMaintenanceAction({
          id:
            "oil_analysis",

          name:
            "Laboratory analysis of hydraulic oil",

          component:
            "Hydraulic system",

          periodType:
            "MONTHS",

          periodValue:
            12,

          periodLabel:
            "Once per year",

          manualReference:
            "9.9.1",

          progress:
            97.5,

          dueAt:
            "2026-08-25T08:00:00",

          status:
            "RELEASED",
        }),


        previewMaintenanceAction({
          id:
            "oil_cooler",

          name:
            "Clean and descale oil cooler",

          component:
            "Hydraulic cooling system",

          periodType:
            "MONTHS",

          periodValue:
            12,

          periodLabel:
            "At least annually",

          manualReference:
            "9.8.3",

          progress:
            108,

          dueAt:
            "2026-07-01T09:00:00",

          status:
            "OVERDUE",

          feedback:
            "Preview overdue task.",
        }),


        previewMaintenanceAction({
          id:
            "hydraulic_safety_valve",

          name:
            "Functional test of hydraulic accumulator safety valve",

          component:
            "Hydraulic accumulator",

          periodType:
            "MONTHS",

          periodValue:
            12,

          periodLabel:
            "At least annually",

          manualReference:
            "9.8.6",

          progress:
            15,

          dueAt:
            "2027-07-10T10:00:00",

          status:
            "COMPLETED",

          accomplishment:
            true,

          feedback:
            "Functional test completed.",
        }),


        previewMaintenanceAction({
          id:
            "cylinder_contact_surfaces",

          name:
            "Inspect and lubricate cylinder-module contact surfaces",

          component:
            "Injection unit",

          periodType:
            "MONTHS",

          periodValue:
            12,

          periodLabel:
            "At least annually",

          manualReference:
            "9.4.1.1",

          progress:
            15,
        }),


        previewMaintenanceAction({
          id:
            "lifting_points",

          name:
            "Inspect screwable lifting points",

          component:
            "Machine structure",

          periodType:
            "MONTHS",

          periodValue:
            12,

          periodLabel:
            "At least annually",

          manualReference:
            "1.2.11",

          progress:
            72,
        }),
      ],
    },


    /* ======================================================================
       EVERY 20,000 OPERATING HOURS
       ====================================================================== */

    {
      group_id:
        "20000h",

      title:
        "Every 20,000 operating hours",

      period_type:
        "OPERATING_HOURS",

      period_value:
        20000,

      period_label:
        "20,000 h",

      actions: [

        previewMaintenanceAction({
          id:
            "hydraulic_oil_change",

          name:
            "Replace hydraulic oil",

          component:
            "Hydraulic system",

          periodType:
            "OPERATING_HOURS",

          periodValue:
            20000,

          periodLabel:
            "Every 20,000 h",

          manualReference:
            "9.8.2",

          progress:
            99.1,

          targetHours:
            20000,

          predictedHours:
            20000,

          remainingHours:
            180,

          status:
            "RELEASED",
        }),


        previewMaintenanceAction({
          id:
            "air_filter_oil_change",

          name:
            "Replace air-filter insert during hydraulic-oil service",

          component:
            "Hydraulic tank ventilation",

          periodType:
            "OPERATING_HOURS",

          periodValue:
            20000,

          periodLabel:
            "At hydraulic oil change",

          manualReference:
            "9.8.2",

          progress:
            99.1,

          targetHours:
            20000,

          predictedHours:
            20000,

          remainingHours:
            180,

          status:
            "RELEASED",
        }),


        previewMaintenanceAction({
          id:
            "main_pump_coupling_ring",

          name:
            "Replace drive-coupling gear ring",

          component:
            "Motor / hydraulic pump coupling",

          periodType:
            "OPERATING_HOURS",

          periodValue:
            20000,

          periodLabel:
            "At oil change / max. approx. 6 years",

          manualReference:
            "9.8.2 + 1.2.6",

          progress:
            99.1,

          targetHours:
            20000,

          predictedHours:
            20000,

          remainingHours:
            180,

          status:
            "RELEASED",
        }),


        previewMaintenanceAction({
          id:
            "form_height_major_service",

          name:
            "Major form-height adjustment lubrication service",

          component:
            "Clamping unit",

          periodType:
            "OPERATING_HOURS",

          periodValue:
            20000,

          periodLabel:
            "Every 20,000 h",

          manualReference:
            "9.8.14",

          progress:
            99.1,

          targetHours:
            20000,

          predictedHours:
            20000,

          remainingHours:
            180,

          status:
            "RELEASED",
        }),
      ],
    },


    /* ======================================================================
       2 YEARS — HIGH DUTY
       ====================================================================== */

    {
      group_id:
        "2years_high_duty",

      title:
        "Every 2 years — high-duty operation",

      period_type:
        "YEARS",

      period_value:
        2,

      period_label:
        "2 years under increased duty",

      actions: [

        previewMaintenanceAction({
          id:
            "hydraulic_hose_replacement_high_duty",

          name:
            "Replace hydraulic hose lines under high-duty operation",

          component:
            "Hydraulic system",

          periodType:
            "YEARS",

          periodValue:
            2,

          periodLabel:
            "2 years under increased duty",

          manualReference:
            "1.2.6",

          progress:
            60,
        }),
      ],
    },


    /* ======================================================================
       EVERY 3 YEARS
       ====================================================================== */

    {
      group_id:
        "3years",

      title:
        "Every 3 years",

      period_type:
        "YEARS",

      period_value:
        3,

      period_label:
        "3 years",

      actions: [

        previewMaintenanceAction({
          id:
            "cooling_hose_replacement",

          name:
            "Replace cooling-water hoses",

          component:
            "Cooling system",

          periodType:
            "YEARS",

          periodValue:
            3,

          periodLabel:
            "Max. every 3 years / earlier if damaged",

          manualReference:
            "1.2.6",

          progress:
            68,
        }),
      ],
    },


    /* ======================================================================
       EVERY 6 YEARS
       ====================================================================== */

    {
      group_id:
        "6years",

      title:
        "Every 6 years",

      period_type:
        "YEARS",

      period_value:
        6,

      period_label:
        "6 years",

      actions: [

        previewMaintenanceAction({
          id:
            "hydraulic_hose_replacement_normal",

          name:
            "Replace hydraulic hose lines under normal operating conditions",

          component:
            "Hydraulic system",

          periodType:
            "YEARS",

          periodValue:
            6,

          periodLabel:
            "Maximum 6 years",

          manualReference:
            "1.2.6",

          progress:
            84,
        }),


        previewMaintenanceAction({
          id:
            "polycarbonate_windows",

          name:
            "Replace polycarbonate safety viewing windows",

          component:
            "Safety guards",

          periodType:
            "YEARS",

          periodValue:
            6,

          periodLabel:
            "Maximum 6 years",

          manualReference:
            "1.2.9",

          progress:
            72,
        }),


        previewMaintenanceAction({
          id:
            "accumulator_bladder",

          name:
            "Preventively replace hydraulic accumulator bladder",

          component:
            "Hydraulic accumulator",

          periodType:
            "YEARS",

          periodValue:
            6,

          periodLabel:
            "6 years",

          manualReference:
            "9.8.6",

          progress:
            93,
        }),
      ],
    },


    /* ======================================================================
       COOLING SYSTEM — CONDITION BASED
       ====================================================================== */

    {
      group_id:
        "cooling_condition",

      title:
        "Cooling system — condition based",

      period_type:
        "CONDITION",

      period_value:
        0,

      period_label:
        "According to contamination / condition",

      actions: [

        previewMaintenanceAction({
          id:
            "cooling_backwash_filter",

          name:
            "Backflush cooling-water filter",

          component:
            "Cooling system",

          periodType:
            "CONDITION",

          periodValue:
            0,

          periodLabel:
            "According to water contamination",

          manualReference:
            "1.1.6.2",

          progress:
            88,
        }),


        previewMaintenanceAction({
          id:
            "cooling_flow_temperature",

          name:
            "Check cooling-water flow rate and return temperature",

          component:
            "Cooling system",

          periodType:
            "CONDITION",

          periodValue:
            0,

          periodLabel:
            "Regularly",

          manualReference:
            "1.1.6.2",

          progress:
            80,
        }),


        previewMaintenanceAction({
          id:
            "cooling_system_descaling",

          name:
            "Descale cooling system",

          component:
            "Cooling system",

          periodType:
            "CONDITION",

          periodValue:
            0,

          periodLabel:
            "Regular / condition based",

          manualReference:
            "1.1.6.2",

          progress:
            92,
        }),
      ],
    },


    /* ======================================================================
       CENTRAL LUBRICATION
       ====================================================================== */

    {
      group_id:
        "central_lubrication",

      title:
        "Central lubrication — cycle/load based",

      period_type:
        "MACHINE_CYCLES",

      period_value:
        0,

      period_label:
        "Machine-cycle / load dependent",

      actions: [

        previewMaintenanceAction({
          id:
            "central_lubrication_counter",

          name:
            "Monitor central-lubrication interval and cycle counter",

          component:
            "Central lubrication",

          periodType:
            "MACHINE_CYCLES",

          periodValue:
            0,

          periodLabel:
            "Calculated from cycles / machine load",

          manualReference:
            "9.8.5",

          progress:
            86,
        }),


        previewMaintenanceAction({
          id:
            "central_lubrication_refill",

          name:
            "Refill central-lubrication lubricant reservoir",

          component:
            "Central lubrication",

          periodType:
            "CONDITION",

          periodValue:
            0,

          periodLabel:
            "According to lubricant level",

          manualReference:
            "9.8.5",

          progress:
            76,
        }),


        previewMaintenanceAction({
          id:
            "central_lubrication_leakage",

          name:
            "Inspect / empty central-lubrication leakage collection",

          component:
            "Central lubrication",

          periodType:
            "CONDITION",

          periodValue:
            0,

          periodLabel:
            "According to condition",

          manualReference:
            "9.8.5",

          progress:
            65,
        }),


        previewMaintenanceAction({
          id:
            "central_lubrication_bleed",

          name:
            "Bleed central lubrication system when air enters the circuit",

          component:
            "Central lubrication",

          periodType:
            "EVENT",

          periodValue:
            0,

          periodLabel:
            "Event based",

          manualReference:
            "9.8.5",

          progress:
            20,
        }),
      ],
    },


    /* ======================================================================
       INJECTION UNIT — MACHINE-SPECIFIC MAINTENANCE PLAN
       ====================================================================== */

    {
      group_id:
        "injection_machine_plan",

      title:
        "Injection unit — SELOGICA / machine maintenance plan",

      period_type:
        "MACHINE_PLAN",

      period_value:
        0,

      period_label:
        "Exact interval from machine maintenance plan",

      actions: [

        previewMaintenanceAction({
          id:
            "gearbox_oil_level",

          name:
            "Check injection-unit gearbox oil level",

          component:
            "Injection unit gearbox",

          periodType:
            "MACHINE_PLAN",

          periodValue:
            0,

          periodLabel:
            "According to machine maintenance plan",

          manualReference:
            "9.8.7",

          progress:
            83,
        }),


        previewMaintenanceAction({
          id:
            "gearbox_oil_topup",

          name:
            "Top up injection-unit gearbox oil if required",

          component:
            "Injection unit gearbox",

          periodType:
            "CONDITION",

          periodValue:
            0,

          periodLabel:
            "Condition based",

          manualReference:
            "9.8.7",

          progress:
            30,
        }),


        previewMaintenanceAction({
          id:
            "gearbox_oil_change",

          name:
            "Change injection-unit gearbox oil",

          component:
            "Injection unit gearbox",

          periodType:
            "MACHINE_PLAN",

          periodValue:
            0,

          periodLabel:
            "According to machine maintenance plan",

          manualReference:
            "9.8.7",

          progress:
            77,
        }),


        previewMaintenanceAction({
          id:
            "gearbox_filter",

          name:
            "Replace injection-unit gearbox oil filter",

          component:
            "Injection unit gearbox",

          periodType:
            "MACHINE_PLAN",

          periodValue:
            0,

          periodLabel:
            "SELOGICA / S971 or S973",

          manualReference:
            "9.8.7 / 9.11",

          progress:
            89,
        }),


        previewMaintenanceAction({
          id:
            "injection_drive_oil",

          name:
            "Change injection-drive oil",

          component:
            "Injection drive",

          periodType:
            "MACHINE_PLAN",

          periodValue:
            0,

          periodLabel:
            "According to machine maintenance plan",

          manualReference:
            "9.8.7",

          progress:
            63,
        }),


        previewMaintenanceAction({
          id:
            "gearbox_guides",

          name:
            "Lubricate gearbox-housing guides",

          component:
            "Injection unit",

          periodType:
            "MACHINE_PLAN",

          periodValue:
            0,

          periodLabel:
            "According to machine maintenance plan",

          manualReference:
            "9.8.7",

          progress:
            91,
        }),
      ],
    },


    /* ======================================================================
       SERVO-ELECTRIC NOZZLE DRIVE
       ====================================================================== */

    {
      group_id:
        "servo_nozzle_drive",

      title:
        "Servo-electric nozzle drive — controller interval",

      period_type:
        "MACHINE_PLAN",

      period_value:
        0,

      period_label:
        "SELOGICA maintenance message",

      actions: [

        previewMaintenanceAction({
          id:
            "servo_nozzle_fluid_level",

          name:
            "Check servo-nozzle-drive hydraulic fluid level",

          component:
            "Servo nozzle drive",

          periodType:
            "CONDITION",

          periodValue:
            0,

          periodLabel:
            "Fluid-level monitoring",

          manualReference:
            "9.8.12",

          progress:
            72,
        }),


        previewMaintenanceAction({
          id:
            "servo_nozzle_oil_change",

          name:
            "Change servo-nozzle-drive hydraulic oil",

          component:
            "Servo nozzle drive",

          periodType:
            "MACHINE_PLAN",

          periodValue:
            0,

          periodLabel:
            "Controller maintenance interval",

          manualReference:
            "9.8.12",

          progress:
            86,
        }),


        previewMaintenanceAction({
          id:
            "servo_nozzle_tank",

          name:
            "Clean servo-nozzle-drive oil tank",

          component:
            "Servo nozzle drive",

          periodType:
            "MACHINE_PLAN",

          periodValue:
            0,

          periodLabel:
            "Controller maintenance interval",

          manualReference:
            "9.8.12",

          progress:
            86,
        }),


        previewMaintenanceAction({
          id:
            "servo_nozzle_suction_filter",

          name:
            "Clean servo-nozzle-drive suction filter",

          component:
            "Servo nozzle drive",

          periodType:
            "MACHINE_PLAN",

          periodValue:
            0,

          periodLabel:
            "Controller maintenance interval",

          manualReference:
            "9.8.12",

          progress:
            86,
        }),


        previewMaintenanceAction({
          id:
            "servo_nozzle_filter",

          name:
            "Replace servo-nozzle-drive oil filter",

          component:
            "Servo nozzle drive",

          periodType:
            "MACHINE_PLAN",

          periodValue:
            0,

          periodLabel:
            "Controller maintenance interval",

          manualReference:
            "9.8.12",

          progress:
            86,
        }),


        previewMaintenanceAction({
          id:
            "servo_nozzle_coupling",

          name:
            "Replace servo-nozzle-drive coupling gear ring during oil service",

          component:
            "Servo nozzle drive",

          periodType:
            "MACHINE_PLAN",

          periodValue:
            0,

          periodLabel:
            "At servo-drive oil change",

          manualReference:
            "9.8.12",

          progress:
            86,
        }),
      ],
    },


    /* ======================================================================
       TEMPERING UNIT
       ====================================================================== */

    {
      group_id:
        "tempering_unit",

      title:
        "Tempering unit — maintenance / condition based",

      period_type:
        "MACHINE_PLAN",

      period_value:
        0,

      period_label:
        "Machine configuration / maintenance requirement",

      actions: [

        previewMaintenanceAction({
          id:
            "tempering_leak_check",

          name:
            "Check tempering circuits for leaks",

          component:
            "Tempering unit",

          periodType:
            "CONDITION",

          periodValue:
            0,

          periodLabel:
            "Regular / condition based",

          manualReference:
            "9.8.8",

          progress:
            91,
        }),


        previewMaintenanceAction({
          id:
            "tempering_drain",

          name:
            "Drain tempering circuit for maintenance",

          component:
            "Tempering unit",

          periodType:
            "EVENT",

          periodValue:
            0,

          periodLabel:
            "During tempering-unit service",

          manualReference:
            "9.8.8",

          progress:
            50,
        }),


        previewMaintenanceAction({
          id:
            "tempering_strainer",

          name:
            "Clean tempering-unit dirt strainer",

          component:
            "Tempering unit",

          periodType:
            "MACHINE_PLAN",

          periodValue:
            0,

          periodLabel:
            "During tempering-unit service",

          manualReference:
            "9.8.8",

          progress:
            94,
        }),


        previewMaintenanceAction({
          id:
            "tempering_refill",

          name:
            "Refill and bleed tempering circuit",

          component:
            "Tempering unit",

          periodType:
            "EVENT",

          periodValue:
            0,

          periodLabel:
            "After maintenance / fluid draining",

          manualReference:
            "9.8.8",

          progress:
            50,
        }),


        previewMaintenanceAction({
          id:
            "tempering_final_leak_check",

          name:
            "Check tempering unit and circuits for leaks after service",

          component:
            "Tempering unit",

          periodType:
            "EVENT",

          periodValue:
            0,

          periodLabel:
            "After tempering-unit service",

          manualReference:
            "9.8.8",

          progress:
            50,
        }),
      ],
    },


    /* ======================================================================
       HYDRAULIC SYSTEM — EVENT BASED
       ====================================================================== */

    {
      group_id:
        "hydraulic_events",

      title:
        "Hydraulic system — event based",

      period_type:
        "EVENT",

      period_value:
        0,

      period_label:
        "After hydraulic work / oil change / long shutdown",

      actions: [

        previewMaintenanceAction({
          id:
            "hydraulic_bleeding",

          name:
            "Bleed hydraulic system",

          component:
            "Hydraulic system",

          periodType:
            "EVENT",

          periodValue:
            0,

          periodLabel:
            "After first fill, oil change, hydraulic work or long shutdown",

          manualReference:
            "9.8.4",

          progress:
            20,
        }),
      ],
    },


    /* ======================================================================
       SELOGICA MACHINE PLAN
       ====================================================================== */

    {
      group_id:
        "selogica_machine_plan",

      title:
        "SELOGICA machine maintenance plan",

      period_type:
        "MACHINE_PLAN",

      period_value:
        0,

      period_label:
        "Machine-specific counter",

      actions: [

        previewMaintenanceAction({
          id:
            "hydraulic_leak_inspection",

          name:
            "Visual inspection of hydraulic system for leaks",

          component:
            "Hydraulic system",

          periodType:
            "MACHINE_PLAN",

          periodValue:
            0,

          periodLabel:
            "Automatic operating-hours counter",

          manualReference:
            "9.11 maintenance point example",

          progress:
            92,
        }),


        previewMaintenanceAction({
          id:
            "electrical_fan_filter",

          name:
            "Replace electrical-cabinet fan filter element",

          component:
            "Electrical system",

          periodType:
            "MACHINE_PLAN",

          periodValue:
            0,

          periodLabel:
            "Automatic operating-hours counter",

          manualReference:
            "9.11 maintenance point example",

          progress:
            81,
        }),
      ],
    },
  ],
};


/* ==========================================================================
   PREVIEW SUMMARY CALCULATION
   ========================================================================== */

{
  const actions =
    previewMaintenance.groups.flatMap(
      (group) =>
        group.actions
    );


  previewMaintenance.status_summary = {
    not_released:
      actions.filter(
        (action) =>
          action.status ===
          "NOT_RELEASED"
      ).length,

    released:
      actions.filter(
        (action) =>
          action.status ===
          "RELEASED"
      ).length,

    in_progress:
      actions.filter(
        (action) =>
          action.status ===
          "IN_PROGRESS"
      ).length,

    completed:
      actions.filter(
        (action) =>
          action.status ===
          "COMPLETED"
      ).length,

    overdue:
      actions.filter(
        (action) =>
          action.status ===
          "OVERDUE"
      ).length,
  };
}

const commonCycleFields = {
  operational_status:
    "INPUT_MAPPING_UNVALIDATED",

  quality_probability: null,
  predicted_quality: null,
  quality_status: "NOT_EVALUATED",
  quality_model_version: null,

  heater_zone_5_setpoint_degc: 230,
  cooling_setpoint_degc: 30,

  model_version:
    "candidate15_20260814_131213",

  node_mapping_version:
    "provisional_node_mapping_v1",

  data_quality_reason: null,

  sample_count: 105,
  cycle_duration_s: 10.2,

  median_sampling_interval_s: 0.1,
  p95_sampling_interval_s: 0.13,

  minimum_field_coverage_percent: 99.4,

  recipe_context_ready: true,
  ready_for_anomaly_scoring: true,
};


const previewOverview: Overview = {
  health_data_source: "preview",
  live_input_mapping_status: "unvalidated",
  live_latest: null,
  machine: {
    machine_id: "arburg_01",
    machine_name: "Arburg",
    machine_type: "injection_molding",
  },

  latest: {
    ...commonCycleFields,

    machine_cycle: 5215,
    cycle_start:
      new Date().toISOString(),

    anomaly_score: 0.42,
    anomaly_threshold: 0.68,

    detector_status: "NORMAL",
    data_quality_status: "READY",
  },

  summary: {
    cycles_in_view: 8,

    anomaly_count: 2,
    normal_count: 6,
    not_evaluated_count: 0,

    data_quality_ready_count: 8,
    data_quality_rejected_count: 0,

    ready_for_anomaly_scoring_count: 8,

    quality_model_status:
      "NOT_EVALUATED",
  },

  cycles: [
    {
      ...commonCycleFields,

      machine_cycle: 5208,

      cycle_start:
        new Date(
          Date.now() - 7 * 60000
        ).toISOString(),

      anomaly_score: 0.31,
      anomaly_threshold: 0.68,

      detector_status: "NORMAL",
      data_quality_status: "READY",
    },

    {
      ...commonCycleFields,

      machine_cycle: 5209,

      cycle_start:
        new Date(
          Date.now() - 6 * 60000
        ).toISOString(),

      anomaly_score: 0.39,
      anomaly_threshold: 0.68,

      detector_status: "NORMAL",
      data_quality_status: "READY",
    },

    {
      ...commonCycleFields,

      machine_cycle: 5210,

      cycle_start:
        new Date(
          Date.now() - 5 * 60000
        ).toISOString(),

      anomaly_score: 0.51,
      anomaly_threshold: 0.68,

      detector_status: "NORMAL",
      data_quality_status: "READY",
    },

    {
      ...commonCycleFields,

      machine_cycle: 5211,

      cycle_start:
        new Date(
          Date.now() - 4 * 60000
        ).toISOString(),

      anomaly_score: 0.74,
      anomaly_threshold: 0.68,

      detector_status: "ANOMALY",
      data_quality_status: "READY",
    },

    {
      ...commonCycleFields,

      machine_cycle: 5212,

      cycle_start:
        new Date(
          Date.now() - 3 * 60000
        ).toISOString(),

      anomaly_score: 0.58,
      anomaly_threshold: 0.68,

      detector_status: "NORMAL",
      data_quality_status: "READY",
    },

    {
      ...commonCycleFields,

      machine_cycle: 5213,

      cycle_start:
        new Date(
          Date.now() - 2 * 60000
        ).toISOString(),

      anomaly_score: 0.71,
      anomaly_threshold: 0.68,

      detector_status: "ANOMALY",
      data_quality_status: "READY",
    },

    {
      ...commonCycleFields,

      machine_cycle: 5214,

      cycle_start:
        new Date(
          Date.now() - 1 * 60000
        ).toISOString(),

      anomaly_score: 0.49,
      anomaly_threshold: 0.68,

      detector_status: "NORMAL",
      data_quality_status: "READY",
    },

    {
      ...commonCycleFields,

      machine_cycle: 5215,

      cycle_start:
        new Date().toISOString(),

      anomaly_score: 0.42,
      anomaly_threshold: 0.68,

      detector_status: "NORMAL",
      data_quality_status: "READY",
    },
  ],
};


export async function fetchMachines():
Promise<Machine[]> {

  if (PREVIEW_MODE) {
    return previewMachines;
  }

  const data =
    await readJson<{
      machines: Machine[];
    }>(
      "/api/v1/machines"
    );

  return data.machines;
}


export function fetchOverview(
  machineId: string
): Promise<Overview> {

  if (
    PREVIEW_MODE &&
    machineId === "arburg_01"
  ) {
    return Promise.resolve(
      previewOverview
    );
  }

  return readJson(
    `/api/v1/dashboard/overview?machine_id=${encodeURIComponent(
      machineId
    )}&limit=2000`
  );
}

export function fetchCycleSensorSamples(
  machineId: string,
  machineCycle: number
): Promise<CycleSensorSamples> {
  return readJson(
    `/api/v1/machines/${encodeURIComponent(machineId)}/cycles/${machineCycle}/samples?limit=10000`
  );
}

export function fetchQualityDiagnosis(machineId: string, machineCycle: number): Promise<QualityDiagnosis> {
  return readJson(
    `/api/v1/machines/${encodeURIComponent(machineId)}/cycles/${machineCycle}/quality-diagnosis`
  );
}

export async function saveManualQualityLabel(machineId: string, machineCycle: number, qualityLabel: 0 | 1) {
  const response = await fetch(
    `${API_BASE}/api/v1/machines/${encodeURIComponent(machineId)}/cycles/${machineCycle}/quality-label`,
    { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ quality_label: qualityLabel }) },
  );
  if (!response.ok) throw new Error(`Qualitätslabel konnte nicht gespeichert werden (${response.status})`);
  return response.json() as Promise<{ machine_cycle: number; actual_quality_label: number; actual_quality_source: string }>;
}

export function fetchDiagnosis(machineId: string, machineCycle?: number): Promise<Diagnosis> {
  const selected = machineCycle == null ? "" : `&machine_cycle=${machineCycle}`;
  return readJson(
    `/api/v1/machines/${encodeURIComponent(machineId)}/diagnosis/latest?top_n=8${selected}`
  );
}

export function fetchDiagnosisCurves(
  machineId: string,
  machineCycle: number
): Promise<import("./types").DiagnosisCurveComparison> {
  return readJson(
    `/api/v1/machines/${encodeURIComponent(machineId)}/cycles/${machineCycle}/diagnosis-curves`
  );
}

export function fetchHealthTrend(
  machineId: string,
  start?: string,
  end?: string,
  recipeScope: "all" | "known" | "unknown" = "all",
): Promise<import("./types").HealthTrend> {
  const query = new URLSearchParams({ recipe_scope: recipeScope });
  if (start) query.set("start", start);
  if (end) query.set("end", end);
  return readJson(
    `/api/v1/machines/${encodeURIComponent(machineId)}/health-trend?${query}`
  );
}

export function fetchRecipeTrend(machineId: string, upto?: number): Promise<import("./types").RecipeTrend> {
  const query = new URLSearchParams({ machine_id: machineId });
  if (upto != null) query.set("upto", String(upto));
  return readJson(`/api/trend?${query}`);
}

export async function askMachineManual(
  machineId: string,
  question: string
): Promise<RagAnswer> {
  const response = await fetch("/api/v1/diagnosis/manual-answer", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ machine_id: machineId, question, top_k: 5 }),
  });
  if (!response.ok) {
    throw new Error(`Manual question failed (${response.status})`);
  }
  return response.json() as Promise<RagAnswer>;
}

export async function askMachineAssistant(
  machineId: string,
  question: string,
  history: DiagnosticChatMessage[]
): Promise<RagAnswer> {
  const historyForContext = boundDiagnosticHistory(history);
  const response = await fetch("/api/v1/machine-assistant/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      machine_id: machineId,
      question,
      history: historyForContext,
      top_k: 5,
    }),
  });
  if (!response.ok) {
    const detail = await response.text();
    throw new Error(`Machine assistant failed (${response.status}): ${detail}`);
  }
  return response.json() as Promise<RagAnswer>;
}

function boundDiagnosticHistory(history: DiagnosticChatMessage[]): DiagnosticChatMessage[] {
  return history.slice(-8).reduceRight<DiagnosticChatMessage[]>(
    (bounded, item) => {
      const used = bounded.reduce((total, entry) => total + entry.content.length, 0);
      const remaining = 24000 - used;
      if (remaining <= 0) return bounded;
      return [{ ...item, content: item.content.slice(0, Math.min(12000, remaining)) }, ...bounded];
    },
    []
  );
}

export async function askDiagnosticAssistant(
  machineId: string,
  machineCycle: number,
  message: string,
  history: DiagnosticChatMessage[]
): Promise<RagAnswer> {
  const historyForContext = boundDiagnosticHistory(history);
  const response = await fetch("/api/v1/diagnosis/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      machine_id: machineId,
      machine_cycle: machineCycle,
      message,
      history: historyForContext,
      top_k: 5,
    }),
  });
  if (!response.ok) {
    const detail = await response.text();
    throw new Error(`Diagnostic assistant failed (${response.status}): ${detail}`);
  }
  return response.json() as Promise<RagAnswer>;
}

export function fetchKpis(
  machineId: string,
  start?: string,
  end?: string
): Promise<KpiOverview> {
  if (
    PREVIEW_MODE &&
    machineId === "arburg_01"
  ) {
    return Promise.resolve(previewKpis);
  }

  const query = new URLSearchParams({machine_id: machineId});
  if (start) query.set("start", start);
  if (end) query.set("end", end);
  return readJson(`/api/v1/dashboard/kpis?${query.toString()}`);
}

export async function createDowntimeEvent(
  machineId: string,
  startTime: string,
  endTime: string,
  reasonId: number,
  comment: string
): Promise<{ status: string; event_id: number }> {
  const response = await fetch(
    "/api/v1/downtime/events",
    {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        machine_id: machineId,
        start_time: startTime,
        end_time: endTime,
        reason_id: reasonId,
        comment: comment || null,
      }),
    }
  );

  if (!response.ok) {
    const detail = await response.text();

    throw new Error(
      `Downtime save failed (${response.status}): ${detail}`
    );
  }

  return response.json() as Promise<{
    status: string;
    event_id: number;
  }>;
}

export function fetchMaintenance(
  machineId: string
): Promise<MaintenanceOverview> {
  if (
    PREVIEW_MODE &&
    machineId === "arburg_01"
  ) {
    return Promise.resolve(
      structuredClone(previewMaintenance)
    );
  }

  return readJson(
    `/api/v1/dashboard/maintenance?machine_id=${encodeURIComponent(
      machineId
    )}`
  );
}


export function submitMaintenanceFeedback(
  request: MaintenanceFeedbackRequest
): Promise<{ stored: boolean }> {
  if (PREVIEW_MODE) {
    console.log(
      "PREVIEW maintenance feedback:",
      request
    );

    return Promise.resolve({
      stored: true,
    });
  }

  /*
   * Later this will POST to a dedicated
   * maintenance-feedback API and database.
   */

  return Promise.reject(
    new Error(
      "Maintenance feedback API not connected."
    )
  );
}
