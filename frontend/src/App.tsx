import { useEffect, useMemo, useState } from "react";
import type { Dispatch, SetStateAction } from "react";

import {
  Activity,
  BarChart3,
  BatteryCharging,
  Bell,
  ChevronLeft,
  CircleGauge,
  ClipboardCheck,
  Database,
  Download,
  Factory,
  HeartPulse,
  LoaderCircle,
  LockKeyhole,
  LogOut,
  MessageCircle,
  Menu,
  RefreshCw,
  ShieldCheck,
  Send,
  Trash2,
  TrendingUp,
  UserCog,
  Wrench,
  X,
} from "lucide-react";

import {
  Bar,
  BarChart,
  Area,
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  LineChart,
  Pie,
  PieChart,
  ReferenceDot,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import {
  fetchKpis,
  fetchDiagnosis,
  fetchDiagnosisCurves,
  fetchHealthTrend,
  createDowntimeEvent,
  fetchMachines,
  fetchMaintenance,
  askDiagnosticAssistant,
  askMachineAssistant,
  fetchOverview,
  fetchNotifications,
  fetchCycleSensorSamples,
  submitMaintenanceFeedback,
  login,
  logout,
  fetchCurrentUser,
  fetchUsers,
  createUser,
  updateUser,
  deleteUser,
} from "./api";

import type {
  Cycle,
  CycleSensorSamples,
  KpiOverview,
  Diagnosis,
  DiagnosisCurveComparison,
  DiagnosticChatMessage,
  Machine,
  MaintenanceAction,
  MaintenanceOverview,
  NotificationOverview,
  Overview,
  RagAnswer,
  AuthUser,
  ManagedUser,
  HealthTrend,
} from "./types";
import { AnomalyView } from "./anomaly/AnomalyView";
import { DemoBanner, DemoLoginHint } from "./DemoBanner";
import {MaintenanceManagement} from "./MaintenanceManagement";
import {DataExport} from "./DataExport";
import {EnergyTab} from "./EnergyTab";
import {ProductQualityTab} from "./ProductQualityTab";


/* ==========================================================================
   Navigation
   ========================================================================== */

type Section =
  | "health"
  | "diagnosis"
  | "quality"
  | "kpis"
  | "maintenance"
  | "energy"
  | "alerts"
  | "admin"
  | "data";


const nav = [
  {
    id: "health" as Section,
    label: "Maschinenzustand",
    icon: HeartPulse,
  },
  {
    id: "diagnosis" as Section,
    label: "Diagnose",
    icon: Activity,
  },
  {
    id: "quality" as Section,
    label: "Produktqualität",
    icon: ClipboardCheck,
  },
  {
    id: "kpis" as Section,
    label: "Produktionskennzahlen",
    icon: BarChart3,
  },
  {
    id: "maintenance" as Section,
    label: "Vorbeugende Wartung",
    icon: Wrench,
  },
  {
    id: "energy" as Section,
    label: "Energie",
    icon: BatteryCharging,
  },
  {
    id: "alerts" as Section,
    label: "Meldungen & Alarme",
    icon: Bell,
  },
  {
    id: "admin" as Section,
    label: "Administration",
    icon: UserCog,
  },
  {
    id: "data" as Section,
    label: "Datenexport",
    icon: Database,
  },
];


const images: Record<string, string> = {
  arburg_01: "/assets/arburg-machine.png",
  frais_01: "/assets/frais-machine.png",
};


/* ==========================================================================
   Helpers
   ========================================================================== */

function formatNumber(
  value: number | null | undefined,
  digits = 3
): string {
  if (
    value === null ||
    value === undefined ||
    !Number.isFinite(value)
  ) {
    return "--";
  }

  return value.toFixed(digits);
}

function diagnosticFeatureLabel(feature: string | undefined, signalLabel: string | undefined): string {
  if (!feature) return "--";
  const signal = signalLabel ?? "Merkmal";
  const fft = feature.match(/__fft_coefficient__attr_\"(real|imag|abs|angle)\"__coeff_(\d+)/);
  if (fft) {
    const component = { real: "Realteil", imag: "Imaginärteil", abs: "Betrag", angle: "Phase" }[fft[1]];
    return `${signal}: FFT-Koeffizient ${fft[2]} (${component})`;
  }
  const knownSuffixes: Array<[string, string]> = [
    ["active_peak", "aktiver Spitzenwert"],
    ["time_to_peak_ratio", "relative Zeit bis zum Spitzenwert"],
    ["rise_slope_true_time", "Anstiegsgradient"],
    ["active_area_per_second", "aktive Fläche pro Sekunde"],
    ["active_rms", "Effektivwert in der aktiven Phase"],
    ["active_abs_peak", "absoluter Spitzenwert"],
    ["stroke_range", "Hubbereich"],
    ["end_position", "Endposition"],
    ["cycle_median", "Zyklusmedian"],
  ];
  const match = knownSuffixes.find(([suffix]) => feature.endsWith(suffix));
  return match ? `${signal}: ${match[1]}` : `${signal}: ${feature.replaceAll("_", " ")}`;
}


function formatPercent(
  value: number | null | undefined
): string {
  if (
    value === null ||
    value === undefined ||
    !Number.isFinite(value)
  ) {
    return "--";
  }

  return `${value.toFixed(1)}%`;
}


function formatTime(
  value: string | null | undefined
): string {
  if (!value) {
    return "--";
  }

  return new Date(value).toLocaleString();
}


function boolText(
  value: boolean | null | undefined
): string {
  if (value === true) {
    return "JA";
  }

  if (value === false) {
    return "NEIN";
  }

  return "--";
}


function confidenceLabel(value: string | null | undefined): string {
  if (value === "reliable_anomaly") return "Hoch: Anomalie";
  if (value === "reliable_normal") return "Hoch: normal";
  if (value === "uncertain") return "Unsicher";
  return "--";
}

function statusLabel(value: string | null | undefined): string {
  const labels: Record<string, string> = {
    NORMAL: "NORMAL",
    ANOMALY: "AUFFÄLLIG",
    ANOMALOUS: "AUFFÄLLIG",
    WATCH: "BEOBACHTEN",
    READY: "BEREIT",
    REJECTED: "ABGELEHNT",
    NOT_EVALUATED: "NICHT BEWERTET",
    INSUFFICIENT_HISTORY: "ZU WENIG VERLAUFSDATEN",
  };
  return value ? labels[value] ?? value : "--";
}


function detectorClass(
  status: string | undefined
): string {
  if (status === "NORMAL") {
    return "normal";
  }

  if (status === "ANOMALY") {
    return "anomaly";
  }

  return "";
}


function dataQualityClass(
  status: string | undefined
): string {
  if (status === "READY") {
    return "normal";
  }

  if (status === "REJECTED") {
    return "anomaly";
  }

  return "";
}


function maintenanceStatusClass(
  status: string
): string {
  if (status === "COMPLETED") {
    return "normal";
  }

  if (status === "OVERDUE") {
    return "anomaly";
  }

  if (
    status === "RELEASED" ||
    status === "IN_PROGRESS"
  ) {
    return "warning";
  }

  return "";
}


/**
 * User requirement:
 *
 * Maintenance completion can only be
 * confirmed when the maintenance counter
 * is inside ±5 % of the target.
 *
 * Therefore:
 *
 * 95 % <= progress <= 105 %
 */
function maintenanceCompletionAllowed(
  action: MaintenanceAction
): boolean {
  return (
    action.progress_percent >= 95 &&
    action.progress_percent <= 105
  );
}

type MaintenanceView =
  | "due"
  | "upcoming"
  | "progress"
  | "completed"
  | "all";


function maintenanceSection(
  action: MaintenanceAction
): MaintenanceView {
  if (action.status === "COMPLETED") {
    return "completed";
  }

  if (action.status === "IN_PROGRESS") {
    return "progress";
  }

  if (
    action.status === "RELEASED" ||
    action.status === "OVERDUE"
  ) {
    return "due";
  }

  return "upcoming";
}
/* ==========================================================================
   Machine selection
   ========================================================================== */

function MachineSelection({
  machines,
  onSelect,
}: {
  machines: Machine[];
  onSelect: (machine: Machine) => void;
}) {
  return (
    <main className="selector-page">
      <DemoBanner />
      <header className="selector-header">
        <div>
          <span className="eyebrow">
            Predictive maintenance
          </span>

        <h1>Maschinenübersicht</h1>
        </div>

        <div className="system-state">
          <span className="status-dot" />
          Monitoring workspace
        </div>
      </header>


      <section
        className="machine-grid"
        aria-label="Maschine auswählen"
      >
        {machines.map((machine) => (
          <button
            className="machine-tile"
            key={machine.machine_id}
            onClick={() =>
              onSelect(machine)
            }
          >
            <img
              src={
                images[
                  machine.machine_id
                ]
              }
              alt={`${machine.machine_name} machine`}
            />

            <span className="machine-tile-body">
              <span>
                <strong>
                  {machine.machine_name}
                </strong>

                <small>
                  {machine.machine_type.replaceAll(
                    "_",
                    " "
                  )}
                </small>
              </span>

              <span className="open-label">
                Open workspace

                <CircleGauge
                  size={18}
                />
              </span>
            </span>
          </button>
        ))}
      </section>
    </main>
  );
}


/* ==========================================================================
   Empty
   ========================================================================== */

function Empty({
  text,
}: {
  text: string;
}) {
  return (
    <div className="empty">
      <Activity size={30} />

      <p>{text}</p>
    </div>
  );
}

function MachineAssistantWidget({
  machine,
  conversation,
  setConversation,
}: {
  machine: Machine;
  conversation: DiagnosticChatMessage[];
  setConversation: Dispatch<SetStateAction<DiagnosticChatMessage[]>>;
}) {
  const [question, setQuestion] = useState("");
  const [answer, setAnswer] = useState<RagAnswer | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [open, setOpen] = useState(false);

  const sendQuestion = async () => {
    const currentQuestion = question.trim();
    if (loading || currentQuestion.length < 2) return;
    setLoading(true);
    setError("");
    try {
      const result = await askMachineAssistant(
        machine.machine_id, currentQuestion, conversation
      );
      setAnswer(result);
      setConversation((current) => [...current,
        { role: "user", content: currentQuestion },
        { role: "assistant", content: result.answer }
      ]);
      setQuestion("");
    } catch (reason) {
        setError(reason instanceof Error ? reason.message : "Maschinenassistent nicht verfügbar");
    } finally {
      setLoading(false);
    }
  };

  return <div className="machine-assistant-widget">
      {open && <section className="machine-assistant-panel" aria-label="Maschinenassistent">
      <header className="machine-assistant-header">
          <div><MessageCircle size={20} /><strong>ARBURG-Maschinenassistent</strong></div>
          <button type="button" onClick={() => setOpen(false)} title="Assistent schließen" aria-label="Assistent schließen"><X size={19} /></button>
      </header>
        <p className="machine-assistant-intro">Fragen zu Maschine, Wartung, Komponenten, Parametern, Alarmen oder Fehlerbehebung.</p>
      <div className="machine-assistant-log" aria-live="polite">
          {conversation.length === 0 && <div className="machine-assistant-empty">Wie kann ich helfen?</div>}
        {conversation.map((item, index) => <div key={`${item.role}-${index}`} className={`chat-message ${item.role}`}>
              <strong>{item.role === "user" ? "Techniker" : "Maschinenassistent"}</strong>
          <p>{item.content}</p>
        </div>)}
          {loading && <div className="machine-assistant-thinking"><LoaderCircle size={17} /> Antwort wird erstellt...</div>}
      </div>
          {error && <div className="machine-assistant-error"><span>{error}</span><button type="button" onClick={sendQuestion} disabled={loading}>Erneut versuchen</button></div>}
          {answer && <details className="manual-sources"><summary>Dokumentationsquellen ({answer.evidence.length})</summary>
        <div className="manual-evidence-list">{answer.evidence.map((item) =>
          <article key={item.citation_id}><strong>[{item.citation_id}] Page {item.page}</strong><span>{item.document}</span><p>{item.text}</p></article>
        )}</div>
      </details>}
      <div className="machine-assistant-input">
        <textarea value={question} onChange={(event) => setQuestion(event.target.value)}
          onKeyDown={(event) => { if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); void sendQuestion(); } }}
          placeholder="Nachricht eingeben..." rows={2} />
        <button type="button" onClick={() => void sendQuestion()} disabled={loading || question.trim().length < 2} title="Nachricht senden" aria-label="Nachricht senden"><Send size={19} /></button>
      </div>
    </section>}
    <button className="machine-assistant-launcher" type="button" onClick={() => setOpen((current) => !current)} title="Maschinenassistent" aria-label="Maschinenassistent öffnen">
      <MessageCircle size={24} />
    </button>
  </div>;
}


type DowntimeReason = {
  id: number;
  code: string;
  label: string;
};


function KpiTab({
  machine,
}: {
  machine: Machine;
}) {
  const dateValue = (date: Date) => {
    const year = date.getFullYear();
    const month = String(date.getMonth() + 1).padStart(2, "0");
    const day = String(date.getDate()).padStart(2, "0");
    return `${year}-${month}-${day}`;
  };
  const defaultEnd = dateValue(new Date());
  const defaultStartDate = new Date();
  defaultStartDate.setDate(defaultStartDate.getDate() - 6);
  const defaultStart = dateValue(defaultStartDate);
  const [showDowntimeForm, setShowDowntimeForm] = useState(false);
  const [downtimeStart, setDowntimeStart] = useState("");
  const [downtimeEnd, setDowntimeEnd] = useState("");
  const [downtimeReasonId, setDowntimeReasonId] = useState("");
  const [downtimeComment, setDowntimeComment] = useState("");
  const [downtimeSaving, setDowntimeSaving] = useState(false);
  const [downtimeError, setDowntimeError] = useState("");
  const [downtimeReasons, setDowntimeReasons] =
    useState<DowntimeReason[]>([]);

  const [data, setData] = useState<KpiOverview | null>(null);
  const [error, setError] = useState("");
  const [kpiLoading, setKpiLoading] = useState(false);

  const [startDate, setStartDate] = useState(defaultStart);
  const [endDate, setEndDate] = useState(defaultEnd);
  const [appliedStartDate, setAppliedStartDate] = useState(defaultStart);
  const [appliedEndDate, setAppliedEndDate] = useState(defaultEnd);

  const metric = (
    value: number | null,
    unit = "",
    digits = 1
  ) =>
    value == null
      ? "Daten erforderlich"
      : `${value.toFixed(digits)}${unit}`;

  // -----------------------------------------------------------------------
  // Load KPI data automatically whenever machine or period changes
  // -----------------------------------------------------------------------

  useEffect(() => {
    let cancelled = false;
    setKpiLoading(true);
    fetchKpis(
      machine.machine_id,
      appliedStartDate,
      appliedEndDate
    )
      .then((result) => {
        if (cancelled) return;
        setData(result);
        setError("");
      })
      .catch((reason) => {
        if (cancelled) return;
        setError(
          reason instanceof Error
            ? reason.message
        : "Kennzahlen nicht verfügbar"
        );
      })
      .finally(() => {
        if (!cancelled) setKpiLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [
    machine.machine_id,
    appliedStartDate,
    appliedEndDate,
  ]);

  // -----------------------------------------------------------------------
  // Load downtime reasons
  // -----------------------------------------------------------------------

  useEffect(() => {
    fetch("/api/v1/downtime/reasons")
      .then((response) => {
        if (!response.ok) {
          throw new Error(
            "Failed to load downtime reasons"
          );
        }

        return response.json();
      })
      .then((result: { reasons?: DowntimeReason[] }) => {
        setDowntimeReasons(result.reasons ?? []);
      })
      .catch((reason) => {
        console.error(
          "Downtime reasons unavailable:",
          reason
        );
      });
  }, []);

  // -----------------------------------------------------------------------
  // Save downtime
  // -----------------------------------------------------------------------

  const saveDowntime = async () => {
    if (
      !downtimeStart ||
      !downtimeEnd ||
      !downtimeReasonId
    ) {
      setDowntimeError(
        "Von, Bis und Grund sind erforderlich."
      );
      return;
    }

    if (
      new Date(downtimeEnd).getTime() <=
      new Date(downtimeStart).getTime()
    ) {
      setDowntimeError(
        "Bis muss nach Von liegen."
      );
      return;
    }

    try {
      setDowntimeSaving(true);
      setDowntimeError("");

      await createDowntimeEvent(
        machine.machine_id,
        new Date(downtimeStart).toISOString(),
        new Date(downtimeEnd).toISOString(),
        Number(downtimeReasonId),
        downtimeComment
      );

      const refreshed = await fetchKpis(
        machine.machine_id,
        appliedStartDate,
        appliedEndDate
      );

      setData(refreshed);

      setDowntimeStart("");
      setDowntimeEnd("");
      setDowntimeReasonId("");
      setDowntimeComment("");
      setShowDowntimeForm(false);
    } catch (reason) {
      setDowntimeError(
        reason instanceof Error
          ? reason.message
          : "Stillstand konnte nicht gespeichert werden."
      );
    } finally {
      setDowntimeSaving(false);
    }
  };

  // -----------------------------------------------------------------------
  // Error
  // -----------------------------------------------------------------------

  if (error && !data) {
    return (
      <Empty
        text={`Produktionskennzahlen nicht verfügbar: ${error}`}
      />
    );
  }

  // -----------------------------------------------------------------------
  // Loading
  // -----------------------------------------------------------------------

  if (!data) {
    return (
      <div className="loading">
        Produktionskennzahlen werden geladen...
      </div>
    );
  }

  return (
    <>
      {/* ================================================================
          Period selection
          ================================================================ */}

      <section className="content-section kpi-filter-panel">
        <div className="section-heading">
          <div>
          <h2>Auswertungszeitraum der Kennzahlen</h2>

            <p>
              Zeitraum für die Auswertung der Maschinenkennzahlen auswählen.
            </p>
          </div>
        </div>

        <div className="kpi-filter-row">
          <label>
            Von

            <input
              type="date"
              value={startDate}
              onChange={(event) =>
                setStartDate(event.target.value)
              }
            />
          </label>

          <label>
            Bis

            <input
              type="date"
              value={endDate}
              onChange={(event) =>
                setEndDate(event.target.value)
              }
            />
          </label>

          <button
            type="button"
            className="machine-switch"
            disabled={!startDate || !endDate || endDate < startDate}
            onClick={() => {
              setAppliedStartDate(startDate);
              setAppliedEndDate(endDate);
            }}
          >
            Apply period
          </button>

        </div>

        <div className="kpi-period-confirmation">
          <strong>Aktiver Zeitraum:</strong> {appliedStartDate} bis {appliedEndDate}
          <span>{metric(data.summary.available_time_h, " h")} verfügbare Zeit</span>
          {kpiLoading && <span>Aktualisierung...</span>}
        </div>
      </section>

      {/* ================================================================
          Produktion und Prozess
          ================================================================ */}

      <div className="health-group-heading">
        <h2>Produktion und Prozess</h2>

        <p>
          Calculated from completed cycles stored by the pipeline.
        </p>
      </div>

      <section className="metric-row kpi-primary-grid">
        <article>
          <span>Abgeschlossene Zyklen</span>
          <strong>{data.summary.total_completed_cycles}</strong>
          <small>
            {data.summary.ready_cycles} bereit;{" "}
            {data.summary.rejected_cycles} abgelehnt
          </small>
        </article>

        <article>
          <span>Median der Zykluszeit</span>
          <strong>
            {metric(
              data.summary.median_cycle_time_s,
              " s",
              2
            )}
          </strong>
          <small>Median der von der Maschine gemeldeten Zykluszeit</small>
        </article>

        <article>
          <span>Produktionsrate</span>
          <strong>
            {metric(
              data.summary.cycles_per_operating_hour,
              " Zyklen/h"
            )}
          </strong>
          <small>Abgeschlossene Zyklen je Betriebsstunde</small>
        </article>

        <article>
          <span>Datenqualität bereit</span>
          <strong>
            {metric(
              data.summary.data_quality_ready_percent,
              "%"
            )}
          </strong>
          <small>Zyklen, welche die Erfassungsprüfung bestanden haben</small>
        </article>
      </section>

      {/* ================================================================
          Availability and OEE
          ================================================================ */}

      <div className="health-group-heading">
        <h2>Verfügbarkeit und OEE</h2>

        <p>
          Nicht verfügbare Werte werden weder geschätzt noch durch Vorschauwerte ersetzt.
        </p>
      </div>

      <section className="metric-row kpi-operations-grid">
        <article>
          <span>Zyklusbetriebszeit</span>
          <strong>
            {metric(
              data.summary.cycle_operating_time_h,
              " h"
            )}
          </strong>
          <small>
            Summe der Dauer abgeschlossener Zyklen
          </small>
        </article>

        <article>
          <span>Leerlaufzeit</span>
          <strong>
            {metric(
              data.summary.idle_time_h,
              " h"
            )}
          </strong>
          <small>Beobachtete Zeit mit Betriebsart = 1; Offline-Lücken ausgeschlossen</small>
        </article>

        <article>
          <span>Verfügbare Zeit</span>
          <strong>{metric(data.summary.available_time_h, " h")}</strong>
          <small>Exakte Dauer des ausgewählten Zeitraums</small>
        </article>

        <article>
          <span>Stillstandszeit</span>
          <strong>
            {metric(
              data.summary.downtime_h,
              " h"
            )}
          </strong>
          <small>{data.summary.downtime_event_count} manuell erfasste Ereignisse</small>

          <button
            type="button"
            onClick={() => {
              setDowntimeError("");
              setShowDowntimeForm(true);
            }}
          >
            + Stillstand erfassen
          </button>
        </article>

        <article>
          <span>Verfügbarkeit</span>
          <strong>
            {metric(
              data.summary.availability_percent,
              "%"
            )}
          </strong>
          <small>(Verfügbare Zeit - Stillstandszeit) / verfügbare Zeit</small>
        </article>

        <article>
          <span>Nutzungsgrad</span>
          <strong>
            {metric(
              data.summary.utilization_percent,
              "%"
            )}
          </strong>
          <small>Zyklusbetriebszeit / verfügbare Zeit</small>
        </article>
      </section>

      {/* ================================================================
          Add downtime modal
          ================================================================ */}

      {showDowntimeForm && (
        <div
          className="modal-backdrop"
          onMouseDown={(event) => {
            if (event.target === event.currentTarget) {
              setShowDowntimeForm(false);
            }
          }}
        >
          <div className="modal-window">
            <div className="modal-header">
            <h3>Stillstand hinzufügen</h3>

              <button
                type="button"
                onClick={() =>
                  setShowDowntimeForm(false)
                }
              aria-label="Stillstandsformular schließen"
              >
                ×
              </button>
            </div>

            <div className="form-grid">
              <label>
              <span>Von</span>
                <input
                  type="datetime-local"
                  value={downtimeStart}
                  onChange={(event) =>
                    setDowntimeStart(event.target.value)
                  }
                />
              </label>

              <label>
              <span>Bis</span>
                <input
                  type="datetime-local"
                  value={downtimeEnd}
                  onChange={(event) =>
                    setDowntimeEnd(event.target.value)
                  }
                />
              </label>

              <label>
              <span>Grund</span>
                <select
                  value={downtimeReasonId}
                  onChange={(event) =>
                    setDowntimeReasonId(event.target.value)
                  }
                >
                  <option value="" disabled>
                    Grund auswählen
                  </option>

                  {downtimeReasons.map((reason) => (
                    <option
                      key={reason.id}
                      value={reason.id}
                    >
                      {reason.label}
                    </option>
                  ))}
                </select>
              </label>

              <label>
              <span>Kommentar</span>
                <textarea
                  value={downtimeComment}
                  onChange={(event) =>
                    setDowntimeComment(event.target.value)
                  }
                placeholder="Optionaler Kommentar"
                />
              </label>
            </div>

            {downtimeError && (
              <div className="error">
                {downtimeError}
              </div>
            )}

            <div className="modal-actions">
              <button
                type="button"
                onClick={() =>
                  setShowDowntimeForm(false)
                }
                disabled={downtimeSaving}
              >
                Abbrechen
              </button>

              <button
                type="button"
                onClick={saveDowntime}
                disabled={downtimeSaving}
              >
                {downtimeSaving
                ? "Speichern..."
                : "Stillstand speichern"}
              </button>
            </div>
          </div>
        </div>
      )}

      {/* ================================================================
          KPI row 2
          ================================================================ */}

      <div className="health-group-heading kpi-oee-heading">
        <h2>Effizienz und Zuverlässigkeit</h2>
        <p>Verdichtete Kennzahlen aus Betriebszeit, Stillständen, Leistung und Produktqualität.</p>
      </div>

      <section className="metric-row kpi-oee-grid">
        <article>
          <span>MTBF</span>
          <strong>
            {data.summary.downtime_event_count === 0
              ? "Keine Stillstandsereignisse"
              : metric(data.summary.mtbf_h, " h")}
          </strong>
          <small>Betriebszeit / manuell erfasste Stillstandsereignisse</small>
        </article>

        <article>
          <span>MTTR</span>
          <strong>
            {data.summary.downtime_event_count === 0
              ? "Keine Stillstandsereignisse"
              : metric(data.summary.mttr_h, " h")}
          </strong>
          <small>Erfasste Stillstandszeit / manuell erfasste Ereignisse</small>
        </article>

        <article>
          <span>Qualität (vorläufig)</span>
          <strong>{metric(data.summary.quality_percent, "%")}</strong>
          <small>
            {data.summary.quality_good_cycles} gut / {data.summary.quality_evaluated_cycles} bewertete Modellergebnisse
          </small>
        </article>

        <article>
          <span>Leistung</span>
          <strong>{metric(data.summary.performance_percent, "%")}</strong>
          <small>
            {data.summary.oee_recipe_matched_cycles} passende Zyklen: {data.summary.oee_frozen_reference_cycles} feste, {data.summary.oee_provisional_reference_cycles} vorläufige Referenzen
          </small>
        </article>

        <article>
          <span>OEE</span>
          <strong>
            {metric(
              data.summary.oee_percent,
              "%"
            )}
          </strong>
          <small>
            Verfügbarkeit × rezeptbezogene Leistung × vorläufige Modellqualität
          </small>
        </article>
      </section>

      <section className="content-section">
        <div className="section-heading">
          <div>
            <h2>Tägliche Zeitverteilung</h2>
            <p>Betriebs-, Leerlauf- und erfasste Stillstandszeiten für jeden ausgewählten Tag.</p>
          </div>
        </div>
        <div className="chart-wrap">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={data.trend} margin={{ top: 10, right: 18, left: 10, bottom: 8 }}>
              <CartesianGrid stroke="#e3e7eb" vertical={false} />
              <XAxis dataKey="date" tickLine={false} axisLine={false} />
              <YAxis tickLine={false} axisLine={false} width={58} unit=" h" />
              <Tooltip formatter={(value) => `${Number(value).toFixed(2)} h`} />
              <Legend />
              <Bar dataKey="operating_time_h" name="Betrieb" fill="#176b87" />
              <Bar dataKey="idle_time_h" name="Leerlauf" fill="#8aa6b2" />
              <Bar dataKey="downtime_h" name="Stillstand" fill="#b63b3b" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </section>

      <section className="content-section">
        <div className="section-heading">
          <div>
            <h2>Verlauf von Verfügbarkeit, Nutzungsgrad und OEE</h2>
            <p>Tageswerte im aktiven Zeitraum; OEE erscheint, sobald alle drei validierten Faktoren verfügbar sind.</p>
          </div>
        </div>
        <div className="chart-wrap">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={data.trend} margin={{ top: 10, right: 18, left: 2, bottom: 8 }}>
              <CartesianGrid stroke="#e3e7eb" vertical={false} />
              <XAxis dataKey="date" tickLine={false} axisLine={false} />
              <YAxis domain={[0, 100]} tickLine={false} axisLine={false} width={48} unit="%" />
              <Tooltip />
              <Legend />
              <Line type="monotone" dataKey="availability_percent" name="Verfügbarkeit" stroke="#207a52" strokeWidth={2} connectNulls />
              <Line type="monotone" dataKey="utilization_percent" name="Nutzungsgrad" stroke="#176b87" strokeWidth={2} connectNulls />
              <Line type="monotone" dataKey="oee_percent" name="OEE" stroke="#7b61a8" strokeWidth={2} connectNulls />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </section>

      <section className="content-section">
        <div className="section-heading">
          <div>
            <h2>Verlauf von MTBF und MTTR</h2>
            <p>Tageswerte ausschließlich auf Grundlage manuell erfasster Stillstandsereignisse.</p>
          </div>
        </div>
        <div className="chart-wrap">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={data.trend} margin={{ top: 10, right: 18, left: 10, bottom: 8 }}>
              <CartesianGrid stroke="#e3e7eb" vertical={false} />
              <XAxis dataKey="date" tickLine={false} axisLine={false} />
              <YAxis tickLine={false} axisLine={false} width={58} unit=" h" />
              <Tooltip />
              <Legend />
              <Line type="monotone" dataKey="mtbf_h" name="MTBF" stroke="#176b87" strokeWidth={2} connectNulls />
              <Line type="monotone" dataKey="mttr_h" name="MTTR" stroke="#b63b3b" strokeWidth={2} connectNulls />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </section>

    </>
  );
}


function Reserved({
  section,
  data,
}: {
  section: Section;
  data: Overview;
}) {
  const content = {
    quality: [
      "Produktqualität",

      "Für die überwachte Produktqualitätsbewertung vorgesehen.",

      `Aktueller Modellstatus: ${data.summary.quality_model_status}`,
    ],


    maintenance: [
      "Vorbeugende Wartung",
      "",
      "",
    ],


    energy: [
      "Energie",

      "Für Leistung, Energie je Zyklus und Verbrauchsüberwachung vorgesehen.",

      "Die Energieaggregation ist noch nicht angebunden.",
    ],

    alerts: [
      "Meldungen & Alarme",
      "Aktuelle Maschinenmeldungen und gespeicherter Ereignisverlauf.",
      "",
    ],

    admin: [
      "Administration",
      "Benutzer und Zugriffsrechte verwalten.",
      "",
    ],


    data: [
      "Datenqualität",

      "Die detaillierte Erfassungsqualität je Zyklus ist bereits unter Maschinenzustand verfügbar.",

      `${data.summary.data_quality_ready_count} READY / ${data.summary.data_quality_rejected_count} REJECTED`,
    ],


    health: [
      "Maschinenzustand",
      "",
      "",
    ],

    diagnosis: [
      "Diagnose",
      "Analyse der Modelltreiber für den letzten abgeschlossenen Zyklus.",
      "",
    ],

    trend: [
      "Zustandstrend",
      "Zeitliche Entwicklung der Modellwerte und wiederkehrenden Treiber.",
      "",
    ],

    kpis: [
      "Produktionskennzahlen",
      "",
      "",
    ],
  }[section];


  return (
    <section className="reserved">
      <div className="reserved-icon">
        <Factory size={34} />
      </div>

      <h2>
        {content[0]}
      </h2>

      <p>
        {content[1]}
      </p>

      <span>
        {content[2]}
      </span>
    </section>
  );
}


/* ========================================================================== 
   Workspace
   ========================================================================== */

type NotificationFilter = "active" | "critical" | "warning" | "info" | "all";

function NotificationSummary({ data, selected, onSelect }: {
  data: NotificationOverview;
  selected?: NotificationFilter;
  onSelect?: (filter: NotificationFilter) => void;
}) {
  const entry = (filter: NotificationFilter, className: string, count: number, label: string) =>
    onSelect
      ? <button type="button" className={`${className} ${selected === filter ? "selected" : ""}`} onClick={() => onSelect(filter)}><strong>{count}</strong> {label}</button>
      : <span className={className}><strong>{count}</strong> {label}</span>;
  return <div className="notification-summary">
    {entry("active", "active", data.counts.total, "aktiv")}
    {entry("critical", "critical", data.counts.critical, "kritisch")}
    {entry("warning", "warning", data.counts.warning, "Warnungen")}
    {entry("info", "info", data.counts.info, "Hinweise")}
  </div>;
}

function NotificationRows({ items }: { items: NotificationOverview["active"] }) {
  if (!items.length) return <p className="notification-empty">Keine aktiven Meldungen.</p>;
  return <div className="notification-list">{items.map((item) =>
    <article className={`notification-item ${item.severity}`} key={item.id}>
      <span className="notification-severity" aria-hidden="true" />
      <div><div className="notification-item-head">
        <strong>{item.code || item.category}</strong><time>{formatTime(item.timestamp)}</time>
      </div><p>{item.message}</p><small>{item.category}</small></div>
    </article>
  )}</div>;
}

function NotificationWidget({
  data, loading, error, onRefresh, onOpenTab,
}: {
  data: NotificationOverview | null;
  loading: boolean;
  error: string;
  onRefresh: () => void;
  onOpenTab: () => void;
}) {
  const [open, setOpen] = useState(false);
  const total = data?.counts.total ?? 0;
  return <div className="notification-widget">
    {open && <section className="notification-panel" aria-label="Aktive Meldungen und Alarme">
      <header className="notification-panel-header"><div><Bell size={20}/><strong>Meldungen & Alarme</strong></div>
        <button type="button" onClick={() => setOpen(false)} aria-label="Meldungen schließen"><X size={19}/></button>
      </header>
      {data && <NotificationSummary data={data}/>} 
      {data?.source_stale && <p className="notification-stale">Keine aktuelle Maschinenverbindung. Alte Meldungen werden nicht als aktiv gezählt.</p>}
      {error ? <p className="notification-error">{error}</p> : data ? <NotificationRows items={data.active}/> : <p className="notification-empty">Meldungen werden geladen...</p>}
      <footer className="notification-actions">
        <button type="button" onClick={onRefresh} disabled={loading}><RefreshCw size={16}/>{loading ? "Prüfung läuft..." : "Zurücksetzen & prüfen"}</button>
        <button type="button" onClick={() => { onOpenTab(); setOpen(false); }}>Alle anzeigen</button>
      </footer>
    </section>}
    <button className="notification-launcher" type="button" onClick={() => setOpen((value) => !value)} aria-label="Meldungen und Alarme öffnen" title="Meldungen & Alarme">
      <Bell size={23}/>{total > 0 && <span>{total > 99 ? "99+" : total}</span>}
    </button>
  </div>;
}

function AlertsTab({ data, loading, error, onRefresh }: {
  data: NotificationOverview | null; loading: boolean; error: string; onRefresh: () => void;
}) {
  const [filter, setFilter] = useState<NotificationFilter>("active");
  const filteredItems = !data
    ? []
    : filter === "active"
      ? data.active
      : filter === "all"
        ? data.history
        : data.history.filter((item) => item.severity === filter);
  const filterTitle = {
    active: "Aktive Meldungen",
    critical: "Kritische Meldungen im Verlauf",
    warning: "Warnungen im Verlauf",
    info: "Hinweise im Verlauf",
    all: "Gesamter Verlauf",
  }[filter];
  return <section className="alerts-page">
    <header className="alerts-page-head"><div><h2>Meldungen & Alarme</h2><p>Aktueller Maschinenzustand und gespeicherter Ereignisverlauf.</p></div>
      <button type="button" onClick={onRefresh} disabled={loading}><RefreshCw size={17}/>{loading ? "Prüfung läuft..." : "Aktualisieren"}</button>
    </header>
    {error && <p className="notification-error">{error}</p>}
    {data && <>
      <NotificationSummary data={data} selected={filter} onSelect={setFilter}/>
      {data.source_stale && <p className="notification-stale">Die Ereignisquelle ist veraltet. Es werden daher keine früheren Meldungen als aktuell aktiv dargestellt.</p>}
      <section className="alerts-section"><div className="alerts-section-head"><h3>{filterTitle}</h3><button type="button" className={filter === "all" ? "selected" : ""} onClick={() => setFilter("all")}>Alle Meldungen</button></div>
        {filteredItems.length ? <div className="alerts-table-wrap"><table className="alerts-table"><thead><tr><th>Zeit</th><th>Priorität</th><th>Code</th><th>Meldung</th><th>Kategorie</th></tr></thead><tbody>
          {filteredItems.map((item) => <tr key={item.id}><td>{formatTime(item.timestamp)}</td><td><span className={`severity-label ${item.severity}`}>{item.severity === "critical" ? "Kritisch" : item.severity === "warning" ? "Warnung" : "Hinweis"}</span></td><td>{item.code || "--"}</td><td>{item.message}</td><td>{item.category}</td></tr>)}
        </tbody></table></div> : <p className="notification-empty">Keine Meldungen in dieser Auswahl.</p>}
      </section>
    </>}
  </section>;
}

const ACCESS_TABS = nav.filter((item) => item.id !== "admin");

function LoginScreen({ onLogin }: { onLogin: (user: AuthUser) => void }) {
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const submit = async (event: React.FormEvent) => {
    event.preventDefault(); setLoading(true); setError("");
    try { onLogin((await login(username, password)).user); }
    catch (reason) { setError(reason instanceof Error ? reason.message : "Anmeldung fehlgeschlagen."); }
    finally { setLoading(false); }
  };
  return <main className="login-page"><form className="login-panel" onSubmit={submit}>
    <div className="login-mark"><Factory size={28}/></div><h1>PdM-Dashboard</h1><p>Mit Ihrem berechtigten Benutzerkonto anmelden.</p><DemoLoginHint/>
    <label>Benutzername<input autoFocus autoComplete="username" value={username} onChange={(event)=>setUsername(event.target.value)}/></label>
    <label>Passwort<input type="password" autoComplete="current-password" value={password} onChange={(event)=>setPassword(event.target.value)}/></label>
    {error && <div className="login-error">{error}</div>}
    <button type="submit" disabled={loading || username.length < 3 || password.length < 8}><LockKeyhole size={18}/>{loading ? "Anmeldung läuft..." : "Anmelden"}</button>
  </form></main>;
}

function Administration({ currentUser, machines }: { currentUser: AuthUser; machines: Machine[] }) {
  type UserForm = {username:string;password:string;role:AuthUser["role"];allowed_tabs:string[];allowed_machines:string[];active:boolean};
  const emptyForm: UserForm = {username:"",password:"",role:"viewer",allowed_tabs:ACCESS_TABS.map((item)=>item.id),allowed_machines:machines.map((item)=>item.machine_id),active:true};
  const [users, setUsers] = useState<ManagedUser[]>([]);
  const [form, setForm] = useState(emptyForm);
  const [editing, setEditing] = useState<number | null>(null);
  const [error, setError] = useState("");
  const load = () => fetchUsers().then((result)=>{setUsers(result.users);setError("");}).catch((reason)=>setError(reason instanceof Error?reason.message:"Benutzer konnten nicht geladen werden."));
  useEffect(() => { void load(); }, []);
  const toggle = (field:"allowed_tabs"|"allowed_machines", value:string) => setForm((current)=>({...current,[field]:current[field].includes(value)?current[field].filter((item)=>item!==value):[...current[field],value]}));
  const save = async (event: React.FormEvent) => { event.preventDefault(); setError(""); try {
    if(editing) await updateUser(editing,{...form,password:form.password||undefined}); else await createUser(form);
    setEditing(null); setForm(emptyForm); load();
  } catch(reason){setError(reason instanceof Error?reason.message:"Benutzer konnte nicht gespeichert werden.");}};
  const edit = (user:ManagedUser) => {setEditing(user.id);setForm({username:user.username,password:"",role:user.role,allowed_tabs:user.allowed_tabs,allowed_machines:user.allowed_machines,active:user.active});};
  return <section className="admin-page"><header><h2>Benutzerverwaltung</h2><p>Konten, Rollen sowie Maschinen- und Bereichszugriffe verwalten.</p></header>
    {error&&<p className="notification-error">{error}</p>}
    <div className="admin-layout"><form className="admin-form" onSubmit={save}><h3>{editing?"Benutzer bearbeiten":"Benutzer hinzufügen"}</h3>
      <label>Benutzername<input value={form.username} onChange={(e)=>setForm({...form,username:e.target.value})}/></label>
      <label>{editing?"Neues Passwort (optional)":"Passwort"}<input type="password" value={form.password} onChange={(e)=>setForm({...form,password:e.target.value})}/></label>
      <label>Rolle<select value={form.role} onChange={(e)=>setForm({...form,role:e.target.value as AuthUser["role"]})}><option value="viewer">Betrachter</option><option value="technician">Techniker</option><option value="admin">Administrator</option></select></label>
      <fieldset><legend>Dashboard-Bereiche</legend>{ACCESS_TABS.map((item)=><label className="admin-check" key={item.id}><input type="checkbox" checked={form.allowed_tabs.includes(item.id)} onChange={()=>toggle("allowed_tabs",item.id)}/>{item.label}</label>)}</fieldset>
      <fieldset><legend>Maschinen</legend>{machines.map((machine)=><label className="admin-check" key={machine.machine_id}><input type="checkbox" checked={form.allowed_machines.includes(machine.machine_id)} onChange={()=>toggle("allowed_machines",machine.machine_id)}/>{machine.machine_name}</label>)}</fieldset>
      <label className="admin-check"><input type="checkbox" checked={form.active} onChange={(e)=>setForm({...form,active:e.target.checked})}/>Konto aktiv</label>
      <div className="admin-form-actions"><button type="submit">{editing?"Änderungen speichern":"Benutzer anlegen"}</button>{editing&&<button type="button" onClick={()=>{setEditing(null);setForm(emptyForm);}}>Abbrechen</button>}</div>
    </form><div className="admin-users"><h3>Vorhandene Benutzer</h3>{users.map((user)=><article key={user.id}><div><strong>{user.username}</strong><span>{user.role} · {user.active?"aktiv":"deaktiviert"}</span></div><div><button type="button" onClick={()=>edit(user)}>Bearbeiten</button><button type="button" className="danger" disabled={user.id===currentUser.id} onClick={async()=>{if(confirm(`Benutzer ${user.username} wirklich löschen?`)){await deleteUser(user.id);load();}}}><Trash2 size={16}/>Löschen</button></div></article>)}</div></div>
  </section>;
}

function Workspace({
  machine,
  onBack,
  user,
  machines,
  onLogout,
}: {
  machine: Machine;
  onBack: () => void;
  user: AuthUser;
  machines: Machine[];
  onLogout: () => void;
}) {
  const [
    section,
    setSection,
  ] =
    useState<Section>(
      "health"
    );


  const [
    data,
    setData,
  ] =
    useState<Overview | null>(
      null
    );


  const [
    error,
    setError,
  ] =
    useState("");


  const [
    menuOpen,
    setMenuOpen,
  ] =
    useState(false);


  const [
    refreshing,
    setRefreshing,
  ] =
    useState(false);

  const [cycleConversation, setCycleConversation] =
    useState<DiagnosticChatMessage[]>([]);
  const [machineConversation, setMachineConversation] =
    useState<DiagnosticChatMessage[]>([]);
  const [notifications, setNotifications] = useState<NotificationOverview | null>(null);
  const [notificationLoading, setNotificationLoading] = useState(false);
  const [notificationError, setNotificationError] = useState("");

  const [
    downtimeReasons, 
    setDowntimeReasons
  ] = 
  useState<
  { id: number; code: string; label: string }[]
>([]);


  /* ------------------------------------------------------------------------
     Health-data refresh
     ------------------------------------------------------------------------ */

  const refresh =
    async () => {
      setRefreshing(true);

      try {
        const result =
          await fetchOverview(
            machine.machine_id
          );

        setData(result);

        setError("");
      } catch (error) {
        setError(
          error instanceof Error
            ? error.message
            : "Dashboard-API nicht verfügbar"
        );
      } finally {
        setRefreshing(false);
      }
    };

  const refreshNotifications = async () => {
    setNotificationLoading(true);
    try {
      setNotifications(await fetchNotifications(machine.machine_id));
      setNotificationError("");
    } catch (reason) {
      setNotificationError(reason instanceof Error ? reason.message : "Meldungen sind nicht verfügbar.");
    } finally {
      setNotificationLoading(false);
    }
  };


  useEffect(() => {
    setCycleConversation([]);
    setMachineConversation([]);
    refresh();
    void refreshNotifications();

    const timer =
      window.setInterval(
        refresh,
        3000
      );

    const notificationTimer = window.setInterval(refreshNotifications, 5000);

    return () => {
      window.clearInterval(
        timer
      );
      window.clearInterval(notificationTimer);
    };
  }, [machine.machine_id]);


  const title =
    useMemo(
      () =>
        nav.find(
          (item) =>
            item.id ===
            section
        )?.label,
      [section]
    );

  const accessibleNav = nav.filter((item) =>
    user.role === "admin" || user.allowed_tabs.includes(item.id)
  );


  const apiConnected =
    !error &&
    data !== null;


  return (
    <div className="app-shell">
      {/* ================================================================
          Sidebar
          ================================================================ */}

      <aside
        className={
          menuOpen
            ? "sidebar open"
            : "sidebar"
        }
      >
        <div className="brand">
          <Factory
            size={24}
          />

          <span>
            Maschinenzustand
            <br />

            <small>
              Betrieb
            </small>
          </span>
        </div>


        <button
          className="machine-switch"
          onClick={onBack}
        >
          <ChevronLeft
            size={17}
          />

          <span>
            <small>
              Ausgewählte Maschine
            </small>

            {
              machine.machine_name
            }
          </span>
        </button>


        <nav>
          {accessibleNav.map(
            (item) => {
              const Icon =
                item.icon;


              return (
                <button
                  className={
                    section ===
                    item.id
                      ? "active"
                      : ""
                  }
                  key={
                    item.id
                  }
                  onClick={() => {
                    setSection(
                      item.id
                    );

                    setMenuOpen(
                      false
                    );
                  }}
                >
                  <Icon
                    size={19}
                  />

                  <span>
                    {
                      item.label
                    }
                  </span>
                </button>
              );
            }
          )}
        </nav>


        <div className="sidebar-foot">
          <span
            className={
              apiConnected
                ? "status-dot"
                : ""
            }
          />

          {apiConnected
            ? "API verbunden"
            : "API nicht verfügbar"}
        </div>
      </aside>


      {/* ================================================================
          Workspace
          ================================================================ */}

      <main className="workspace">
        <DemoBanner />
        <header className="topbar">
          <button
            className="menu-btn"
            onClick={() =>
              setMenuOpen(
                !menuOpen
              )
            }
            aria-label="Navigation ein- oder ausblenden"
          >
            <Menu />
          </button>


          <div>
            <span>
              {
                machine.machine_name
              }
            </span>

            <h1>
              {title}
            </h1>
          </div>


          <div className="topbar-actions"><span className="signed-in-user"><UserCog size={16}/>{user.username}</span>
            <button className="icon-btn" onClick={refresh} disabled={refreshing} title="Daten aktualisieren"><RefreshCw size={19}/></button>
            <button className="icon-btn" onClick={onLogout} title="Abmelden" aria-label="Abmelden"><LogOut size={19}/></button>
          </div>
        </header>


        {/* ==============================================================
            Tab routing
            ============================================================== */}

        <div className="workspace-body">
          {section ===
          "kpis" ? (
            <KpiTab
              machine={
                machine
              }
            />
          ) : section ===
            "maintenance" ? (
            <MaintenanceManagement
              machine={
                machine
              }
            />
          ) : section === "energy" ? (
            <EnergyTab machine={machine}/>
          ) : section === "quality" && data ? (
            <ProductQualityTab data={data}/>
          ) : section === "data" ? (
            <DataExport machine={machine}/>
          ) : section === "alerts" ? (
            <AlertsTab data={notifications} loading={notificationLoading} error={notificationError} onRefresh={() => void refreshNotifications()}/>
          ) : section === "admin" && user.role === "admin" ? (
            <Administration currentUser={user} machines={machines}/>
          ) : section === "diagnosis" ? (
            <AnomalyView view="diagnosis" onOpenDiagnosis={() => setSection("diagnosis")} />
          ) : section === "health" ? (
            <AnomalyView view="state" onOpenDiagnosis={() => setSection("diagnosis")} />
          ) : error &&
            !data ? (
            <Empty text="Derzeit sind keine Maschinendaten verfügbar." />
          ) : !data ? (
            <div className="loading">
              Maschinendaten werden
              geladen...
            </div>
          ) : (
            <Reserved
              section={
                section
              }
              data={
                data
              }
            />
          )}
        </div>
        <MachineAssistantWidget
          machine={machine}
          conversation={machineConversation}
          setConversation={setMachineConversation}
        />
        <NotificationWidget
          data={notifications}
          loading={notificationLoading}
          error={notificationError}
          onRefresh={() => void refreshNotifications()}
          onOpenTab={() => setSection("alerts")}
        />
      </main>
    </div>
  );
}


/* ==========================================================================
   App
   ========================================================================== */

export default function App() {
  const [user, setUser] = useState<AuthUser | null>(null);
  const [authLoading, setAuthLoading] = useState(true);
  const [
    machines,
    setMachines,
  ] =
    useState<Machine[]>(
      []
    );


  const [
    selected,
    setSelected,
  ] =
    useState<Machine | null>(
      null
    );


  useEffect(() => {
    fetchCurrentUser().then((result)=>setUser(result.user)).catch(()=>setUser(null)).finally(()=>setAuthLoading(false));
  }, []);

  useEffect(() => {
    if (!user) { setMachines([]); setSelected(null); return; }
    fetchMachines().then((result) => setMachines(result.filter((machine) => user.role === "admin" || user.allowed_machines.includes(machine.machine_id)))).catch(()=>setMachines([]));
  }, [user]);

  if (authLoading) return <div className="loading">Zugriff wird geprüft...</div>;
  if (!user) return <LoginScreen onLogin={setUser}/>;


  if (
    !machines.length
  ) {
    return (
      <div className="loading">
        Maschinenübersicht wird
        geladen...
      </div>
    );
  }


  return selected ? (
    <Workspace
      machine={
        selected
      }
      onBack={() =>
        setSelected(
          null
        )
      }
      user={user}
      machines={machines}
      onLogout={async()=>{await logout();setUser(null);}}
    />
  ) : (
    <MachineSelection
      machines={
        machines
      }
      onSelect={
        setSelected
      }
    />
  );
}
