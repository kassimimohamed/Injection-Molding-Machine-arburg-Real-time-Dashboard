import type { ReactNode } from "react";
import { useEffect, useRef, useState } from "react";
import type { Status, T2Spe } from "./types";

// Gemeinsame Anzeigehilfen: Farben, Beschriftungen, deutsches Zahlen- und Datumsformat, Tooltips

export const STATUS_COLOR: Record<Status, string> = {
  OK: "#2d9b66",
  "Auffällig": "#c43226",
  "Nicht bewertet": "#8a979e",
};

export interface SignalMeta {
  label: string;
  unit: string;
  inModel: boolean;
}

export const SIGNALS: Record<string, SignalMeta> = {
  einspritzdruck_ist_bar: { label: "Einspritzdruck", unit: "bar", inModel: true },
  schneckenvolumen_ist_cm3: { label: "Schneckenvolumen", unit: "cm³", inModel: true },
  auswerferweg_ist_mm: { label: "Auswerferweg", unit: "mm", inModel: true },
  einspritzstrom_ist_cm3_per_s: { label: "Einspritzvolumenstrom", unit: "cm³/s", inModel: true },
  werkzeuggeschwindigkeit_ist_mm_per_s: { label: "Werkzeuggeschwindigkeit", unit: "mm/s", inModel: true },
  auswerfergeschwindigkeit_ist_mm_per_s: { label: "Auswerfergeschwindigkeit", unit: "mm/s", inModel: true },
  werkzeugkraft_ist_kn: { label: "Werkzeugkraft", unit: "kN", inModel: true },
  werkzeugweg_ist_mm: { label: "Werkzeugweg", unit: "mm", inModel: true },
  druckmesssystem_3_ist_bar: { label: "Druckmesssystem 3", unit: "bar", inModel: false },
  temperaturmesssystem_5_ist_degc: { label: "Temperaturmesssystem 5", unit: "°C", inModel: false },
};

// Kurven je Messgrafik der Maschine (Zuordnung aus der OPC-UA-Konfiguration des Collectors)
export const MESSGRAFIKEN: { name: string; signals: string[] }[] = [
  { name: "Messgrafik 1", signals: ["einspritzdruck_ist_bar", "schneckenvolumen_ist_cm3", "auswerferweg_ist_mm", "einspritzstrom_ist_cm3_per_s"] },
  { name: "Messgrafik 2", signals: ["werkzeuggeschwindigkeit_ist_mm_per_s", "auswerfergeschwindigkeit_ist_mm_per_s", "werkzeugkraft_ist_kn", "werkzeugweg_ist_mm"] },
  { name: "Messgrafik 3", signals: ["druckmesssystem_3_ist_bar", "temperaturmesssystem_5_ist_degc"] },
];
export const DASHES = ["", "7 4", "2 3", "12 4 2 4"];

export const TEXT_ALARM_RATE =
  "Anteil der als auffällig gemeldeten Zyklen im gewählten Zeitraum. Im Normalbetrieb werden etwa 3–5 % erwartet. " +
  "Ein deutlich höherer Wert weist auf eine Veränderung des Prozesses oder eine schlecht passende Rezeptur hin.";
export const TEXT_SHAP = "Der SHAP-Beitrag gibt an, wie stark ein Merkmal den Anomaliewert des Modells erhöht hat.";
export const TEXT_Z =
  "Der z-Wert gibt an, wie weit ein Merkmal vom Normalbereich der Trainingszyklen entfernt liegt, gemessen in " +
  "typischen Streuungen (IQR). z ≈ 0 ist normal, |z| ≥ 3 ist sehr ungewöhnlich. Er nutzt das Modell nicht.";

// ---------------------------------------------------------------- Formate (de-DE)
const pad = (n: number) => String(n).padStart(2, "0");
export function formatDateTime(iso: string, seconds = false) {
  const d = new Date(iso);
  const base = `${pad(d.getDate())}.${pad(d.getMonth() + 1)}.${d.getFullYear()} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
  return seconds ? `${base}:${pad(d.getSeconds())}` : base;
}
export const formatDay = (iso: string) => {
  const d = new Date(iso);
  return `${pad(d.getDate())}.${pad(d.getMonth() + 1)}.${d.getFullYear()}`;
};
/** „TT.MM.JJJJ HH:MM“ → Date (lokale Zeit) oder null. */
export function parseGerman(text: string): Date | null {
  const m = /^\s*(\d{1,2})\.(\d{1,2})\.(\d{4})(?:\s+(\d{1,2}):(\d{2}))?\s*$/.exec(text);
  if (!m) return null;
  const d = new Date(+m[3], +m[2] - 1, +m[1], m[4] ? +m[4] : 0, m[5] ? +m[5] : 0);
  return Number.isNaN(d.getTime()) ? null : d;
}
export const formatNumber = (value: number | null | undefined, digits = 3) =>
  value === null || value === undefined || !Number.isFinite(value)
    ? "–"
    : value.toLocaleString("de-DE", { maximumFractionDigits: digits, minimumFractionDigits: digits });
export const tickNumber = (value: number) => value.toLocaleString("de-DE", { maximumFractionDigits: 2 });

// ---------------------------------------------------------------- Bausteine
export function Info({ text }: { text: string }) {
  return (
    <span className="info" tabIndex={0} aria-label={text}>
      ⓘ<span className="info-bubble" role="tooltip">{text}</span>
    </span>
  );
}

export function StatusBadge({ status }: { status: Status }) {
  const kind = status === "OK" ? "ok" : status === "Auffällig" ? "flagged" : "notrated";
  return <span className={`badge status-${kind}`}>{status}</span>;
}

export function RecipeBadge({ known }: { known: boolean | null }) {
  if (known === null) return null;
  return <span className={known ? "badge known" : "badge new"}>{known ? "bekannt" : "neu"}</span>;
}

export function Loading({ text }: { text: string }) {
  return <div className="state"><span className="spinner" /> {text}</div>;
}

export function Empty({ text }: { text: string }) {
  return <div className="state empty">{text}</div>;
}

// Rezeptur T/p/t/tc/V lesbar
export function recipeText(recipe: string | null) {
  if (!recipe) return "–";
  const [t, p, th, tc, v] = recipe.split("/").map((x) => x.replace(".", ","));
  return `Heizzone ${t} °C · Nachdruck ${p} bar · Nachdruckzeit ${th} s · Restkühlzeit ${tc} s · Volumenstrom ${v} cm³/s`;
}
export const recipeShort = (recipe: string | null) => (recipe ? recipe.replaceAll(".", ",").replaceAll("/", " / ") : "–");

// Merkmalsname lesbar
const STAT_LABEL: Record<string, string> = {
  mean: "Mittelwert", std: "Standardabweichung", min: "Minimum", max: "Maximum", range: "Spannweite", median: "Median",
  iqr: "IQR", rms: "Effektivwert", area: "Fläche", mean_abs_change: "mittlere Änderung", peak_time_ratio: "Spitzenzeit (relativ)",
};
// Kern-, Kreuz- und Skalarmerkmale: deutsche Anzeigenamen (interne Schlüssel bleiben unverändert)
const FEATURE_LABEL: Record<string, string> = {
  auswerfergeschwindigkeit_max_mm_per_s: "Auswerfergeschwindigkeit, Maximum", auswerferhub_mm: "Auswerferhub",
  dosiervolumen_cm3: "Dosiervolumen", dosierzeit_s: "Dosierzeit", einspritzdauer_s: "Einspritzdauer",
  einspritzdruck_max_bar: "Einspritzdruck, Maximum", einspritzstrom_mittel_cm3_per_s: "Einspritzvolumenstrom, Mittelwert",
  heizzone_5_ist_degc: "Heizzone 5, Istwert", kraftabbau_zeit_s: "Dauer des Kraftabbaus",
  nachdruck_plateau_bar: "Nachdruckniveau", nachdruckdauer_s: "Nachdruckdauer", netzspannung_v: "Netzspannung",
  oeffnungsgeschwindigkeit_max_mm_per_s: "Öffnungsgeschwindigkeit, Maximum", oeltemperatur_degc: "Öltemperatur",
  schliesskraft_kn: "Schließkraft", staudruck_bar: "Staudruck", werkzeugoeffnung_zeit_s: "Zeitpunkt der Werkzeugöffnung",
  werkzeugweg_max_mm: "Werkzeugweg, Maximum", zeit_bis_druckspitze_s: "Zeit bis zur Druckspitze", zykluszeit_s: "Zykluszeit",
  clamp_pressure_correlation: "Korrelation Werkzeugkraft – Einspritzdruck",
  clamp_pressure_peak_lag_s: "Zeitversatz der Spitzen Werkzeugkraft – Einspritzdruck",
  ejector_position_speed_correlation: "Korrelation Auswerferweg – Auswerfergeschwindigkeit",
  mold_position_speed_correlation: "Korrelation Werkzeugweg – Werkzeuggeschwindigkeit",
  pressure_flow_work_proxy: "Druck-Volumenstrom-Arbeit (Näherung)",
  screw_position_flow_correlation: "Korrelation Schneckenvolumen – Einspritzvolumenstrom",
  influx_dosierzeit_s: "Dosierzeit", influx_oeltemperatur_degc: "Öltemperatur", influx_spannung_v: "Netzspannung",
  influx_temperaturen_heizzone_5_degc: "Heizzone 5, Istwert", influx_werkzeugsicherungszeit_s: "Werkzeugsicherungszeit",
};
export function featureLabel(feature: string) {
  const parts = feature.split("__");
  if (parts[0] === "physical" && parts.length === 3) return STAT_LABEL[parts[2]] ?? parts[2];
  if (parts[0] === "scalar" && parts.length === 3)
    return `${FEATURE_LABEL[parts[1]] ?? parts[1]}, ${STAT_LABEL[parts[2]] ?? parts[2]}`;
  return FEATURE_LABEL[parts[1]] ?? parts.slice(1).join(" · ").replaceAll("_", " ");
}

// Begründung „Nicht bewertet“ auf Deutsch (Texte der Datenaufbereitung sind teils englisch; gespeicherter Text bleibt)
const REASON_TEXT: [string, string][] = [
  [" (original recording, before padding)", " (ursprüngliche Aufzeichnung, vor dem Auffüllen)"],
  ["recording ends before the machine cycle ends", "Aufzeichnung endet vor dem Ende des Maschinenzyklus"],
  ["required signal missing", "erforderliches Signal fehlt"],
  ["non-finite process value", "ungültiger Prozesswert"],
];
export const reasonText = (reason: string) => REASON_TEXT.reduce((s, [en, de]) => s.replaceAll(en, de), reason);

// Anzeige einer Zyklusnummer ohne Quellenpräfix (intern z. B. "prospective:1060", synthetisch "historical:124__dev0")
export function cycleNumber(cycleId: string) {
  const rest = cycleId.includes(":") ? cycleId.slice(cycleId.indexOf(":") + 1) : cycleId;
  const [number, dev] = rest.split("__dev");
  return dev === undefined ? number : `${number} · Abweichung ${Number(dev) + 1}`;
}

// Breite eines Containers messen (ResponsiveContainer misst in CSS-Grid-Zellen zu breit)
export function Sized({ height, children }: { height: number; children: (width: number) => ReactNode }) {
  const ref = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(0);
  useEffect(() => {
    if (!ref.current) return;
    const observer = new ResizeObserver(([entry]) => setWidth(Math.floor(entry.contentRect.width)));
    observer.observe(ref.current);
    return () => observer.disconnect();
  }, []);
  return <div ref={ref} style={{ width: "100%", height }}>{width > 0 && children(width)}</div>;
}

// Waagrechte Balken (anklickbar, Wert und Zusatz daneben)
export function Bars({ items, active, onClick, highlight = [], compact = false }: {
  items: { name: string; value: number; sub: string }[]; active: string | null; onClick?: (name: string) => void;
  highlight?: string[]; compact?: boolean;
}) {
  const max = Math.max(...items.map((it) => it.value), 1e-9);
  return (
    <div className={`hbars ${compact ? "compact" : ""}`}>
      {items.map((it) => (
        <div key={it.name} className={`hbar ${it.name === active || highlight.includes(it.name) ? "active" : ""} ${onClick ? "clickable" : ""}`}
             onClick={onClick ? () => onClick(it.name) : undefined} title={it.sub}>
          <span className="hbar-name">{it.name}</span>
          <span className="hbar-track"><span className="hbar-fill" style={{ width: `${(it.value / max) * 100}%` }} /></span>
          <span className="hbar-value">{formatNumber(it.value, 2)}</span>
          <span className="hbar-sub">{it.sub}</span>
        </div>
      ))}
    </div>
  );
}

// T² / SPE: welche Kennzahl ihren Grenzwert überschreitet (Zusatzinformation, kein Alarm)
export const t2SpeMarker = (v: T2Spe | null) =>
  !v ? "–" : v.t2_over && v.spe_over ? "T² + SPE" : v.t2_over ? "T²" : v.spe_over ? "SPE" : "";

export const TEXT_T2_SPE =
  "T² misst, wie extrem der Zyklus innerhalb der gelernten Normalmuster liegt (Abstand im Raum der 47 Hauptkomponenten). " +
  "SPE misst den Anteil, den diese Muster nicht erklären – ein im Training nicht gesehenes Muster. Grenzwerte: Quantil 0,985 " +
  "der normalen Validierungszyklen (Vergleichsverfahren T² + SPE; Validierung 4 von 6 Kriterien, instabiler " +
  "Grenzwert, VK 0,30). Nur Information: Status und Alarm kommen allein vom Autoencoder.";

// Verlässlichkeit des Scores nach Anzahl der Trainingszyklen der Rezeptur (meist 3–4 je Rezeptur)
export const FEW_TRAIN_CYCLES = 3;
export function RecipeReliability({ total, train }: { total: number | null; train: number | null }) {
  if (train === null || total === null) return null;
  const level = train === 0 ? "new" : train < FEW_TRAIN_CYCLES ? "few" : "ok";
  const text = level === "new"
    ? "Neue Rezeptur – nicht in den Trainingsdaten. Der Anomaliewert beruht auf einer Extrapolation des Rezepturmodells und ist " +
      "weniger verlässlich; ein erhöhter Anomaliewert kann von der Rezeptur statt vom Prozess kommen."
    : level === "few"
      ? `Nur ${train} Trainingszyklus${train === 1 ? "" : "en"} für diese Rezeptur – Anomaliewert eingeschränkt verlässlich.`
      : `${train} Trainingszyklen für diese Rezeptur – Anomaliewert verlässlich (übliche Abdeckung 3–4 Zyklen je Rezeptur).`;
  return (
    <div className={`reliability ${level}`}>
      <b>Zyklen dieser Rezeptur: {total}</b> (davon {train} im Training) · {text}
    </div>
  );
}
