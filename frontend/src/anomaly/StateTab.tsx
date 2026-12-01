import { useEffect, useMemo, useRef, useState } from "react";
import type { ReactNode } from "react";
import {
  CartesianGrid, Line, LineChart, ReferenceLine, Scatter, ScatterChart, Tooltip, XAxis, YAxis,
} from "recharts";
import { fetchCurves, fetchCycles, fetchExplanation, fetchSummary } from "./api";
import {
  Empty, Info, Loading, RecipeBadge, RecipeReliability, SIGNALS, STATUS_COLOR, Sized, StatusBadge, TEXT_ALARM_RATE,
  cycleNumber, reasonText, formatDateTime, formatDay, formatNumber, recipeShort, recipeText, tickNumber,
} from "./common";
import { currentRange } from "./PeriodBar";
import type { Period } from "./PeriodBar";
import type { Curves, CycleRow, Explanation, Summary } from "./types";

interface Props {
  period: Period | null;
  selected: string | null;
  onSelect: (id: string) => void;
  onDiagnose: (id: string) => void;
}

const Y_AXIS_WIDTH = 56;
const RECIPE_MARKER_LIMIT = 200;

export function StateTab({ period, selected, onSelect, onDiagnose }: Props) {
  const [rows, setRows] = useState<CycleRow[] | null>(null);
  const [tau, setTau] = useState<number | null>(null);
  const [summary, setSummary] = useState<Summary | null>(null);
  const [curves, setCurves] = useState<Curves | null>(null);
  const [curvesError, setCurvesError] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [view, setView] = useState<[number, number]>([0, 0]);

  // Zyklen und Kennzahlen des Zeitraums; neue Daten alle 10 s nachladen
  useEffect(() => {
    if (!period) return;
    setRows(null);
    const load = () => {
      const { from, to } = currentRange(period);
      return Promise.all([fetchCycles(from, to), fetchSummary(from, to)])
        .then(([c, s]) => {
          setRows((old) => {
            if (!old || old.length !== c.cycles.length) setView([0, Math.max(0, c.cycles.length - 1)]);
            return c.cycles;
          });
          setTau(c.tau ?? c.cycles[0]?.tau ?? null);
          setSummary(s);
          setError(null);
        })
        .catch((e) => setError(String(e.message ?? e)));
    };
    void load();
    const timer = window.setInterval(load, 10_000);
    return () => window.clearInterval(timer);
  }, [period?.from, period?.to, period?.rolling]);

  // Voreinstellung: letzter Zyklus des Zeitraums; war der letzte gewählt, folgt die Auswahl einem neuen Zyklus
  const lastId = useRef<string | null>(null);
  useEffect(() => {
    if (!rows?.length) return;
    const last = rows[rows.length - 1].cycle_id;
    if (!selected || !rows.some((r) => r.cycle_id === selected) || selected === lastId.current) onSelect(last);
    lastId.current = last;
  }, [rows]);

  useEffect(() => {
    if (!selected) return;
    setCurves(null);
    setCurvesError(null);
    let stale = false;      // Antwort einer früheren Auswahl verwerfen
    fetchCurves(selected).then((c) => !stale && setCurves(c)).catch((e) => !stale && setCurvesError(String(e.message ?? e)));
    return () => { stale = true; };
  }, [selected]);

  const [ask, setAsk] = useState<string | null>(null);     // Zyklus, für den „zur Diagnose?“ gefragt wird
  const [explain, setExplain] = useState<Explanation | null>(null);
  useEffect(() => {
    if (!selected) return;
    setExplain(null);
    let stopped = false;
    let timer: number | undefined;
    const poll = (request: boolean) =>
      fetchExplanation(selected, request).then((d) => {
        if (stopped) return;
        setExplain(d);
        if (d.shap_status === "läuft") timer = window.setTimeout(() => poll(false), 3000);
      }).catch(() => !stopped && setExplain(null));
    void poll(true);
    return () => { stopped = true; window.clearTimeout(timer); };
  }, [selected]);
  const ranking = signalRanking(explain);

  const current = rows?.find((r) => r.cycle_id === selected) ?? null;

  return (
    <>
      {error && <div className="error">Daten nicht verfügbar: {error}</div>}

      {rows && rows.length > 0 && <MachineState rows={rows} />}

      <section className="summary">
        <SummaryCard label="Zyklen" value={summary?.cycles} />
        <SummaryCard label="Auffällig" value={summary?.flagged} color={STATUS_COLOR["Auffällig"]} />
        <SummaryCard label="Nicht bewertet" value={summary?.not_rated} color={STATUS_COLOR["Nicht bewertet"]} />
        <SummaryCard label={<>Alarmquote <Info text={TEXT_ALARM_RATE} /></>}
                     value={summary?.alarm_rate == null ? undefined : `${formatNumber(summary.alarm_rate * 100, 1)} %`} />
      </section>

      <section className="card">
        <div className="card-head">
          <h2>Anomaliewert je Zyklus</h2>
          <div className="legend">
            {(["OK", "Auffällig", "Nicht bewertet"] as const).map((s) => (
              <span key={s}><i style={{ background: STATUS_COLOR[s] }} />{s}</span>
            ))}
            <span><i className="line red" />Grenzwert τ = {formatNumber(tau, 4)}</span>
            <span><i className="line day" />Tageswechsel</span>
            <span><i className="line recipe" />Rezepturwechsel (bei ≤ {RECIPE_MARKER_LIMIT} Zyklen im Ausschnitt)</span>
          </div>
        </div>
        {!rows ? <Loading text="Zyklen werden geladen …" /> : rows.length === 0 ? <Empty text="Keine Zyklen im Zeitraum" /> : (
          <ScoreChart rows={rows} tau={tau} selected={selected} onSelect={(id) => { onSelect(id); setAsk(id); }} view={view} onView={setView} />
        )}
      </section>

      {ask && rows?.some((r) => r.cycle_id === ask) && (() => {
        const r = rows.find((x) => x.cycle_id === ask)!;
        return (
          <div className="ask" role="dialog" aria-label="Zyklus in der Diagnose ansehen">
            <div>
              <b>Zyklus {cycleNumber(r.cycle_id)}</b> · {formatDateTime(r.cycle_start, true)} · <StatusBadge status={r.status} />
              {r.score !== null && <> · Anomaliewert {formatNumber(r.score)}</>}
            </div>
            <button className="primary" onClick={() => { setAsk(null); onDiagnose(r.cycle_id); }}>Zur Diagnose</button>
            <button className="ask-close" aria-label="Schließen" onClick={() => setAsk(null)}>×</button>
          </div>
        );
      })()}

      {current && (
        <section className="card">
          <div className="card-head">
            <h2>Prozessparameter: {current.cycle_id === rows?.[rows.length - 1]?.cycle_id ? "letzter Zyklus" : "gewählter Zyklus"} {cycleNumber(current.cycle_id)} im Vergleich</h2>
            <p className="note">
              Farbig: Zyklus {cycleNumber(current.cycle_id)} ({formatDateTime(current.cycle_start)}, {current.status}) · grau: alle
              {curves?.cycle_id === current.cycle_id ? ` ${curves.peer_ids.length}` : ""} weiteren Zyklen derselben Rezeptur ({recipeShort(current.recipe)}).
              Punkt im Verlauf des Anomaliewerts anklicken, um einen anderen Zyklus zu vergleichen. Reihenfolge nach Beitrag zum Anomaliewert.
            </p>
          </div>
          {curvesError ? <Empty text={`Keine Kurven: ${curvesError}`} /> : !curves || curves.cycle_id !== current.cycle_id ? <Loading text="Kurven werden geladen …" /> : (
            <>
              <RecipeReliability total={current.recipe_cycles} train={current.recipe_train_cycles} />
              <div className="params">
                {sortByRanking(Object.keys(SIGNALS), ranking).map((s) => (
                  <ParameterChart key={s} signal={s} curves={curves} rank={ranking.find((r) => r.signal === SIGNALS[s].label)}
                                  color={current.status === "Nicht bewertet" ? "#1f4e9c" : STATUS_COLOR[current.status]} />
                ))}
              </div>
            </>
          )}
        </section>
      )}
    </>
  );
}

function SummaryCard({ label, value, color }: { label: ReactNode; value: number | string | undefined; color?: string }) {
  return (
    <div className="summary-card">
      <span>{label}</span>
      <strong style={color ? { color } : undefined}>{value ?? "–"}</strong>
    </div>
  );
}

// ---------------------------------------------------------------- Scoreverlauf (fortlaufender Zyklusindex)
function ScoreChart({ rows, tau, selected, onSelect, view, onView }: {
  rows: CycleRow[]; tau: number | null; selected: string | null; onSelect: (id: string) => void;
  view: [number, number]; onView: (v: [number, number]) => void;
}) {
  const [a, b] = view;
  const indexed = useMemo(() => rows.map((r, i) => ({ i, y: r.score, row: r })), [rows]);
  const visible = indexed.slice(a, b + 1);
  const rated = visible.filter((p) => p.y !== null);
  const notRated = visible.filter((p) => p.y === null).map((p) => ({ ...p, y: 0 }));
  const yMax = Math.max(2, ...rated.map((p) => p.y as number), (tau ?? 0) * 1.15);
  const yTop = Math.ceil(yMax * 2) / 2;

  // Tageswechsel und Rezepturwechsel als senkrechte Marken; Datumsbeschriftung nur mit Mindestabstand,
  // Rezepturwechsel nur in Ausschnitten bis RECIPE_MARKER_LIMIT Zyklen (sonst nicht unterscheidbar)
  const days: { x: number; label: string }[] = [];
  const recipes: number[] = [];
  const minLabelGap = (b - a + 1) / 12;
  let lastLabel = -Infinity;
  for (let i = Math.max(1, a); i <= b; i++) {
    if (formatDay(rows[i].cycle_start) !== formatDay(rows[i - 1].cycle_start)) {
      const show = i - lastLabel >= minLabelGap;
      if (show) lastLabel = i;
      days.push({ x: i - 0.5, label: show ? formatDay(rows[i].cycle_start) : "" });
    } else if (b - a + 1 <= RECIPE_MARKER_LIMIT && rows[i].recipe !== rows[i - 1].recipe) recipes.push(i - 0.5);
  }
  const domain: [number, number] = [a - 0.5, b + 0.5];
  const select = (p: any) => p?.payload?.row && onSelect(p.payload.row.cycle_id);
  const dot = (props: any) => {
    const r = props.payload.row as CycleRow;
    const on = r.cycle_id === selected;
    return <circle cx={props.cx} cy={props.cy} r={on ? 7 : 4} fill={STATUS_COLOR[r.status]} stroke={on ? "#111" : "#fff"}
                   strokeWidth={on ? 2.5 : 0.8} style={{ cursor: "pointer" }} />;
  };

  return (
    <div>
      <div className="day-start">Beginn: {formatDay(rows[a].cycle_start)}</div>
      <Sized height={300}>{(width) => (
        <ScatterChart width={width} height={300} margin={{ top: 22, right: 16, bottom: 18, left: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#e3e6ea" />
          <XAxis dataKey="i" type="number" domain={domain} allowDecimals={false} tickFormatter={(v) => String(Math.round(v) + 1)}
                 label={{ value: "Zyklus im Zeitraum (fortlaufend)", position: "insideBottom", offset: -12, fontSize: 12 }} />
          <YAxis dataKey="y" type="number" domain={[0, yTop]} width={Y_AXIS_WIDTH} tickFormatter={tickNumber}
                 label={{ value: "Anomaliewert", angle: -90, position: "insideLeft", offset: 10, fontSize: 12 }} />
          {recipes.map((x) => <ReferenceLine key={`r${x}`} x={x} stroke="#9b7fd1" strokeDasharray="3 3" strokeWidth={0.8} ifOverflow="hidden" />)}
          {days.map((d) => (
            <ReferenceLine key={`d${d.x}`} x={d.x} stroke="#3b4350" strokeWidth={1.2} ifOverflow="hidden"
                           label={{ value: d.label, position: "top", fontSize: 11, fill: "#3b4350" }} />
          ))}
          {tau && <ReferenceLine y={tau} stroke="#c43226" strokeDasharray="6 4" />}
          <Tooltip cursor={false} content={<CycleTip />} />
          <Scatter data={rated} isAnimationActive={false} onClick={select} shape={dot} />
        </ScatterChart>
      )}</Sized>
      <div className="band">
        <span className="band-label">Nicht bewertet ({notRated.length})</span>
        <Sized height={30}>{(width) => (
          <ScatterChart width={width} height={30} margin={{ top: 3, right: 16, bottom: 3, left: 0 }}>
            <XAxis dataKey="i" type="number" domain={domain} hide />
            <YAxis dataKey="y" type="number" domain={[-1, 1]} width={Y_AXIS_WIDTH} tick={false} axisLine={false} />
            <Tooltip cursor={false} content={<CycleTip />} />
            <Scatter data={notRated} isAnimationActive={false} onClick={select} shape={(p: any) => {
              const on = p.payload.row.cycle_id === selected;
              return <rect x={p.cx - (on ? 5 : 3)} y={p.cy - (on ? 10 : 8)} width={on ? 10 : 6} height={on ? 20 : 16} rx={2}
                           fill={STATUS_COLOR["Nicht bewertet"]} stroke={on ? "#111" : "none"} strokeWidth={2} style={{ cursor: "pointer" }} />;
            }} />
          </ScatterChart>
        )}</Sized>
      </div>
    </div>
  );
}

function CycleTip({ active, payload }: any) {
  const r = active ? (payload?.[0]?.payload?.row as CycleRow | undefined) : undefined;
  if (!r) return null;
  return (
    <div className="tip">
      <b>Zyklus {cycleNumber(r.cycle_id)}</b><br />
      {formatDateTime(r.cycle_start, true)}<br />
      Anomaliewert: {formatNumber(r.score)} · <span style={{ color: STATUS_COLOR[r.status], fontWeight: 600 }}>{r.status}</span><br />
      Rezeptur: {recipeShort(r.recipe)}
    </div>
  );
}

// ---------------------------------------------------------------- Maschinenzustand
// Regel: Anomalie, wenn die letzten ANOMALIE_AB Zyklen des Zeitraums alle abnormal sind, sonst Normal.
// Abnormal = Auffällig (Score > τ) oder Nicht bewertet (Phasenkontrolle gestoppt; im Modell ebenfalls ein Alarm).
const ANOMALIE_AB = 5;
const TEXT_MACHINE_STATE =
  `Anomalie: die letzten ${ANOMALIE_AB} Zyklen des Zeitraums sind alle abnormal (Auffällig oder von der Phasenkontrolle ` +
  `gestoppt). Sonst Normal. Einzelne abnormale Zyklen ändern den Zustand nicht.`;

function MachineState({ rows }: { rows: CycleRow[] }) {
  const abnormal = (r: CycleRow) => r.status !== "OK";
  let current = 0;
  for (let i = rows.length - 1; i >= 0 && abnormal(rows[i]); i--) current++;
  let longest = 0;
  let run = 0;
  for (const r of rows) {
    run = abnormal(r) ? run + 1 : 0;
    longest = Math.max(longest, run);
  }
  const last = rows[rows.length - 1];
  const anomaly = current >= ANOMALIE_AB;
  const color = anomaly ? "#c43226" : "#2d9b66";
  return (
    <section className="machine-state" style={{ borderLeftColor: color }}>
      <div>
        <span className="ms-label">Maschinenzustand <Info text={TEXT_MACHINE_STATE} /></span>
        <strong style={{ color }}>{anomaly ? "Anomalie" : "Normal"}</strong>
        <span className="ms-text">
          {anomaly ? `letzte ${current} Zyklen abnormal (Grenze ${ANOMALIE_AB})` : `weniger als ${ANOMALIE_AB} abnormale Zyklen in Folge`}
        </span>
      </div>
      <div>
        <span className="ms-label">Aufeinanderfolgende abnormale Zyklen</span>
        <strong style={{ color: current > 0 ? "#c43226" : undefined }}>{current} <small>/ {ANOMALIE_AB}</small></strong>
        <span className="ms-text">längste Folge im Zeitraum: {longest}</span>
      </div>
      <div>
        <span className="ms-label">Letzter Zyklus</span>
        <strong className="ms-small">Zyklus {cycleNumber(last.cycle_id)}</strong>
        <span className="ms-text">{formatDateTime(last.cycle_start, true)} · <StatusBadge status={last.status} />
          {last.score !== null && <> · Anomaliewert {formatNumber(last.score)}</>}{last.reason && <> · {reasonText(last.reason)}</>}</span>
        <span className="ms-text">Rezeptur: {recipeText(last.recipe)} <RecipeBadge known={last.recipe_known} /></span>
        <RecipeReliability total={last.recipe_cycles} train={last.recipe_train_cycles} />
      </div>
    </section>
  );
}

// ---------------------------------------------------------------- Ein Diagramm je Prozessparameter (echte Einheiten)
function ParameterChart({ signal, curves, color, rank }: {
  signal: string; curves: Curves; color: string; rank?: SignalRank;
}) {
  const meta = SIGNALS[signal];
  const d = curves.signals[signal];
  const rows = useMemo(() => {
    const out = [];
    for (let i = 0; i < curves.time_s.length; i++) {
      const row: Record<string, number | null> = { i, t: curves.time_s[i], sel: d.cycle[i] };
      d.peers.forEach((p, j) => (row[`p${j}`] = p[i]));
      out.push(row);
    }
    return out;
  }, [curves, signal]);
  const values = [d.cycle, ...d.peers].flat().filter((v): v is number => v !== null && Number.isFinite(v));
  const lo = values.length ? Math.min(...values) : 0;
  const hi = values.length ? Math.max(...values) : 1;
  const pad = (hi - lo) * 0.05 || 1;
  const step = niceStep((hi - lo + 2 * pad) / 4);
  const domain: [number, number] = [Math.floor((lo - pad) / step) * step, Math.ceil((hi + pad) / step) * step];
  const ticks: number[] = [];
  for (let v = domain[0]; v <= domain[1] + step / 2; v += step) ticks.push(Math.round(v / step) * step);
  return (
    <div className="graph">
      <h3>
        {rank && <span className={`rank ${rank.rank <= 3 ? "top" : ""}`}>{rank.rank}</span>}
        {meta.label} [{meta.unit}] {!meta.inModel && <span className="badge muted">nicht im Modell</span>}
        {rank && <span className="rank-value">{rank.metric === "shap" ? "Σ|SHAP|" : "Σ|z|"} {formatNumber(rank.value, 2)}</span>}
      </h3>
      <Sized height={190}>{(width) => (
        <LineChart width={width} height={190} data={rows} margin={{ top: 6, right: 12, bottom: 2, left: 4 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#eef0f2" />
          <XAxis dataKey="t" type="category" interval={99} tickFormatter={(v) => `${tickNumber(Number(v))} s`} />
          <YAxis width={Y_AXIS_WIDTH} domain={domain} ticks={ticks} interval={0} tickFormatter={tickNumber} allowDataOverflow />
          <Tooltip content={<ParamTip unit={meta.unit} color={color} />} />
          {d.peers.map((_, j) => (
            <Line key={j} dataKey={`p${j}`} stroke="#c3c8cf" strokeWidth={0.8} dot={false} isAnimationActive={false}
                  connectNulls activeDot={false} />
          ))}
          <Line dataKey="sel" stroke={color} strokeWidth={2.4} dot={false} isAnimationActive={false} connectNulls />
        </LineChart>
      )}</Sized>
    </div>
  );
}

function niceStep(raw: number) {
  const exp = Math.pow(10, Math.floor(Math.log10(raw || 1)));
  const f = raw / exp;
  return (f <= 1 ? 1 : f <= 2 ? 2 : f <= 2.5 ? 2.5 : f <= 5 ? 5 : 10) * exp;
}

function ParamTip({ active, payload, unit, color }: any) {
  const row = active ? payload?.[0]?.payload : undefined;
  if (!row) return null;
  const peers = Object.keys(row).filter((k) => /^p\d+$/.test(k) && row[k] !== null).map((k) => row[k] as number);
  return (
    <div className="tip">
      <b>t = {tickNumber(row.t)} s</b><br />
      <span style={{ color, fontWeight: 600 }}>Zyklus: {formatNumber(row.sel, 2)} {unit}</span><br />
      {peers.length > 0 && <>übrige Zyklen: {formatNumber(Math.min(...peers), 2)} … {formatNumber(Math.max(...peers), 2)} {unit}</>}
    </div>
  );
}

// ---------------------------------------------------------------- Diagnose des gewählten Zyklus
interface SignalRank {
  signal: string;
  subsystems: string[];
  value: number;
  rank: number;
  metric: "shap" | "z";
}

/** Beitrag je Prozessparameter (Signal) über alle Teilsysteme: SHAP, solange es läuft |z|. */
function signalRanking(explain: Explanation | null): SignalRank[] {
  if (!explain?.subsystems) return [];
  const metric = explain.shap_status === "fertig" ? "shap" : "z";
  const bySignal = new Map<string, { value: number; subsystems: string[] }>();
  for (const sub of explain.subsystems) {
    for (const g of sub.signals) {
      const entry = bySignal.get(g.signal) ?? { value: 0, subsystems: [] };
      entry.value += g[metric];
      entry.subsystems.push(sub.subsystem);
      bySignal.set(g.signal, entry);
    }
  }
  return [...bySignal.entries()].sort((a, b) => b[1].value - a[1].value)
    .map(([signal, e], i) => ({ signal, subsystems: e.subsystems, value: e.value, rank: i + 1, metric }));
}

function sortByRanking(signals: string[], ranking: SignalRank[]) {
  const rank = (s: string) => ranking.find((r) => r.signal === SIGNALS[s].label)?.rank ?? 99;
  return [...signals].sort((a, b) => rank(a) - rank(b));
}

