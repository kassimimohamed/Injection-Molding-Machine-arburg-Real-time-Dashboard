import { useEffect, useMemo, useState } from "react";
import { CartesianGrid, ReferenceArea, ReferenceLine, Scatter, ScatterChart, Tooltip, XAxis, YAxis } from "recharts";
import { fetchCycles, fetchExplanation, fetchT2SpeReference } from "./api";
import { currentRange } from "./PeriodBar";
import {
  Empty, Info, Loading, RecipeBadge, RecipeReliability, STATUS_COLOR, Sized, StatusBadge, TEXT_SHAP, TEXT_T2_SPE, TEXT_Z,
  Bars, cycleNumber, reasonText, formatDateTime, formatNumber, recipeShort, recipeText, t2SpeMarker, tickNumber,
} from "./common";
import type { Period } from "./PeriodBar";
import type { CycleRow, Explanation, T2Spe, T2SpeReference } from "./types";

// Vergleichspunkte werden einmal geladen und für alle Zyklen wiederverwendet
let referenceCache: Promise<T2SpeReference> | null = null;
const loadReference = () => (referenceCache ??= fetchT2SpeReference().catch((e) => { referenceCache = null; throw e; }));

interface Props {
  period: Period | null;
  cycleId: string | null;
  onCycle: (id: string) => void;
}

type SortKey = "cycle_start" | "cycle_id" | "recipe" | "recipe_cycles" | "score" | "status" | "t2_spe";

export function DiagnosisTab({ period, cycleId, onCycle }: Props) {
  return (
    <div className="diagnosis-layout">
      <CycleList period={period} cycleId={cycleId} onCycle={onCycle} />
      <div className="stack">
        {cycleId ? <Diagnosis cycleId={cycleId} /> : <section className="card"><Empty text="Bitte links einen Zyklus auswählen." /></section>}
      </div>
    </div>
  );
}

// ---------------------------------------------------------------- Zyklusliste des Zeitraums
function CycleList({ period, cycleId, onCycle }: Props) {
  const [rows, setRows] = useState<CycleRow[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [search, setSearch] = useState("");
  const [onlyFlagged, setOnlyFlagged] = useState(false);
  const [onlyNotRated, setOnlyNotRated] = useState(false);
  const [synthetic, setSynthetic] = useState(cycleId?.includes("__dev") ?? false);
  const [sort, setSort] = useState<{ key: SortKey; asc: boolean }>({ key: "cycle_start", asc: false });

  useEffect(() => {
    if (!period) return;
    setRows(null);
    const load = () => {
      const { from, to } = currentRange(period);
      fetchCycles(from, to, synthetic).then((c) => { setRows(c.cycles); setError(null); })
        .catch((e) => setError(String(e.message ?? e)));
    };
    load();
    const timer = window.setInterval(load, 10_000);     // neue Zyklen ohne Neuladen der Seite
    return () => window.clearInterval(timer);
  }, [period?.from, period?.to, period?.rolling, synthetic]);

  const shown = useMemo(() => {
    const q = search.trim().toLowerCase();
    const list = (rows ?? []).filter((r) =>
      (!q || r.cycle_id.toLowerCase().includes(q)) &&
      (!onlyFlagged || r.status === "Auffällig") && (!onlyNotRated || r.status === "Nicht bewertet"));
    const value = (r: CycleRow) =>
      sort.key === "score" ? r.score ?? -Infinity : sort.key === "recipe_cycles" ? r.recipe_cycles ?? -1
        : sort.key === "t2_spe" ? t2SpeMarker(r.t2_spe) : (r[sort.key] ?? "") as string;
    return [...list].sort((x, y) => (value(x) < value(y) ? -1 : value(x) > value(y) ? 1 : 0) * (sort.asc ? 1 : -1));
  }, [rows, search, onlyFlagged, onlyNotRated, sort]);

  const header = (key: SortKey, label: string) => (
    <th onClick={() => setSort((s) => ({ key, asc: s.key === key ? !s.asc : key !== "cycle_start" && key !== "score" }))}
        className={sort.key === key ? "sorted" : ""}>
      {label} {sort.key === key ? (sort.asc ? "▲" : "▼") : ""}
    </th>
  );

  return (
    <section className="card cycle-list">
      <h2>Zyklen im Zeitraum</h2>
      <div className="filters">
        <input value={search} onChange={(e) => setSearch(e.target.value)} placeholder="Suche nach Zyklusnummer" />
        <label><input type="checkbox" checked={onlyFlagged} onChange={(e) => setOnlyFlagged(e.target.checked)} /> nur Auffällige</label>
        <label><input type="checkbox" checked={onlyNotRated} onChange={(e) => setOnlyNotRated(e.target.checked)} /> nur Nicht bewertet</label>
        <label><input type="checkbox" checked={synthetic} onChange={(e) => setSynthetic(e.target.checked)} /> synthetische Abweichungen</label>
      </div>
      {error ? <div className="error">{error}</div> : !rows ? <Loading text="Zyklen werden geladen …" /> :
        shown.length === 0 ? <Empty text={rows.length ? "Keine Zyklen für diesen Filter" : "Keine Zyklen im Zeitraum"} /> : (
          <div className="table-scroll">
            <table className="table list">
              <thead>
                <tr>{header("cycle_id", "Zyklus")}{header("cycle_start", "Datum / Zeit")}{header("recipe", "Rezeptur")}{header("recipe_cycles", "Zyklen / Training")}
                  {header("score", "Anomaliewert")}{header("status", "Status")}{header("t2_spe", "T² / SPE")}</tr>
              </thead>
              <tbody>
                {shown.map((r) => (
                  <tr key={r.cycle_id} className={r.cycle_id === cycleId ? "active" : ""} onClick={() => onCycle(r.cycle_id)}
                      ref={r.cycle_id === cycleId ? (el) => el?.scrollIntoView({ block: "nearest" }) : undefined}>
                    <td className="mono">{cycleNumber(r.cycle_id)}</td>
                    <td>{formatDateTime(r.cycle_start)}</td>
                    <td>{recipeShort(r.recipe)}</td>
                    <td className={`num ${r.recipe_train_cycles === 0 ? "warn" : ""}`}
                        title="Zyklen dieser Rezeptur insgesamt / davon in den Trainingsdaten">
                      {r.recipe_cycles ?? "–"} / {r.recipe_train_cycles ?? "–"}
                    </td>
                    <td className="num">{formatNumber(r.score)}</td>
                    <td><span className="dot" style={{ background: STATUS_COLOR[r.status] }} />{r.status}</td>
                    <td className="t2spe" title="Kennzahl über ihrem Grenzwert (nur Information, kein Alarm)">{t2SpeMarker(r.t2_spe)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      {rows && <p className="note">{shown.length} von {rows.length} Zyklen</p>}
    </section>
  );
}

// ---------------------------------------------------------------- T² und SPE (Zusatzinformation)
function T2SpeCard({ cycleId, values: v }: { cycleId: string; values: T2Spe }) {
  const rows = [
    { name: "T²", value: v.t2, limit: v.t2_limit, over: v.t2_over,
      meaning: "Zyklus weicht innerhalb der gelernten Normalmuster stark ab" },
    { name: "SPE", value: v.spe, limit: v.spe_limit, over: v.spe_over,
      meaning: "Zyklus zeigt ein Muster, das im Training nicht vorkam" },
  ];
  const verdict = v.t2_over && v.spe_over ? "Beide Kennzahlen über dem Grenzwert."
    : v.t2_over ? "Nur T² über dem Grenzwert: bekanntes Muster, aber ungewöhnlich stark ausgeprägt."
      : v.spe_over ? "Nur SPE über dem Grenzwert: neues, im Training nicht gesehenes Muster."
        : "Beide Kennzahlen unter dem Grenzwert.";
  return (
    <section className="card">
      <div className="card-head">
        <h2>T² und SPE <Info text={TEXT_T2_SPE} /></h2>
        <p className="note">Nur Information – Status und Alarm kommen vom Anomaliewert (Autoencoder).</p>
      </div>
      <table className="table t2spe-table">
        <thead><tr><th>Kennzahl</th><th>Wert</th><th>Grenzwert</th><th>Verhältnis</th><th>Bedeutung bei Überschreitung</th></tr></thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.name} className={r.over ? "over" : ""}>
              <td><b>{r.name}</b></td>
              <td className="num">{formatNumber(r.value, 2)}</td>
              <td className="num">{formatNumber(r.limit, 2)}</td>
              <td className="num">{formatNumber(r.value / r.limit, 2)}{r.over ? " ▲" : ""}</td>
              <td>{r.meaning}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="note">{verdict}</p>
      <T2SpeChart cycleId={cycleId} values={v} />
    </section>
  );
}

// Streudiagramm T² gegen SPE: normale Zyklen grau, Grenzwerte gestrichelt, ausgewählter Zyklus hervorgehoben
function T2SpeChart({ cycleId, values: v }: { cycleId: string; values: T2Spe }) {
  const [ref, setRef] = useState<T2SpeReference | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => { loadReference().then(setRef).catch((e) => setError(String(e.message ?? e))); }, []);
  if (error) return <div className="error">{error}</div>;
  if (!ref) return <Loading text="Vergleichszyklen werden geladen …" />;

  const toPoints = (rows: [number, number][]) => rows.map(([t2, spe]) => ({ t2, spe }));
  const training = toPoints(ref.training);
  const validation = toPoints(ref.validation);
  const all = [...training, ...validation, { t2: v.t2, spe: v.spe }];
  // logarithmische Achsen; Bereich deckt Punkte und Grenzwerte ab
  const range = (k: "t2" | "spe", limit: number) => {
    const vals = all.map((p) => p[k]).concat(limit);
    return [Math.min(...vals) * 0.8, Math.max(...vals) * 1.25] as [number, number];
  };
  const xDomain = range("t2", v.t2_limit);
  const yDomain = range("spe", v.spe_limit);
  const ticks = ([lo, hi]: [number, number]) =>
    [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000].filter((t) => t >= lo && t <= hi);
  const above = (rows: { t2: number; spe: number }[]) => rows.filter((p) => p.t2 > v.t2_limit || p.spe > v.spe_limit).length;
  const color = v.t2_over || v.spe_over ? "#c43226" : "#176b87";

  return (
    <>
      <h3>Lage des Zyklus im Vergleich zu den normalen Zyklen</h3>
      <div className="legend">
        <span><i style={{ background: "#b8c2c8" }} />Training, normal ({training.length})</span>
        <span><i style={{ background: "#7fb3c4" }} />Validierung, normal ({validation.length})</span>
        <span><i style={{ background: color, width: 12, height: 12 }} />Zyklus {cycleNumber(cycleId)}</span>
        <span><i className="line red" />Grenzwerte (Quantil {formatNumber(ref.limits.q, 3)})</span>
      </div>
      <Sized height={380}>
        {(width) => (
          <ScatterChart width={width} height={380} margin={{ top: 14, right: 24, bottom: 34, left: 18 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#e8edef" />
            {/* Bereiche oberhalb der Grenzwerte leicht hinterlegt */}
            <ReferenceArea x1={v.t2_limit} x2={xDomain[1]} y1={yDomain[0]} y2={yDomain[1]} fill="#fae2e2" fillOpacity={0.35} ifOverflow="hidden" />
            <ReferenceArea x1={xDomain[0]} x2={v.t2_limit} y1={v.spe_limit} y2={yDomain[1]} fill="#fae2e2" fillOpacity={0.35} ifOverflow="hidden" />
            <XAxis type="number" dataKey="t2" scale="log" domain={xDomain} ticks={ticks(xDomain)} allowDataOverflow
                   tickFormatter={tickNumber} fontSize={12}
                   label={{ value: "T² (Abstand innerhalb der Normalmuster, log.)", position: "bottom", offset: 14, fontSize: 12, fill: "#65717a" }} />
            <YAxis type="number" dataKey="spe" scale="log" domain={yDomain} ticks={ticks(yDomain)} allowDataOverflow
                   tickFormatter={tickNumber} fontSize={12}
                   label={{ value: "SPE (nicht erklärter Anteil, log.)", angle: -90, position: "insideLeft", offset: 0, dy: 90, fontSize: 12, fill: "#65717a" }} />
            <ReferenceLine x={v.t2_limit} stroke="#c43226" strokeDasharray="6 4"
                           label={{ value: `T²-Grenze ${formatNumber(v.t2_limit, 1)}`, position: "insideTopRight", fontSize: 11, fill: "#c43226" }} />
            <ReferenceLine y={v.spe_limit} stroke="#c43226" strokeDasharray="6 4"
                           label={{ value: `SPE-Grenze ${formatNumber(v.spe_limit, 1)}`, position: "insideTopLeft", fontSize: 11, fill: "#c43226" }} />
            <Tooltip cursor={false} content={({ active, payload }) => {
              if (!active || !payload?.length) return null;
              const p = payload[0].payload as { t2: number; spe: number };
              return <div className="tip">{payload[0].name}<br />T² {formatNumber(p.t2, 1)} · SPE {formatNumber(p.spe, 1)}</div>;
            }} />
            <Scatter name="Training, normal" data={training} fill="#b8c2c8" fillOpacity={0.7} shape="circle" isAnimationActive={false} />
            <Scatter name="Validierung, normal" data={validation} fill="#7fb3c4" fillOpacity={0.9} shape="circle" isAnimationActive={false} />
            <Scatter name={`Zyklus ${cycleNumber(cycleId)}`} data={[{ t2: v.t2, spe: v.spe }]} fill={color} stroke="#20272d" strokeWidth={1.5}
                     shape="diamond" legendType="diamond" isAnimationActive={false}
                     {...{ size: 220 }} />
          </ScatterChart>
        )}
      </Sized>
      <p className="note">
        Über einem Grenzwert liegen {above(training)} von {training.length} Trainingszyklen und {above(validation)} von {validation.length} normalen
        Validierungszyklen. Ein Zyklus weit rechts ist in bekannten Mustern extrem, ein Zyklus weit oben zeigt ein neues Muster.
      </p>
    </>
  );
}

// ---------------------------------------------------------------- Diagnose: grob → fein
function Diagnosis({ cycleId }: { cycleId: string }) {
  const [data, setData] = useState<Explanation | null>(null);
  const [error, setError] = useState<string | null>(null);

  // Erklärung laden; SHAP anfordern und abfragen, bis die Hintergrundberechnung fertig ist
  useEffect(() => {
    setData(null);
    setError(null);
    let stopped = false;
    let timer: number | undefined;
    const poll = (request: boolean) =>
      fetchExplanation(cycleId, request)
        .then((d) => {
          if (stopped) return;
          setData(d);
          if (d.shap_status === "läuft") timer = window.setTimeout(() => poll(false), 3000);
        })
        .catch((e) => !stopped && setError(String(e.message ?? e)));
    void poll(true);
    return () => { stopped = true; window.clearTimeout(timer); };
  }, [cycleId]);

  if (error) return <div className="error">{error}</div>;
  if (!data) return <section className="card"><Loading text="Diagnose wird geladen …" /></section>;

  const shapReady = data.shap_status === "fertig";
  const metric = shapReady ? "shap" : "z";
  const subsystems = [...(data.subsystems ?? [])].sort((a, b) => b[metric] - a[metric]);
  const top3 = subsystems.slice(0, 3);

  return (
    <>
      <section className="card selected">
        <div>
          <h2>Zyklus {cycleNumber(data.cycle_id)}</h2>
          <p>{formatDateTime(data.cycle_start, true)} · {data.origin === "synthetisch" && <>synthetische Abweichung · </>}<StatusBadge status={data.status} />
            {data.score !== null && <> · Anomaliewert {formatNumber(data.score)} (τ = {formatNumber(data.tau, 4)})</>}</p>
          <p>Rezeptur: {recipeText(data.recipe)} <RecipeBadge known={data.recipe_known} /></p>
          <RecipeReliability total={data.recipe_cycles} train={data.recipe_train_cycles} />
        </div>
      </section>

      {data.t2_spe && <T2SpeCard cycleId={data.cycle_id} values={data.t2_spe} />}

      {data.subsystems === null ? (
        <section className="card blocked">
          {data.reason?.startsWith("Phasenkontrolle") ? (
            <>
              <h2>Nicht bewertbar, erkannt durch die Phasenkontrolle</h2>
              <p>Fehlende Phasen: {data.reason.replace("Phasenkontrolle: ", "")}. Für diesen Zyklus wird keine Erklärung berechnet.</p>
            </>
          ) : (
            <><h2>Nicht bewertet</h2><p>{reasonText(data.reason ?? "")}. Für diesen Zyklus wird keine Erklärung berechnet.</p></>
          )}
        </section>
      ) : (
        <section className="card">
          <div className="card-head">
            <h2>Eingrenzung: Teilsystem → Signal</h2>
            <p className="note">Hinweis zur Eingrenzung, keine automatische Diagnose.</p>
          </div>
          {shapReady ? (
            <p className="note">SHAP berechnet in {formatNumber(data.shap_seconds ?? null, 1)} s (100 Hintergrundzyklen, 2 · 103 + 2048 = 2254 Auswertungen).</p>
          ) : (
            <Loading text="SHAP wird berechnet … bis dahin Rangfolge nach den z-Werten." />
          )}

          <h3>1 · Teilsysteme {shapReady ? <>(Σ |SHAP| <Info text={TEXT_SHAP} />)</> : <>(Σ |z| <Info text={TEXT_Z} />)</>}</h3>
          <Bars items={subsystems.map((s) => ({ name: s.subsystem, value: s[metric], sub: `${s.n_features} Merkmale` }))}
                active={null} highlight={top3.map((s) => s.subsystem)} />
          <p className="note">Teilsysteme mit vielen Merkmalen (z. B. Werkzeugbewegung) erhalten tendenziell höhere Summenbeiträge.</p>

          <h3>2 · Signale in den Top-3-Teilsystemen {shapReady ? <>(Σ |SHAP| <Info text={TEXT_SHAP} />)</> : <>(Σ |z| <Info text={TEXT_Z} />)</>}</h3>
          <div className="levels three">
            {top3.map((sub, k) => (
              <div key={sub.subsystem} className="level-box">
                <h4>{k + 1}. {sub.subsystem}</h4>
                <Bars items={[...sub.signals].sort((a, b) => b[metric] - a[metric])
                  .map((g) => ({ name: g.signal, value: g[metric], sub: `${g.features.length} Merkmale` }))} active={null} compact />
              </div>
            ))}
          </div>
        </section>
      )}
    </>
  );
}
