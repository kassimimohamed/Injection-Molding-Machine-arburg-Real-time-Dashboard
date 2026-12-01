import { Bar, CartesianGrid, Cell, ComposedChart, ReferenceLine, ResponsiveContainer, Scatter, Tooltip, XAxis, YAxis } from "recharts";

// Qualitätsverlauf: Ausschusswahrscheinlichkeit als Balken, darunter Prognose und reales Label als Farbstreifen.
// Balkenfarbe zeigt, ob die Prognose zum realen Label passt.

export type QualityPoint = { cycle: number; probability: number | null; predicted: 0 | 1 | null; actual: 0 | 1 | null };
type Outcome = "correct" | "false_alarm" | "missed" | "unlabelled" | "unscored";

const MAX_CYCLES = 120;
const THRESHOLD = 50;
const COLORS = { good: "#2f9e6e", bad: "#d64545", none: "#c7ced3" };
const OUTCOME: Record<Outcome, { label: string; color: string }> = {
  correct: { label: "Richtig erkannt", color: "#28758a" },
  false_alarm: { label: "Fehlalarm (Prognose schlecht, Teil gut)", color: "#e0a21b" },
  missed: { label: "Übersehen (Prognose gut, Teil schlecht)", color: "#d64545" },
  unlabelled: { label: "Noch ohne reales Label", color: "#9aa6ad" },
  unscored: { label: "Nicht bewertet", color: "#c7ced3" },
};
const PRED_ROW = -13;
const REAL_ROW = -27;

function outcome(point: QualityPoint): Outcome {
  if (point.predicted == null) return "unscored";
  if (point.actual == null) return "unlabelled";
  if (point.predicted === point.actual) return "correct";
  return point.predicted === 1 ? "false_alarm" : "missed";
}

const labelText = (value: 0 | 1 | null) => value == null ? "–" : value === 1 ? "SCHLECHT" : "GUT";
const labelColor = (value: 0 | 1 | null) => value == null ? COLORS.none : value === 1 ? COLORS.bad : COLORS.good;
const pct = (value: number) => `${value.toLocaleString("de-DE", { maximumFractionDigits: 1 })} %`;

export function QualityHistoryChart({ points }: { points: QualityPoint[] }) {
  const shown = points.slice(-MAX_CYCLES);
  const data = shown.map((point) => ({
    ...point,
    outcome: outcome(point),
    // sehr kleine Werte bleiben als schmaler Balken sichtbar; Tooltip zeigt den echten Wert
    bar: point.probability == null ? null : Math.max(point.probability, 1.2),
    predRow: point.predicted == null ? null : PRED_ROW,
    realRow: REAL_ROW,
  }));
  const counts = data.reduce((acc, point) => ({ ...acc, [point.outcome]: (acc[point.outcome] ?? 0) + 1 }), {} as Record<Outcome, number>);
  const labelled = (counts.correct ?? 0) + (counts.false_alarm ?? 0) + (counts.missed ?? 0);
  const square = Math.max(4, Math.min(16, (900 / Math.max(data.length, 1)) * 0.72));
  const shape = (key: "predicted" | "actual") => (props: { cx?: number; cy?: number; payload?: QualityPoint }) => {
    const { cx = 0, cy = 0, payload } = props;
    return <rect x={cx - square / 2} y={cy - 6} width={square} height={12} rx={2} fill={labelColor(payload?.[key] ?? null)} />;
  };

  return <div className="quality-history">
    <div className="quality-history-stats">
      <div className="stat agree"><span>Übereinstimmung</span><strong>{labelled ? pct((100 * (counts.correct ?? 0)) / labelled) : "–"}</strong><small>{counts.correct ?? 0} von {labelled} Zyklen mit realem Label</small></div>
      <div className="stat alarm"><span>Fehlalarme</span><strong>{counts.false_alarm ?? 0}</strong><small>Prognose schlecht, Teil gut</small></div>
      <div className="stat missed"><span>Übersehen</span><strong>{counts.missed ?? 0}</strong><small>Prognose gut, Teil schlecht</small></div>
      <div className="stat open"><span>Ohne Label</span><strong>{counts.unlabelled ?? 0}</strong><small>Prüfergebnis fehlt noch</small></div>
    </div>
    <div className="quality-history-chart">
      <ResponsiveContainer width="100%" height="100%">
        <ComposedChart data={data} margin={{ top: 16, right: 24, bottom: 8, left: 8 }} barCategoryGap="18%">
          <CartesianGrid vertical={false} stroke="#e3e8eb" />
          <XAxis dataKey="cycle" tick={{ fontSize: 12, fill: "#5d6b73" }} tickLine={false} axisLine={{ stroke: "#c9d2d7" }} minTickGap={24} />
          <YAxis domain={[-34, 100]} ticks={[0, 25, 50, 75, 100]} tickFormatter={(value) => `${value} %`} width={104}
            tick={{ fontSize: 12, fill: "#5d6b73" }} tickLine={false} axisLine={false} />
          <ReferenceLine y={THRESHOLD} stroke="#8a4b16" strokeDasharray="6 4" strokeWidth={1.5}
            label={{ value: "Grenze 50 % → schlecht", fill: "#8a4b16", fontSize: 12, position: "insideTopRight" }} />
          <ReferenceLine y={0} stroke="#c9d2d7" />
          <ReferenceLine y={PRED_ROW} stroke="none" label={{ value: "Prognose", position: "left", fill: "#33444c", fontSize: 12, fontWeight: 600 }} />
          <ReferenceLine y={REAL_ROW} stroke="none" label={{ value: "Reales Label", position: "left", fill: "#33444c", fontSize: 12, fontWeight: 600 }} />
          <Tooltip cursor={{ fill: "rgba(40,117,138,0.08)" }} content={({ active, payload }) => {
            const point = active && payload?.[0]?.payload as (QualityPoint & { outcome: Outcome }) | undefined;
            if (!point) return null;
            return <div className="quality-history-tooltip">
              <strong>Zyklus {point.cycle}</strong>
              <div><span>Ausschusswahrscheinlichkeit</span><b>{point.probability == null ? "–" : pct(point.probability)}</b></div>
              <div><span>Prognose</span><b style={{ color: labelColor(point.predicted) }}>{labelText(point.predicted)}</b></div>
              <div><span>Reales Label</span><b style={{ color: labelColor(point.actual) }}>{labelText(point.actual)}</b></div>
              <em style={{ color: OUTCOME[point.outcome].color }}>{OUTCOME[point.outcome].label}</em>
            </div>;
          }} />
          <Bar dataKey="bar" name="Ausschusswahrscheinlichkeit" isAnimationActive={false} radius={[3, 3, 0, 0]} maxBarSize={22}>
            {data.map((point) => <Cell key={point.cycle} fill={OUTCOME[point.outcome].color} />)}
          </Bar>
          <Scatter dataKey="predRow" isAnimationActive={false} shape={shape("predicted")} />
          <Scatter dataKey="realRow" isAnimationActive={false} shape={shape("actual")} />
        </ComposedChart>
      </ResponsiveContainer>
    </div>
    <div className="quality-history-legend">
      <span className="group">Balken:</span>
      {(["correct", "false_alarm", "missed", "unlabelled"] as Outcome[]).map((key) =>
        <span key={key}><i style={{ background: OUTCOME[key].color }} />{OUTCOME[key].label}</span>)}
      <span className="group">Streifen:</span>
      <span><i style={{ background: COLORS.good }} />gut</span>
      <span><i style={{ background: COLORS.bad }} />schlecht</span>
      <span><i style={{ background: COLORS.none }} />kein Label</span>
    </div>
    {points.length > MAX_CYCLES && <p className="quality-history-note">Gezeigt: die letzten {MAX_CYCLES} von {points.length} Zyklen im Zeitraum.</p>}
  </div>;
}
