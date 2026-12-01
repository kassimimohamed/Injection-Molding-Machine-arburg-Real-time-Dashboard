import { useEffect, useState } from "react";
import { Area, CartesianGrid, ComposedChart, Legend, Line, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

import type { QualityCurveProfile } from "./types";

// Verlauf des schlechten Zyklus gegen Median und 10-90-%-Band der guten Referenzzyklen
export function QualityCurveComparison({ curves, preferred }: { curves: QualityCurveProfile[]; preferred?: string }) {
  const initial = curves.find((curve) => curve.label === preferred)?.field ?? curves[0]?.field ?? "";
  const [field, setField] = useState(initial);
  useEffect(() => setField(initial), [initial]);
  const curve = curves.find((item) => item.field === field) ?? curves[0];
  if (!curve) return null;
  return <div className="quality-curve-compare">
    <div className="quality-curve-tabs" role="tablist">{curves.map((item) => <button key={item.field} type="button" role="tab"
      aria-selected={item.field === curve.field} className={item.field === curve.field ? "active" : ""} onClick={() => setField(item.field)}>{item.label}</button>)}</div>
    <div className="quality-chart"><ResponsiveContainer width="100%" height="100%">
      <ComposedChart data={curve.points} margin={{ top: 12, right: 24, bottom: 12, left: 12 }}>
        <CartesianGrid strokeDasharray="3 3" />
        <XAxis dataKey="t" type="number" domain={["dataMin", "dataMax"]} unit=" s" />
        <YAxis unit={` ${curve.unit}`} width={90} />
        <Tooltip formatter={(value) => Array.isArray(value)
          ? value.map((v) => Number(v).toLocaleString("de-DE", { maximumFractionDigits: 2 })).join(" – ")
          : Number(value).toLocaleString("de-DE", { maximumFractionDigits: 2 })} labelFormatter={(t) => `${t} s`} />
        <Legend />
        <Area dataKey="band" name="Gute Referenzen (10–90 %)" stroke="none" fill="#28758a" fillOpacity={0.18} isAnimationActive={false} />
        <Line dataKey="median" name="Median gute Referenzen" stroke="#28758a" strokeDasharray="5 4" dot={false} isAnimationActive={false} />
        <Line dataKey="cycle" name="Schlechter Zyklus" stroke="#c0392b" strokeWidth={2} dot={false} isAnimationActive={false} />
      </ComposedChart>
    </ResponsiveContainer></div>
  </div>;
}
