import { useEffect, useMemo, useState } from "react";
import { AlertTriangle, CheckCircle2, ClipboardCheck, PackageCheck } from "lucide-react";

import { fetchQualityDiagnosis, saveManualQualityLabel } from "./api";
import type { Cycle, Overview, QualityDiagnosis } from "./types";
import { ModelValidation, QualitySupervision } from "./ModelValidation";
import { DemoQualityNote, useMode } from "./DemoBanner";
import { QualityCurveComparison } from "./QualityCurveComparison";
import { QualityHistoryChart, type QualityPoint } from "./QualityHistoryChart";

const storedQuality = (cycle: Cycle) => cycle.actual_quality_label ?? cycle.predicted_quality;
const probability = (value: number | null | undefined) => value == null ? "N/A" : `${((value <= 1 ? value * 100 : value)).toLocaleString("de-DE", { maximumFractionDigits: 1 })} %`;
const dateTime = (value: string | null | undefined) => value ? new Date(value).toLocaleString("de-DE") : "--";

export function ProductQualityTab({ data }: { data: Overview }) {
  const [range, setRange] = useState("all");
  const [from, setFrom] = useState("");
  const [to, setTo] = useState("");
  const [manualLabels, setManualLabels] = useState<Record<number, 0 | 1>>({});
  const [savingCycle, setSavingCycle] = useState<number | null>(null);
  const [labelError, setLabelError] = useState("");
  const demo = useMode()?.demo === true;           // Demo: kein Vergleichsmodell (nur mit Daten der realen Maschine)
  const displayedQuality = (cycle: Cycle) => manualLabels[cycle.machine_cycle] ?? storedQuality(cycle);

  const evaluated = useMemo(() => {
    const now = Date.now();
    const cutoff = range === "24h" ? now - 86400000 : range === "7d" ? now - 7 * 86400000 : range === "30d" ? now - 30 * 86400000 : null;
    return data.cycles.filter((cycle) => {
      if (storedQuality(cycle) == null && manualLabels[cycle.machine_cycle] == null) return false;
      const timestamp = new Date(cycle.cycle_start).getTime();
      if (range === "custom") return timestamp >= (from ? new Date(from).getTime() : -Infinity) && timestamp <= (to ? new Date(to).getTime() : Infinity);
      return cutoff == null || timestamp >= cutoff;
    });
  }, [data.cycles, range, from, to, manualLabels]);

  const latest = evaluated.at(-1) ?? null;
  const good = evaluated.filter((cycle) => displayedQuality(cycle) === 0).length;
  const bad = evaluated.filter((cycle) => displayedQuality(cycle) === 1).length;
  const latestValue = latest ? displayedQuality(latest) : null;
  const latestLabel = latestValue == null ? "NICHT BEWERTET" : latestValue === 0 ? "GUT" : "SCHLECHT";
  const latestBad = [...evaluated].reverse().find((cycle) => displayedQuality(cycle) === 1) ?? null;
  const chartData: QualityPoint[] = evaluated.map((cycle) => {
    const actual = manualLabels[cycle.machine_cycle] ?? cycle.actual_quality_label;
    return {
      cycle: cycle.machine_cycle,
      probability: cycle.quality_probability == null ? null : cycle.quality_probability * 100,
      predicted: cycle.predicted_quality == null ? null : cycle.predicted_quality === 1 ? 1 : 0,
      actual: actual == null ? null : actual === 1 ? 1 : 0,
    };
  });
  const [diagnosis, setDiagnosis] = useState<QualityDiagnosis | null>(null);
  const [diagnosisLoading, setDiagnosisLoading] = useState(false);

  useEffect(() => {
    let active = true;
    if (!latestBad) { setDiagnosis(null); return; }
    setDiagnosisLoading(true);
    fetchQualityDiagnosis(data.machine.machine_id, latestBad.machine_cycle)
      .then((result) => { if (active) setDiagnosis(result); })
      .catch(() => { if (active) setDiagnosis(null); })
      .finally(() => { if (active) setDiagnosisLoading(false); });
    return () => { active = false; };
  }, [data.machine.machine_id, latestBad?.machine_cycle]);

  const saveLabel = async (cycle: Cycle, label: 0 | 1) => {
    setSavingCycle(cycle.machine_cycle); setLabelError("");
    try {
      await saveManualQualityLabel(data.machine.machine_id, cycle.machine_cycle, label);
      setManualLabels((current) => ({ ...current, [cycle.machine_cycle]: label }));
    } catch (error) {
      setLabelError(error instanceof Error ? error.message : "Qualitätslabel konnte nicht gespeichert werden.");
    } finally { setSavingCycle(null); }
  };

  return <div className="quality-page">
    <DemoQualityNote />
    <ModelValidation kind="quality" />
    {!demo && <QualitySupervision machineId={data.machine.machine_id} cycle={latest?.machine_cycle} />}
    <header className="quality-header"><div><span>Produktüberwachung</span><h2>Produktqualität</h2><p>Reale Qualitätslabels und automatische Bewertung abgeschlossener Zyklen</p></div><div className="quality-model-state installed"><CheckCircle2 size={20} /><div><span>Modellstatus</span><strong>BEREIT</strong></div></div></header>
    <section className="quality-panel quality-filter"><header><div><h3>Zeitraum</h3><p>Alle Anzeigen folgen dieser Auswahl.</p></div></header><div className="quality-filter-controls"><label>Auswahl<select value={range} onChange={(event) => setRange(event.target.value)}><option value="all">Alle Daten</option><option value="24h">Letzte 24 Stunden</option><option value="7d">Letzte 7 Tage</option><option value="30d">Letzte 30 Tage</option><option value="custom">Benutzerdefiniert</option></select></label>{range === "custom" && <><label>Von<input type="datetime-local" value={from} onChange={(event) => setFrom(event.target.value)} /></label><label>Bis<input type="datetime-local" value={to} onChange={(event) => setTo(event.target.value)} /></label></>}</div></section>
    <section className="quality-latest"><div className={`quality-verdict ${latestLabel.toLowerCase()}`}><PackageCheck size={28} /><div><span>Letzter Zyklus</span><strong>{latestLabel}</strong><small>{latest ? `Zyklus ${latest.machine_cycle} · ${dateTime(latest.cycle_start)}` : "Kein Zyklus verfügbar"}</small></div></div><div><span>Ausschusswahrscheinlichkeit</span><strong>{probability(latest?.quality_probability)}</strong></div><div><span>Ergebnisquelle</span><strong>{latest?.actual_quality_label != null || (latest && manualLabels[latest.machine_cycle] != null) ? "REALES LABEL" : "MODELL"}</strong></div><div><span>Bewertete Zyklen</span><strong>{evaluated.length}</strong></div></section>
    <section className="quality-summary"><article><CheckCircle2 size={20} /><span>Gut</span><strong>{good}</strong><small>{evaluated.length ? probability(good / evaluated.length) : "N/A"}</small></article><article><AlertTriangle size={20} /><span>Schlecht</span><strong>{bad}</strong><small>{evaluated.length ? probability(bad / evaluated.length) : "N/A"}</small></article><article><ClipboardCheck size={20} /><span>Gesamt</span><strong>{evaluated.length}</strong><small>Reales Label oder Prognose</small></article></section>

    <section className="quality-panel"><header><div><h3>Qualitätsverlauf: Prognose und reales Label</h3><p>Balkenhöhe = vom Modell geschätzte Ausschusswahrscheinlichkeit; Balkenfarbe = Vergleich mit dem realen Prüfergebnis.</p></div></header>{!chartData.length ? <div className="quality-empty">Keine Bewertung im gewählten Zeitraum.</div> : <QualityHistoryChart points={chartData} />}</section>

    <section className="quality-panel"><header><div><h3>Zyklen bewerten</h3><p>Manuelle Labels werden dauerhaft gespeichert; die Modellprognose bleibt separat erhalten.</p></div></header>{labelError && <div className="quality-label-error">{labelError}</div>}<div className="table-scroll"><table className="quality-table"><thead><tr><th>Zyklus</th><th>Zeitpunkt</th><th>Reales Label</th><th>Manuell bestätigen</th><th>Modellprognose</th><th>Ausschussrisiko</th></tr></thead><tbody>{evaluated.slice(-30).reverse().map((cycle) => { const actual = manualLabels[cycle.machine_cycle] ?? cycle.actual_quality_label; return <tr key={`${cycle.machine_cycle}-${cycle.cycle_start}`}><td>{cycle.machine_cycle}</td><td>{dateTime(cycle.cycle_start)}</td><td>{actual == null ? "--" : <span className={`quality-badge ${actual === 0 ? "gut" : "schlecht"}`}>{actual === 0 ? "GUT" : "SCHLECHT"}</span>}</td><td><div className="quality-label-actions"><button disabled={savingCycle === cycle.machine_cycle} className="good" onClick={() => saveLabel(cycle, 0)}>GUT</button><button disabled={savingCycle === cycle.machine_cycle} className="bad" onClick={() => saveLabel(cycle, 1)}>SCHLECHT</button></div></td><td>{cycle.predicted_quality == null ? "--" : <span className={`quality-badge ${cycle.predicted_quality === 0 ? "gut" : "schlecht"}`}>{cycle.predicted_quality === 0 ? "GUT" : "SCHLECHT"}</span>}</td><td>{probability(cycle.quality_probability)}</td></tr>; })}</tbody></table></div></section>

    <section className="quality-panel quality-diagnosis"><header><div><h3>Diagnose des letzten schlechten Zyklus</h3><p>Vergleich mit gemessen guten Referenzzyklen</p></div></header>{diagnosisLoading ? <div className="quality-empty">Vergleich wird geladen …</div> : !latestBad ? <div className="quality-empty">Kein schlechter Zyklus im gewählten Zeitraum.</div> : diagnosis?.status !== "COMPARISON_AVAILABLE" ? <div className="quality-empty">Keine belastbaren Vergleichsdaten verfügbar.</div> : <><div className={`quality-diagnosis-note ${diagnosis.reference_scope !== "exact_recipe" ? "cross-recipe" : ""}`}>Zyklus {diagnosis.machine_cycle} · {diagnosis.reference_count} gute Referenzzyklen · {diagnosis.reference_scope === "exact_recipe" ? "gleiche Rezeptur" : diagnosis.reference_scope === "same_melt_temperature" ? "gleiche Schmelzetemperatur" : "rezepturübergreifend"}. {diagnosis.interpretation_limit}{latestBad && <> Reales Label: <strong>{latestBad.actual_quality_label == null ? "nicht erfasst" : latestBad.actual_quality_label === 1 ? "schlecht" : "gut"}</strong> · Modellprognose: <strong>{latestBad.predicted_quality == null ? "–" : latestBad.predicted_quality === 1 ? "schlecht" : "gut"}</strong> ({probability(latestBad.quality_probability)}).</>}</div>{diagnosis.curves && diagnosis.curves.length > 0 && <QualityCurveComparison curves={diagnosis.curves} preferred={diagnosis.deviations[0]?.parameter} />}<div className="quality-deviation-grid">{diagnosis.deviations.map((item, index) => <article key={`${item.parameter}-${item.behavior}`}><span className="quality-rank">{index + 1}</span><div><strong>{item.parameter}: {item.behavior}</strong><small>{item.deviation_direction} als gute Referenzen</small></div><dl><div><dt>Zykluswert</dt><dd>{item.actual_value.toLocaleString("de-DE", { maximumFractionDigits: 2 })} {item.unit}</dd></div><div><dt>Referenzmedian</dt><dd>{item.reference_median.toLocaleString("de-DE", { maximumFractionDigits: 2 })} {item.unit}</dd></div></dl><p>{item.recommended_adjustment}</p></article>)}</div></>}</section>
  </div>;
}
