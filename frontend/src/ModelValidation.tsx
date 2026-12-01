import { useEffect, useState } from "react";
import "./model-validation.css";

type Gate = { name: string; status: string; criterion: string; evidence: unknown };
type Metrics = {
  cycles?: number; alarm_rate?: number; conservative_ci95_high?: number;
  balanced_accuracy?: number; recall_bad?: number; specificity_good?: number;
  balanced_accuracy_recipe_bootstrap_ci95?: number[]; brier_score?: number;
};
type Evidence = {
  status: string; generated_at?: string; model_version?: string; selected_model?: string;
  development_cycles?: number; recipe_groups?: number; metrics?: Metrics; gates?: Gate[];
  limitations?: string[]; models?: { model: string; status: string; metrics: Metrics; gates: Gate[] }[];
};
type Shadow = {
  status: string; reason?: string; bad_probability?: number; decision_threshold?: number;
  predicted_quality?: number; review_required?: boolean; outside_training_range_fraction?: number;
};
const percent = (value?: number) => value == null ? "–" : `${(100 * value).toLocaleString("de-DE", { maximumFractionDigits: 1 })} %`;
const stateLabel = (status: string) => ({ PASS: "Erfüllt", FAIL: "Nicht erfüllt", NOT_ESTABLISHED: "Nachweis fehlt",
  SHADOW_ONLY: "Nur Vergleichsbetrieb", NOT_CERTIFIED: "Validierung offen", UNAVAILABLE: "Nicht verfügbar", DEMO: "Demo (synthetisch)" }[status] ?? status);

export function ModelValidation({ kind }: { kind: "quality" | "anomaly" }) {
  const [report, setReport] = useState<Evidence | null>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    const controller = new AbortController();
    fetch(kind === "quality" ? "/api/v1/quality/validation" : "/api/v1/models/anomaly/validation", { signal: controller.signal })
      .then(response => { if (!response.ok) throw new Error("Validierungsbericht nicht verfügbar."); return response.json(); })
      .then(setReport).catch(error => { if (error.name !== "AbortError") setError(error.message); });
    return () => controller.abort();
  }, [kind]);
  const gates = report?.gates ?? report?.models?.find(model => model.model?.startsWith("Support-aware"))?.gates ?? [];
  return <section className="model-validation" aria-label="Modellvalidierung">
    <header><div><h3>{kind === "quality" ? "Qualitätsmodell: Validierung und Vergleich" : "Anomalieerkennung: Verlässlichkeit"}</h3>
      <p>{kind === "quality" ? "Ganze Rezepturen bleiben zwischen Training und Prüfung getrennt." : "Fehlalarmgrenzen und unabhängige Nachweise für den Betrieb."}</p></div>
      <span className="validation-state">{report ? stateLabel(report.status) : error ? "Nicht verfügbar" : "Wird geladen…"}</span></header>
    {error && <p role="alert">{error}</p>}
    {report?.metrics && <><div className="validation-metrics">
      <div><span>Balanced Accuracy</span><strong>{percent(report.metrics.balanced_accuracy)}</strong></div>
      <div><span>Schlechte Teile erkannt</span><strong>{percent(report.metrics.recall_bad)}</strong></div>
      <div><span>Gute Teile korrekt</span><strong>{percent(report.metrics.specificity_good)}</strong></div>
      <div><span>Entwicklungsdaten</span><strong>{report.development_cycles} Zyklen</strong><small>{report.recipe_groups} Rezepturen</small></div>
    </div><p>95-%-Intervall der Balanced Accuracy (Rezeptur-Bootstrap): {report.metrics.balanced_accuracy_recipe_bootstrap_ci95?.map(value => percent(value)).join(" – ") ?? "nicht verfügbar"}.
      {' '}Diese Werte bewerten das Auswahlverfahren. Das eingefrorene Modell benötigt neue Produktionsdaten zur Bestätigung.</p></>}
    {report?.models && <div className="validation-scroll"><table><thead><tr><th>Modell</th><th>Validierungszyklen</th><th>Fehlalarmrate</th><th>95-%-Obergrenze</th><th>Status</th></tr></thead><tbody>
      {report.models.map(model => <tr key={model.model}><td>{model.model}</td><td>{model.metrics?.cycles ?? "–"}</td><td>{percent(model.metrics?.alarm_rate)}</td><td>{percent(model.metrics?.conservative_ci95_high)}</td><td>{stateLabel(model.status)}</td></tr>)}
    </tbody></table></div>}
    {gates.length > 0 && <details><summary>Abnahmekriterien: {gates.filter(gate => gate.status === "PASS").length} / {gates.length} erfüllt{kind === "anomaly" ? " (unterstützte Rezepturen)" : ""}</summary>
      <div className="validation-scroll"><table><thead><tr><th>Kriterium</th><th>Status</th><th>Nachweis</th></tr></thead><tbody>{gates.map(gate => <tr key={gate.name}>
        <td>{gate.criterion}</td><td><span className={`gate-state ${gate.status.toLowerCase()}`}>{stateLabel(gate.status)}</span></td><td>{gate.evidence == null ? "–" : typeof gate.evidence === "string" ? gate.evidence : JSON.stringify(gate.evidence)}</td>
      </tr>)}</tbody></table></div></details>}
    {report?.limitations && <details><summary>Gültigkeit und Grenzen</summary><ul>{report.limitations.map(note => <li key={note}>{note}</li>)}</ul></details>}
    {report?.generated_at && <small>Berichtsstand: {new Date(report.generated_at).toLocaleString("de-DE")}</small>}
  </section>;
}

export function QualitySupervision({ machineId, cycle }: { machineId: string; cycle?: number }) {
  const [result, setResult] = useState<Shadow | null>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    setResult(null); setError("");
    if (cycle == null) return;
    const controller = new AbortController();
    fetch(`/api/v1/machines/${encodeURIComponent(machineId)}/cycles/${cycle}/quality-supervision`, { signal: controller.signal })
      .then(response => { if (!response.ok) throw new Error("Vergleichsbewertung nicht verfügbar."); return response.json(); })
      .then(setResult).catch(error => { if (error.name !== "AbortError") setError(error.message); });
    return () => controller.abort();
  }, [machineId, cycle]);
  return <section className="model-validation" aria-label="Qualitätsüberwachung im Vergleichsbetrieb">
    <header><div><h3>Optimiertes Qualitätsmodell · Vergleichsbetrieb</h3><p>Zyklus {cycle ?? "–"} · Die bestehende Produktionsentscheidung bleibt erhalten.</p></div><span className="validation-state">Manuelle Prüfung erforderlich</span></header>
    {result?.bad_probability != null ? <><div className="validation-metrics">
      <div><span>Modellprognose</span><strong>{result.predicted_quality === 1 ? "SCHLECHT" : "GUT"}</strong></div>
      <div><span>Geschätztes Ausschussrisiko</span><strong>{percent(result.bad_probability)}</strong></div>
      <div><span>Entscheidungsgrenze</span><strong>{percent(result.decision_threshold)}</strong></div>
      <div><span>Außerhalb Trainingsbereich</span><strong>{percent(result.outside_training_range_fraction)}</strong></div>
    </div><p>{result.review_required ? "Unsichere Prognose oder ungewöhnliche Eingangsdaten: Teil prüfen und reales Label erfassen." : "Vergleichsprognose verfügbar. Mit realem Qualitätslabel bestätigen."} Die Wahrscheinlichkeitskalibrierung im Produktionsbetrieb ist noch offen.</p></>
      : <p role={error ? "alert" : undefined}>{error || result?.reason || (cycle == null ? "Kein Zyklus verfügbar." : "Vergleich wird berechnet…")}</p>}
  </section>;
}
