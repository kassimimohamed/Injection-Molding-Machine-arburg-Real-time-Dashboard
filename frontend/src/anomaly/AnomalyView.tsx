import { useState } from "react";
import { DiagnosisTab } from "./DiagnosisTab";
import { PeriodBar, type Period } from "./PeriodBar";
import { StateTab } from "./StateTab";
import "./anomaly.css";

// Ansichten der Anomalieerkennung: „Maschinenzustand“ und „Diagnose“.
// Zeitraum und gewählter Zyklus bleiben beim Wechsel zwischen beiden Reitern erhalten.
const shared: { period: Period | null; cycle: string | null } = { period: null, cycle: null };

export function AnomalyView({ view, onOpenDiagnosis }: { view: "state" | "diagnosis"; onOpenDiagnosis: () => void }) {
  const [period, setPeriodState] = useState<Period | null>(shared.period);
  const [cycle, setCycleState] = useState<string | null>(shared.cycle);
  const setPeriod = (p: Period) => { shared.period = p; setPeriodState(p); };
  const setCycle = (id: string) => { shared.cycle = id; setCycleState(id); };

  return (
    <div className="anomaly-view stack">
      <PeriodBar period={period} onPeriod={setPeriod} />
      {view === "state" ? (
        <StateTab period={period} selected={cycle} onSelect={setCycle}
                  onDiagnose={(id) => { setCycle(id); onOpenDiagnosis(); window.scrollTo(0, 0); }} />
      ) : (
        <DiagnosisTab period={period} cycleId={cycle} onCycle={setCycle} />
      )}
    </div>
  );
}
