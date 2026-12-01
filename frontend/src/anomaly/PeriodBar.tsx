import { useEffect, useState } from "react";
import { fetchRange } from "./api";
import { formatDateTime, parseGerman } from "./common";
import type { RangeInfo } from "./types";

export interface Period {
  from: string;
  to: string;
  rolling?: number;   // mitlaufend: Länge in Stunden, Ende = jetzt (neue Zyklen erscheinen ohne Neuladen)
}

const HOUR = 3600_000;

// Aktuell abzufragender Zeitraum (bei mitlaufendem Zeitraum bis jetzt)
export function currentRange(period: Period): { from: string; to: string } {
  if (!period.rolling) return { from: period.from, to: period.to };
  const now = Date.now();
  return { from: new Date(now - period.rolling * HOUR).toISOString(), to: new Date(now).toISOString() };
}

// Voreinstellungen aus den vorhandenen Daten
function presets(range: RangeInfo | null) {
  const now = Date.now();
  const list: { label: string; from: string; to: string; rolling?: number }[] = [
    { label: "Letzte 24 Stunden", from: new Date(now - 24 * HOUR).toISOString(), to: new Date(now).toISOString(), rolling: 24 },
    { label: "Letzte 7 Tage", from: new Date(now - 7 * 24 * HOUR).toISOString(), to: new Date(now).toISOString(), rolling: 168 },
  ];
  // Alle erfassten Zyklen in einer Ansicht (ohne Trennung nach Quelle)
  const parts = [range?.live, range?.historisch].filter((x): x is NonNullable<typeof x> => !!x);
  if (parts.length) {
    const first = parts.map((x) => x.first).sort()[0];
    const last = parts.map((x) => x.last).sort().slice(-1)[0];
    const cycles = parts.reduce((n, x) => n + x.cycles, 0);
    list.push({ label: `Erfasste Zyklen (${cycles})`, from: first, to: last });
  }
  return list;
}

export function PeriodBar({ period, onPeriod }: { period: Period | null; onPeriod: (p: Period) => void }) {
  const [range, setRange] = useState<RangeInfo | null>(null);
  const [from, setFrom] = useState("");
  const [to, setTo] = useState("");
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetchRange().then((r) => {
      setRange(r);
      if (!period) {
        const recentLive = r.live && Date.now() - new Date(r.live.last).getTime() < 24 * HOUR;
        const list = presets(r);
        const p = recentLive ? list[0] : list.find((x) => x.label.startsWith("Erfasste")) ?? list[0];
        onPeriod({ from: p.from, to: p.to, rolling: p.rolling });
      }
    }).catch((e) => setError(`Zeitraum nicht verfügbar: ${e.message ?? e}`));
  }, []);

  useEffect(() => {
    if (!period) return;
    const show = () => {
      const r = currentRange(period);
      setFrom(formatDateTime(r.from));
      setTo(formatDateTime(r.to));
    };
    show();
    if (!period.rolling) return;
    const timer = window.setInterval(show, 60_000);     // mitlaufend: Anzeige jede Minute nachführen
    return () => window.clearInterval(timer);
  }, [period?.from, period?.to, period?.rolling]);

  const apply = () => {
    const a = parseGerman(from);
    const b = parseGerman(to);
    if (!a || !b) return setError("Bitte Datum als TT.MM.JJJJ HH:MM eingeben.");
    if (a >= b) return setError("„von“ muss vor „bis“ liegen.");
    setError(null);
    // „bis“ einschließlich der angegebenen Minute
    onPeriod({ from: a.toISOString(), to: new Date(b.getTime() + 59_999).toISOString() });
  };

  return (
    <section className="card period">
      <div className="presets">
        <span className="label">Zeitraum</span>
        {presets(range).map((p) => (
          <button key={p.label} onClick={() => onPeriod({ from: p.from, to: p.to, rolling: p.rolling })}>{p.label}</button>
        ))}
      </div>
      <form className="free-range" onSubmit={(e) => { e.preventDefault(); apply(); }}>
        <label>von <input value={from} onChange={(e) => setFrom(e.target.value)} placeholder="TT.MM.JJJJ HH:MM" size={16} /></label>
        <label>bis <input value={to} onChange={(e) => setTo(e.target.value)} placeholder="TT.MM.JJJJ HH:MM" size={16} /></label>
        <button type="submit">Anwenden</button>
      </form>
      {period?.rolling && <span className="label">mitlaufend – neue Zyklen erscheinen automatisch</span>}
      {error && <div className="error inline">{error}</div>}
    </section>
  );
}
