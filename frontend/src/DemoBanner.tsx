import { useEffect, useState } from "react";

// Hinweis im Demobetrieb: alle angezeigten Daten sind synthetisch (Simulator statt Maschine)
type Mode = { demo: boolean; demo_login: { username: string } | null };

export function useMode(): Mode | null {
  const [mode, setMode] = useState<Mode | null>(null);
  useEffect(() => {
    fetch("/api/mode").then((r) => (r.ok ? r.json() : null)).then(setMode).catch(() => setMode(null));
  }, []);
  return mode;
}

export function DemoBanner() {
  const mode = useMode();
  if (!mode?.demo) return null;
  return (
    <div className="demo-banner" role="note">
      <strong>Demo – synthetische Daten.</strong> Alle Zyklen, Kurven, Kennzahlen und Meldungen stammen von einer
      simulierten Maschine. Anomalieerkennung und Qualitätsprognose nutzen auf diesen Daten trainierte Demomodelle. Es werden keine
      realen Maschinendaten gezeigt.
    </div>
  );
}

export function DemoLoginHint() {
  const mode = useMode();
  if (!mode?.demo) return null;
  return (
    <div className="demo-banner login">
      <strong>Demo – synthetische Daten.</strong> Anmeldung mit Benutzer „{mode.demo_login?.username ?? "admin"}“ und dem
      Passwort aus <code>.env.demo</code>.
    </div>
  );
}

// Produktqualität im Demobetrieb: Qualitätsmodell und Validierungskennzahlen stammen aus der Entwicklung
export function DemoQualityNote() {
  const mode = useMode();
  if (!mode?.demo) return null;
  return (
    <div className="demo-banner login">
      <strong>Hinweis zur Demo:</strong> Das Qualitätsmodell ist auf synthetischen Zyklen trainiert. Die „echten“ Labels
      sind simulierte Prüfergebnisse nach einer festen Regel der Demo (z. B. zu schwacher Nachdruck → schlecht). Die
      Kennzahlen zeigen nur, dass der Ablauf funktioniert, nicht die Güte an einer realen Maschine.
    </div>
  );
}
