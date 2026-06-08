// FnolPanel.jsx — live view of the structured claim as it fills in, plus the
// flow-step tracker and a raw JSON inspector.
import { useState } from "react";

const STEPS = [
  ["greeting", "Greeting"],
  ["consent", "Consent"],
  ["safety", "Safety"],
  ["identity", "Identity"],
  ["intake", "Intake"],
  ["confirm", "Confirm"],
  ["submitted", "Filed"],
];

function filled(v) {
  if (v === null || v === undefined || v === "") return false;
  if (Array.isArray(v)) return v.length > 0;
  if (typeof v === "object") return Object.values(v).some(filled);
  return true;
}

function Field({ label, value }) {
  const ok = filled(value);
  let display = "—";
  if (ok) {
    if (typeof value === "object") display = JSON.stringify(value);
    else display = String(value);
  }
  return (
    <div className={`field ${ok ? "field--set" : ""}`}>
      <span className="field__dot" aria-hidden>{ok ? "✓" : "○"}</span>
      <span className="field__label">{label}</span>
      <span className="field__value" title={display}>{display}</span>
    </div>
  );
}

export default function FnolPanel({ fnol, step }) {
  const [showJson, setShowJson] = useState(false);
  const f = fnol || {};
  const activeIdx = STEPS.findIndex(([k]) => k === step);

  return (
    <aside className="panel">
      <div className="panel__head">
        <h2>Claim intake</h2>
        {f.claim_id && <span className="badge badge--filed">{f.claim_id}</span>}
      </div>

      <ol className="steps">
        {STEPS.map(([key, label], i) => (
          <li
            key={key}
            className={
              "steps__item " +
              (i < activeIdx ? "is-done " : "") +
              (i === activeIdx ? "is-active" : "")
            }
          >
            <span className="steps__num">{i + 1}</span>
            <span>{label}</span>
          </li>
        ))}
      </ol>

      <div className="fields">
        <Field label="Policy #" value={f.policy_number} />
        <Field label="Caller" value={f.caller_name} />
        <Field label="Consent to record" value={f.consent_to_record} />
        <Field label="Incident" value={f.incident_summary} />
        <Field label="Time" value={f.incident_time} />
        <Field label="Location" value={f.location?.normalized || f.location?.raw} />
        <Field label="Coords" value={f.location?.lat ? `${f.location.lat}, ${f.location.lng}` : null} />
        <Field label="Vehicles" value={f.vehicles} />
        <Field label="Third parties" value={f.third_parties} />
        <Field label="Injuries reported" value={f.injuries_reported} />
        <Field label="Police involved" value={f.police_involved} />
        <Field label="Witnesses" value={f.witnesses} />
      </div>

      <button className="linkbtn" onClick={() => setShowJson((s) => !s)}>
        {showJson ? "Hide" : "Show"} raw FNOL JSON
      </button>
      {showJson && (
        <pre className="json">{JSON.stringify(fnol || {}, null, 2)}</pre>
      )}
    </aside>
  );
}
