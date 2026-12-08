import type { Validation } from "../services/api";

const LABELS: Record<string, string> = {
  intent_preservation: "Intent",
  requirement_preservation: "Requirements",
  constraint_preservation: "Constraints",
  technical_term_preservation: "Technical terms",
  number_preservation: "Numbers",
  negative_instruction_preservation: "Negative instructions",
  output_format_preservation: "Output format",
  tone_and_style_preservation: "Tone and style",
  missing_information_detection: "Missing information",
};

interface Props {
  validation: Validation | null;
  accepted: boolean;
}

export default function ValidationStatus({ validation, accepted }: Props) {
  if (!validation) {
    return (
      <section className="card">
        <h2 className="card-title">Validation</h2>
        <p className="muted">No candidate was validated for this prompt.</p>
      </section>
    );
  }

  const summary = [
    ["Intent preserved", validation.intent_preserved],
    ["Constraints preserved", validation.constraints_preserved],
    ["Requirements preserved", validation.requirements_preserved],
  ] as const;

  return (
    <section className="card">
      <h2 className="card-title">
        Validation {accepted ? "of the accepted prompt" : "of the closest rejected candidate"}
      </h2>
      <div className="pills">
        {summary.map(([label, ok]) => (
          <span key={label} className={`pill ${ok ? "ok" : "fail"}`}>{ok ? "✓" : "✗"} {label}</span>
        ))}
      </div>
      <ul className="checks">
        {validation.checks.map((c) => (
          <li key={c.name} className={c.passed ? "ok" : "fail"}>
            <span className="check-icon" aria-label={c.passed ? "passed" : "failed"}>{c.passed ? "✓" : "✗"}</span>
            <div>
              <strong>{LABELS[c.name] ?? c.name}</strong>
              <span className="muted"> — {c.description}</span>
              {!c.passed && c.name !== "missing_information_detection" && c.details.length > 0 && (
                <ul className="details">{c.details.map((d) => <li key={d}>{d}</li>)}</ul>
              )}
            </div>
          </li>
        ))}
      </ul>
    </section>
  );
}
