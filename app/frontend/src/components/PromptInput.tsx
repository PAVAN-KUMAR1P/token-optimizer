import type { FormEvent, KeyboardEvent } from "react";
import { MODES, ROLES, type Mode, type Role } from "../services/api";

interface Props {
  value: string;
  mode: Mode;
  role: Role;
  loading: boolean;
  disabled: boolean;
  availableModes: Mode[] | null;      // null = unknown yet (backend not answering)
  onChange: (value: string) => void;
  onModeChange: (mode: Mode) => void;
  onRoleChange: (role: Role) => void;
  onSubmit: () => void;
  onClear: () => void;
}

export default function PromptInput(p: Props) {
  const empty = p.value.trim().length === 0;
  const modeOk = !p.availableModes || p.availableModes.includes(p.mode);

  function handleSubmit(e: FormEvent) {
    e.preventDefault();
    if (!empty && !p.loading && modeOk) p.onSubmit();
  }

  function handleKey(e: KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) handleSubmit(e);
  }

  return (
    <form className="card input-card" onSubmit={handleSubmit}>
      <div className="controls">
        <div className="control">
          <span className="card-title">Mode</span>
          <div className="segmented" role="radiogroup" aria-label="Optimization mode">
            {MODES.map((m) => {
              const unavailable = !!p.availableModes && !p.availableModes.includes(m.id);
              return (
                <button key={m.id} type="button" role="radio" aria-checked={p.mode === m.id}
                        className={`segment ${p.mode === m.id ? "active" : ""}`}
                        disabled={p.loading || unavailable}
                        title={unavailable ? "This mode's model is not available on the backend" : m.hint}
                        onClick={() => p.onModeChange(m.id)}>
                  <span className="segment-label"><span aria-hidden>{m.icon}</span> {m.label}</span>
                  <span className="segment-hint">{m.hint}</span>
                </button>
              );
            })}
          </div>
        </div>
        <div className="control role-control">
          <label htmlFor="role" className="card-title">Role</label>
          <select id="role" value={p.role} disabled={p.loading} onChange={(e) => p.onRoleChange(e.target.value as Role)}>
            {ROLES.map((r) => <option key={r.id} value={r.id}>{r.label}</option>)}
          </select>
        </div>
      </div>

      <label htmlFor="prompt" className="card-title">Your prompt</label>
      <textarea
        id="prompt"
        value={p.value}
        onChange={(e) => p.onChange(e.target.value)}
        onKeyDown={handleKey}
        placeholder="Paste a prompt here, e.g. “Explain binary search in Python. Give me a detailed step-by-step explanation with an example. Do not use recursion.”"
        rows={7}
        disabled={p.loading}
      />
      <div className="input-footer">
        <span className="muted small">{p.value.length.toLocaleString()} characters · Ctrl+Enter to run</span>
        <div className="actions">
          <button type="button" className="btn secondary" onClick={p.onClear} disabled={p.loading || p.value.length === 0}>
            Clear
          </button>
          <button type="submit" className="btn primary" disabled={empty || p.loading || p.disabled || !modeOk}>
            {p.loading
              ? <><span className="spinner" aria-hidden /> {p.mode === "performance" ? "Enhancing…" : "Optimizing…"}</>
              : p.mode === "performance" ? "Enhance prompt" : "Optimize prompt"}
          </button>
        </div>
      </div>
    </form>
  );
}
