import type { FormEvent, KeyboardEvent } from "react";

interface Props {
  value: string;
  loading: boolean;
  disabled: boolean;
  onChange: (value: string) => void;
  onSubmit: () => void;
  onClear: () => void;
}

export default function PromptInput({ value, loading, disabled, onChange, onSubmit, onClear }: Props) {
  const empty = value.trim().length === 0;

  function handleSubmit(e: FormEvent) {
    e.preventDefault();
    if (!empty && !loading) onSubmit();
  }

  function handleKey(e: KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) handleSubmit(e);
  }

  return (
    <form className="card input-card" onSubmit={handleSubmit}>
      <label htmlFor="prompt" className="card-title">Original prompt</label>
      <textarea
        id="prompt"
        value={value}
        onChange={(e) => onChange(e.target.value)}
        onKeyDown={handleKey}
        placeholder="Paste a long prompt here, e.g. “Explain binary search in Python. Give me a detailed step-by-step explanation with an example. Do not use recursion.”"
        rows={8}
        disabled={loading}
      />
      <div className="input-footer">
        <span className="muted">{value.length.toLocaleString()} characters · Ctrl+Enter to optimize</span>
        <div className="actions">
          <button type="button" className="btn secondary" onClick={onClear} disabled={loading || value.length === 0}>
            Clear
          </button>
          <button type="submit" className="btn primary" disabled={empty || loading || disabled}>
            {loading ? <><span className="spinner" aria-hidden /> Optimizing…</> : "Optimize Prompt"}
          </button>
        </div>
      </div>
    </form>
  );
}
