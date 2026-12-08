import type { OptimizeResponse } from "../services/api";

interface Props {
  result: OptimizeResponse;
  threshold: number | null;
}

function Stat({ label, value, hint, tone }: { label: string; value: string; hint?: string; tone?: "good" | "bad" }) {
  return (
    <div className={`stat ${tone ?? ""}`}>
      <span className="stat-label">{label}</span>
      <span className="stat-value">{value}</span>
      {hint && <span className="stat-hint">{hint}</span>}
    </div>
  );
}

export default function TokenStatistics({ result, threshold }: Props) {
  const r = result;
  const score = r.semantic_score;
  const pctOfOriginal = r.original_tokens ? (r.optimized_tokens / r.original_tokens) * 100 : 100;
  const scoreHint = r.accepted ? "accepted candidate" : r.best_candidate ? "closest rejected candidate" : undefined;

  return (
    <section className="card">
      <h2 className="card-title">Token statistics</h2>
      <div className="stats">
        <Stat label="Original tokens" value={r.original_tokens.toLocaleString()} />
        <Stat label="Optimized tokens" value={r.optimized_tokens.toLocaleString()} />
        {r.tokens_saved >= 0 ? (
          <>
            <Stat label="Tokens saved" value={r.tokens_saved.toLocaleString()} tone={r.tokens_saved > 0 ? "good" : undefined} />
            <Stat label="Reduction" value={`${r.reduction_percentage.toFixed(1)}%`} tone={r.reduction_percentage > 0 ? "good" : undefined} />
          </>
        ) : (
          <>
            <Stat label="Tokens added" value={`+${(-r.tokens_saved).toLocaleString()}`} hint="role guidance and detail" />
            <Stat label="Growth" value={`${(r.optimized_tokens / Math.max(r.original_tokens, 1)).toFixed(1)}×`} hint="at most 3× allowed" />
          </>
        )}
        <Stat
          label="Semantic similarity"
          value={score === null ? "—" : score.toFixed(3)}
          hint={[scoreHint, threshold !== null ? `threshold ${threshold.toFixed(2)}` : null].filter(Boolean).join(" · ")}
          tone={score === null || threshold === null ? undefined : score >= threshold ? "good" : "bad"}
        />
      </div>
      <div className="bar" aria-label={`Optimized prompt is ${pctOfOriginal.toFixed(0)}% of the original length`}>
        <div className={`bar-fill ${pctOfOriginal > 100 ? "grow" : ""}`} style={{ width: `${Math.min(100, pctOfOriginal)}%` }} />
      </div>
      <p className="muted small">
        Counted with tiktoken <code>{r.token_encoding}</code>. Exact for models that use this tokenizer; an
        estimate for other providers. Similarity is a signal, not proof of equal meaning.
      </p>
    </section>
  );
}
