import { useState } from "react";
import type { OptimizeResponse } from "../services/api";

const SOURCE_LABEL: Record<string, string> = {
  model: "FLAN-T5 model",
  rule_based_cleanup: "rule-based cleanup",
  original: "original prompt",
};

async function copyText(text: string): Promise<boolean> {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    // Fallback for browsers that block the async clipboard API
    const ta = document.createElement("textarea");
    ta.value = text;
    document.body.appendChild(ta);
    ta.select();
    const ok = document.execCommand("copy");
    ta.remove();
    return ok;
  }
}

export default function OptimizationResult({ result }: { result: OptimizeResponse }) {
  const [copied, setCopied] = useState<"idle" | "ok" | "fail">("idle");
  const r = result;

  async function handleCopy() {
    setCopied((await copyText(r.optimized_prompt)) ? "ok" : "fail");
    setTimeout(() => setCopied("idle"), 2000);
  }

  return (
    <section className={`card result ${r.accepted ? "accepted" : "rejected"}`}>
      <div className="status-banner" role="status">
        <span className="status-badge">{r.accepted ? "Accepted" : "Not accepted — original kept"}</span>
        <span>{r.reason}</span>
      </div>

      <div className="compare">
        <div>
          <h3>Original prompt</h3>
          <p className="prompt-text">{r.original_prompt}</p>
        </div>
        <div>
          <h3>
            {r.accepted ? "Optimized prompt" : "Returned prompt (original)"}
            <span className="source">
              via {SOURCE_LABEL[r.source]}{r.source === "model" && r.best_candidate?.model ? ` ${r.best_candidate.model}` : ""}
            </span>
          </h3>
          <p className="prompt-text highlight">{r.optimized_prompt}</p>
          {(r.model_outputs?.length ?? 0) > 1 && (
            <p className="muted small">
              <strong>{r.winner ? `Winner: Model ${r.winner}` : "No model produced an output"}</strong>
              {r.model_outputs.map((m) =>
                ` · Model ${m.model}: ${m.quality_score === null ? m.error ?? "no output" : `score ${m.quality_score.toFixed(1)}`}`)}
            </p>
          )}
          <button className="btn primary small" onClick={handleCopy}>
            {copied === "ok" ? "Copied ✓" : copied === "fail" ? "Copy failed" : "Copy prompt"}
          </button>
        </div>
      </div>

      {!r.accepted && r.best_candidate && (
        <div className="rejected-suggestion">
          <h3>Closest suggestion (rejected, {SOURCE_LABEL[r.best_candidate.source]})</h3>
          <p className="prompt-text">{r.best_candidate.text}</p>
          <p className="muted small">Why it was not used:</p>
          <ul className="details">{r.rejection_reasons.map((x) => <li key={x}>{x}</li>)}</ul>
        </div>
      )}

      {r.candidates.length > 0 && (
        <details className="candidates">
          <summary>All {r.candidates.length} candidates evaluated</summary>
          <table>
            <thead>
              <tr><th>Candidate</th><th>Source</th><th>Saved</th><th>Similarity</th><th>Result</th></tr>
            </thead>
            <tbody>
              {r.candidates.map((c, i) => (
                <tr key={i}>
                  <td>{c.text}</td>
                  <td>{SOURCE_LABEL[c.source]}{c.model ? ` ${c.model}` : ""}</td>
                  <td className="num">{c.tokens_saved} ({c.reduction_percentage.toFixed(1)}%)</td>
                  <td className="num">{c.semantic_score?.toFixed(3) ?? "—"}</td>
                  <td>{c.accepted ? <span className="ok">accepted</span> : <span className="fail" title={c.reasons.join("\n")}>rejected: {c.reasons[0]}</span>}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </details>
      )}

      {r.notes.length > 0 && (
        <ul className="notes muted small">{r.notes.map((n) => <li key={n}>{n}</li>)}</ul>
      )}
      {r.timings_ms.total !== undefined && (
        <p className="muted small">Processed in {(r.timings_ms.total / 1000).toFixed(2)} s
          {r.timings_ms.generation !== undefined && ` (model ${(r.timings_ms.generation / 1000).toFixed(2)} s)`}.</p>
      )}
    </section>
  );
}
