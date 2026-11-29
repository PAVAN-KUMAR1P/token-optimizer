import { useEffect, useState } from "react";
import OptimizationResult from "../components/OptimizationResult";
import PromptInput from "../components/PromptInput";
import TokenStatistics from "../components/TokenStatistics";
import ValidationStatus from "../components/ValidationStatus";
import { ApiError, getHealth, optimizePrompt, type Health, type OptimizeResponse } from "../services/api";

export default function Home() {
  const [prompt, setPrompt] = useState("");
  const [result, setResult] = useState<OptimizeResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [health, setHealth] = useState<Health | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);

  // The backend only binds its port after both models are loaded, which takes a few
  // minutes on a cold start. Poll until it answers so the banner clears itself instead
  // of leaving a stale "offline" message that only a manual refresh would fix.
  useEffect(() => {
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout>;

    const poll = async () => {
      try {
        const h = await getHealth();
        if (cancelled) return;
        setHealth(h);
        setHealthError(null);
        if (h.status !== "ok") timer = setTimeout(poll, 3000);
      } catch (e: unknown) {
        if (cancelled) return;
        setHealth(null);
        setHealthError(e instanceof Error ? e.message : String(e));
        timer = setTimeout(poll, 3000);
      }
    };

    void poll();
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, []);

  async function handleOptimize() {
    if (!prompt.trim()) {
      setError("Please enter a prompt first.");
      return;
    }
    setLoading(true);
    setError(null);
    try {
      setResult(await optimizePrompt(prompt));
    } catch (e) {
      setResult(null);
      setError(e instanceof ApiError || e instanceof Error ? e.message : "Unexpected error.");
    } finally {
      setLoading(false);
    }
  }

  function handleClear() {
    setPrompt("");
    setResult(null);
    setError(null);
  }

  const ready = health?.status === "ok";

  return (
    <div className="page">
      <header className="header">
        <div>
          <h1>Token-Efficient Prompt Optimizer</h1>
          <p className="muted">Shortens prompts with a fine-tuned FLAN-T5 model and keeps a result only if every check passes.</p>
        </div>
        <div className={`health ${ready ? "ok" : "fail"}`} title={health?.errors.join("\n") || healthError || ""}>
          <span className="dot" />
          {health ? (ready ? `Backend ready · ${health.device.toUpperCase()}` : "Backend degraded") : healthError ? "Backend starting…" : "Checking backend…"}
        </div>
      </header>

      {(healthError || (health && !ready)) && (
        <div className="alert">
          {healthError
            ? "Waiting for the backend on port 8000. On a cold start it loads both models before it answers, which takes a few minutes — this clears itself. If it never does, start it with "
            : `Models not loaded: ${health?.errors.join("; ")}. Start the backend with `}
          <code>uvicorn app.main:app --port 8000</code> in the <code>backend</code> folder.
        </div>
      )}

      <PromptInput value={prompt} loading={loading} disabled={!!health && !ready}
                   onChange={setPrompt} onSubmit={handleOptimize} onClear={handleClear} />

      {error && <div className="alert" role="alert">{error}</div>}

      {result && (
        <>
          <OptimizationResult result={result} />
          <div className="grid">
            <TokenStatistics result={result} threshold={health?.semantic_threshold ?? null} />
            <ValidationStatus validation={result.validation} accepted={result.accepted} />
          </div>
        </>
      )}
    </div>
  );
}
