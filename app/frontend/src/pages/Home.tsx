import { useEffect, useState } from "react";
import OptimizationResult from "../components/OptimizationResult";
import PromptInput from "../components/PromptInput";
import TokenStatistics from "../components/TokenStatistics";
import ValidationStatus from "../components/ValidationStatus";
import { ApiError, getHealth, MODES, optimizePrompt, type Health, type Mode, type OptimizeResponse, type Role } from "../services/api";

function stored<T extends string>(key: string, fallback: T): T {
  try {
    return (localStorage.getItem(key) as T | null) ?? fallback;
  } catch {
    return fallback;
  }
}

export default function Home() {
  const [prompt, setPrompt] = useState("");
  const [mode, setMode] = useState<Mode>(() => stored<Mode>("tepo.mode", "balanced"));
  const [role, setRole] = useState<Role>(() => stored<Role>("tepo.role", "auto"));
  const [result, setResult] = useState<OptimizeResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [health, setHealth] = useState<Health | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);

  useEffect(() => {
    try {
      localStorage.setItem("tepo.mode", mode);
      localStorage.setItem("tepo.role", role);
    } catch {
      /* private mode: settings are just not remembered */
    }
  }, [mode, role]);

  // The backend only binds its port after its models are loaded, which takes a few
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
      setResult(await optimizePrompt(prompt, mode, role));
    } catch (e) {
      setResult(null);
      setError(e instanceof ApiError || e instanceof Error ? e.message : "Unexpected error.");
    } finally {
      setLoading(false);
      if (mode === "performance") getHealth().then(setHealth).catch(() => undefined);   // enhance model now loaded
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
          <p className="muted">Shorten a prompt or enhance it for your role. A result is used only if every meaning check passes.</p>
        </div>
        <div className={`health ${ready ? "ok" : "fail"}`} title={health?.errors.join("\n") || healthError || ""}>
          <span className="dot" />
          {health
            ? ready
              ? `Ready · ${health.device.toUpperCase()}${health.classifier_loaded ? ` · role classifier v${health.classifier_version}` : ""}`
              : "Backend degraded"
            : healthError ? "Backend starting…" : "Checking backend…"}
        </div>
      </header>

      {(healthError || (health && !ready)) && (
        <div className="alert">
          {healthError
            ? "Waiting for the backend on port 8000. On a cold start it loads its models before it answers, which takes a minute or two — this clears itself. If it never does, start it with "
            : `Models not loaded: ${health?.errors.join("; ")}. Start the backend with `}
          <code>uvicorn app.main:app --port 8000</code> in the <code>backend</code> folder.
        </div>
      )}
      {health && ready && !health.classifier_loaded && role === "auto" && (
        <div className="alert">The role classifier is not loaded, so Auto-detect uses the “general” role.</div>
      )}

      <PromptInput value={prompt} mode={mode} role={role} loading={loading} disabled={!!health && !ready}
                   availableModes={health ? health.modes : null}
                   onChange={setPrompt} onModeChange={setMode} onRoleChange={setRole}
                   onSubmit={handleOptimize} onClear={handleClear} />
      {loading && mode === "performance" && health && !health.enhance_loaded && (
        <p className="muted small">The first Performance request loads the enhance model; this can take up to a minute.</p>
      )}

      {error && <div className="alert" role="alert">{error}</div>}

      {result && (
        <>
          <OptimizationResult result={result} />
          <div className="grid">
            <TokenStatistics result={result} threshold={MODES.find((m) => m.id === result.mode)?.similarity ?? null} />
            <ValidationStatus validation={result.validation} accepted={result.accepted} />
          </div>
        </>
      )}
    </div>
  );
}
