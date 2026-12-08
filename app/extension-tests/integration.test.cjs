// End-to-end: the real background.js talking to the real FastAPI backend
// (FLAN-T5 + MiniLM + rules + tiktoken). Skipped when the backend is not running.
const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const SRC = fs.readFileSync(path.join(__dirname, "..", "chrome-extension", "background.js"), "utf8");
const BACKEND = "http://127.0.0.1:8000";

async function backendUp() {
  try {
    const r = await fetch(`${BACKEND}/api/health`, { signal: AbortSignal.timeout(3000) });
    return (await r.json()).status === "ok";
  } catch {
    return false;
  }
}

function load() {
  let listener;
  vm.runInNewContext(SRC, {
    chrome: { runtime: { onMessage: { addListener: (f) => (listener = f) } },
              storage: { local: { get: () => Promise.resolve({}) } } },
    fetch, AbortController, AbortSignal, setTimeout, clearTimeout, JSON, Promise, Map, String, Array,
  });
  return (msg) => new Promise((resolve) => listener(msg, {}, resolve));
}

test("real backend: accepted optimization through the extension worker", async (t) => {
  if (!(await backendUp())) return t.skip("backend not running on port 8000");
  const send = load();
  const prompt = "Explain five differences between SQL and NoSQL in a table. Please make sure the explanation is easy to understand for beginners.";
  const r = await send({ type: "tepo:optimize", id: "it-1", prompt });
  assert.equal(r.ok, true, r.error);
  const d = r.data;
  assert.equal(d.original_prompt, prompt);
  assert.equal(d.token_encoding, "cl100k_base");
  assert.equal(d.tokens_saved, d.original_tokens - d.optimized_tokens);
  assert.equal(d.validation.checks.length, 9);
  if (d.accepted) {
    assert.ok(d.tokens_saved > 0 && d.semantic_score >= 0.85);
    assert.match(d.optimized_prompt, /SQL/);
    assert.match(d.optimized_prompt, /NoSQL/);
  } else {
    assert.equal(d.optimized_prompt, prompt);
  }
});

test("real backend: a weakened 'do not' is never accepted", async (t) => {
  if (!(await backendUp())) return t.skip("backend not running on port 8000");
  const send = load();
  const prompt = "Summarize the article below in exactly 3 bullet points. Each bullet must be under 20 words. Do not include opinions. Keep the tone neutral.";
  const r = await send({ type: "tepo:optimize", id: "it-2", prompt });
  assert.equal(r.ok, true);
  if (r.data.accepted) {
    assert.match(r.data.optimized_prompt, /(do not|don't|never|without|no) [^.]*opinion/i);
  } else {
    assert.equal(r.data.optimized_prompt, prompt);
  }
});

test("real backend: empty prompt gives a readable error", async (t) => {
  if (!(await backendUp())) return t.skip("backend not running on port 8000");
  const r = await load()({ type: "tepo:optimize", id: "it-3", prompt: "   " });
  assert.equal(r.ok, false);
  assert.match(r.error, /empty/i);
});
