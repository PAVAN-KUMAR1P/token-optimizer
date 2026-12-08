// Popup logic: read the prompt from the page, call the backend, show the result,
// copy it or write it back to the page.

const DEFAULT_BACKEND = "http://127.0.0.1:8000";
const $ = (id) => document.getElementById(id);

let backendUrl = DEFAULT_BACKEND;
let tabId = null;
let canReplace = false;
let lastResult = null;
let mode = "balanced";
let role = "auto";

const MODE_INFO = {
  token_efficient: { label: "Token-efficient", hint: "shortest safe prompt", verb: "Optimize" },
  balanced: { label: "Balanced", hint: "light trim", verb: "Optimize" },
  performance: { label: "Performance", hint: "adds role guidance", verb: "Enhance" },
};

function setMode(next, save = true) {
  mode = MODE_INFO[next] ? next : "balanced";
  for (const b of document.querySelectorAll(".seg")) {
    const on = b.dataset.mode === mode;
    b.classList.toggle("on", on);
    b.setAttribute("aria-checked", String(on));
  }
  $("modeHint").textContent = MODE_INFO[mode].hint;
  $("optimize").textContent = MODE_INFO[mode].verb;
  if (save) chrome.storage.local.set({ mode });
}

function showError(message) {
  $("error").textContent = message;
  $("error").hidden = !message;
}

async function activeTabId() {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  return tab ? tab.id : null;
}

async function sendToPage(message) {
  if (tabId === null) throw new Error("No active tab.");
  await chrome.scripting.executeScript({ target: { tabId }, files: ["content.js"] });
  return chrome.tabs.sendMessage(tabId, message);
}

async function grabFromPage({ silent } = { silent: false }) {
  try {
    const res = await sendToPage({ type: "tepo:getPrompt" });
    if (res && res.text && res.text.trim()) {
      $("prompt").value = res.text;
      $("origin").textContent = `· from ${res.source}`;
      canReplace = !!res.replaceable;
      showError("");
    } else if (!silent) {
      showError("No selected text or focused prompt box found on this page.");
    }
  } catch (err) {
    // chrome:// pages, the Web Store and PDF viewers do not allow scripts.
    canReplace = false;
    if (!silent) showError("This page does not allow extensions to read it. Type or paste the prompt instead.");
  }
}

// Reports whether the floating panel is live in this tab. This is the quickest way to tell
// a stale extension (no answer) from a panel that is running but not where you expect.
async function checkPanel() {
  const el = $("panelState");
  const version = chrome.runtime.getManifest().version;
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  const url = (tab && tab.url) || "";
  // Same site list as the manifest's content script.
  const patterns = chrome.runtime.getManifest().content_scripts[0].matches.map((p) =>
    new RegExp("^" + p.split("*").map((s) => s.replace(/[.+?^${}()|[\]\\/]/g, "\\$&")).join(".*") + "$"));
  if (!patterns.some((re) => re.test(url))) {
    el.className = "panel-state";
    el.textContent = `Extension v${version}. Open an AI chat site (ChatGPT, Claude, Gemini, …) to use the floating panel.`;
    return;
  }
  let res = null;
  try {
    res = await chrome.tabs.sendMessage(tab.id, { type: "tepo:ping" });
  } catch {
    res = null;      // nothing listening: the content script is not running in this tab
  }
  if (res && res.alive) {
    el.className = "panel-state ok";
    el.textContent = `Panel is running in this tab (v${res.version})` +
      (res.composer ? ` — message box found, ${res.chars} chars.` : " — message box not found yet.");
  } else {
    el.className = "panel-state warn";
    el.textContent = `Panel is NOT running in this tab (popup is v${version}). ` +
      "Reload the extension at chrome://extensions, then refresh this ChatGPT tab.";
  }
}

async function checkHealth() {
  const el = $("health");
  try {
    const res = await fetch(`${backendUrl}/api/health`, { signal: AbortSignal.timeout(5000) });
    const h = await res.json();
    el.textContent = h.status === "ok" ? `ready · ${h.device}` : "models not loaded";
    for (const b of document.querySelectorAll(".seg")) {
      const missing = Array.isArray(h.modes) && !h.modes.includes(b.dataset.mode);
      b.disabled = missing;
      b.title = missing ? "This mode's model is not available on the backend" : b.title;
    }
    el.className = `health ${h.status === "ok" ? "ok" : "fail"}`;
  } catch {
    el.textContent = "backend offline";
    el.className = "health fail";
  }
}

function renderResult(r) {
  lastResult = r;
  $("result").hidden = false;
  const status = $("status");
  const grew = r.tokens_saved < 0;
  status.textContent = !r.accepted ? "Not changed — original kept"
    : grew ? `Enhanced — +${-r.tokens_saved} tokens of guidance` : `Optimized — ${r.reduction_percentage.toFixed(1)}% fewer tokens`;
  status.className = `status ${r.accepted ? "ok" : "fail"}`;
  status.title = r.reason;

  $("origTokens").textContent = r.original_tokens;
  $("optTokens").textContent = r.optimized_tokens;
  $("saved").textContent = grew ? `+${-r.tokens_saved}` : r.tokens_saved;
  $("savedLabel").textContent = grew ? "added" : "saved";
  const how = r.role_source === "classifier"
    ? `auto${r.role_confidence !== null ? ` ${Math.round(r.role_confidence * 100)}%` : ""}` : r.role_source === "default" ? "default" : "chosen";
  $("meta").textContent = `${MODE_INFO[r.mode]?.label ?? r.mode} · role: ${r.role} (${how})`;
  $("similarity").textContent = r.semantic_score === null ? "–" : r.semantic_score.toFixed(3);
  $("output").value = r.optimized_prompt;

  const reasons = $("reasons");
  reasons.replaceChildren();
  const items = r.accepted ? [] : r.rejection_reasons.length ? r.rejection_reasons : [r.reason];
  for (const text of items) {
    const li = document.createElement("li");
    li.textContent = text;
    reasons.appendChild(li);
  }
  $("replace").disabled = !(canReplace && r.accepted);
}

async function optimize() {
  const prompt = $("prompt").value;
  if (!prompt.trim()) {
    showError("Enter or select a prompt first.");
    return;
  }
  showError("");
  const btn = $("optimize");
  btn.disabled = true;
  btn.textContent = mode === "performance" ? "Enhancing…" : "Optimizing…";
  try {
    const res = await fetch(`${backendUrl}/api/optimize`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt, mode, role }),
      signal: AbortSignal.timeout(mode === "performance" ? 240000 : 120000),
    });
    const body = await res.json().catch(() => ({}));
    if (!res.ok) {
      const detail = Array.isArray(body.detail) ? body.detail.map((d) => d.msg).join("; ") : body.detail;
      throw new Error(detail || `Backend returned ${res.status}`);
    }
    renderResult(body);
  } catch (err) {
    $("result").hidden = true;
    showError(err.name === "TypeError" ? `Cannot reach the backend at ${backendUrl}. Is it running?` : err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = MODE_INFO[mode].verb;
  }
}

async function copyResult() {
  if (!lastResult) return;
  await navigator.clipboard.writeText(lastResult.optimized_prompt);
  $("copy").textContent = "Copied ✓";
  setTimeout(() => ($("copy").textContent = "Copy"), 1500);
}

async function replaceOnPage() {
  if (!lastResult) return;
  try {
    const res = await sendToPage({ type: "tepo:replacePrompt", text: lastResult.optimized_prompt });
    if (!res || !res.ok) throw new Error((res && res.error) || "Replace failed.");
    $("replace").textContent = "Replaced ✓";
    setTimeout(() => ($("replace").textContent = "Replace on page"), 1500);
  } catch (err) {
    showError(err.message);
  }
}

async function init() {
  const stored = await chrome.storage.local.get("backendUrl");
  backendUrl = (stored.backendUrl || DEFAULT_BACKEND).replace(/\/+$/, "");
  $("backend").value = backendUrl;
  tabId = await activeTabId();
  const prefs = await chrome.storage.local.get(["mode", "role"]);
  setMode(prefs.mode, false);
  role = $("role").querySelector(`option[value="${prefs.role}"]`) ? prefs.role : "auto";
  $("role").value = role;
  for (const b of document.querySelectorAll(".seg")) b.addEventListener("click", () => setMode(b.dataset.mode));
  $("role").addEventListener("change", () => {
    role = $("role").value;
    chrome.storage.local.set({ role });
  });

  $("grab").addEventListener("click", () => grabFromPage());
  $("optimize").addEventListener("click", optimize);
  $("copy").addEventListener("click", copyResult);
  $("replace").addEventListener("click", replaceOnPage);
  $("prompt").addEventListener("input", () => {
    canReplace = false; // edited by hand: no longer tied to the page text
    $("origin").textContent = "";
  });
  $("prompt").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) optimize();
  });
  $("saveBackend").addEventListener("click", async () => {
    backendUrl = $("backend").value.trim().replace(/\/+$/, "") || DEFAULT_BACKEND;
    await chrome.storage.local.set({ backendUrl });
    checkHealth();
  });

  checkHealth();
  checkPanel();
  grabFromPage({ silent: true });
}

init();
