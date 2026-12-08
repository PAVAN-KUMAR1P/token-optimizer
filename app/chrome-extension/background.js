// Service worker: the only part of the extension that talks to the FastAPI backend from
// ChatGPT. Content scripts cannot fetch http://127.0.0.1 from an https page (CORS and
// private-network rules); the extension's own origin can, thanks to host_permissions.

const DEFAULT_BACKEND = "http://127.0.0.1:8000";
const REQUEST_TIMEOUT_MS = 240000;   // Performance mode loads its model on the first request
const MODES = ["token_efficient", "balanced", "performance"];
const ROLES = ["auto", "developer", "student", "writer", "researcher", "business", "general"];

// request id -> AbortController, so a newer keystroke can cancel an in-flight request
const inflight = new Map();

async function getBackendUrl() {
  const stored = await chrome.storage.local.get("backendUrl");
  return (stored.backendUrl || DEFAULT_BACKEND).replace(/\/+$/, "");
}

function errorDetail(body, status) {
  if (body && typeof body.detail === "string") return body.detail;
  if (body && Array.isArray(body.detail)) return body.detail.map((d) => d.msg).join("; ");
  return `Backend returned ${status}`;
}

// Mode and role chosen in the popup; the ChatGPT panel uses the same settings.
async function getPreferences() {
  const s = await chrome.storage.local.get(["mode", "role"]);
  return { mode: MODES.includes(s.mode) ? s.mode : "balanced", role: ROLES.includes(s.role) ? s.role : "auto" };
}

async function optimize(id, prompt, mode, role) {
  const controller = new AbortController();
  inflight.set(id, controller);
  const timeout = setTimeout(() => controller.abort("timeout"), REQUEST_TIMEOUT_MS);
  try {
    const base = await getBackendUrl();
    const prefs = await getPreferences();
    const res = await fetch(`${base}/api/optimize`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt, mode: MODES.includes(mode) ? mode : prefs.mode, role: ROLES.includes(role) ? role : prefs.role }),
      signal: controller.signal,
    });
    const body = await res.json().catch(() => null);
    if (!res.ok) return { ok: false, error: errorDetail(body, res.status), status: res.status };
    return { ok: true, data: body };
  } catch (err) {
    if (controller.signal.aborted) {
      return controller.signal.reason === "timeout"
        ? { ok: false, error: "The backend took too long to answer." }
        : { ok: false, aborted: true };
    }
    return { ok: false, error: "Cannot reach the optimizer backend on port 8000. If you just started it, it loads its models first (a few minutes) — try again shortly." };
  } finally {
    clearTimeout(timeout);
    inflight.delete(id);
  }
}

async function health() {
  try {
    const base = await getBackendUrl();
    const res = await fetch(`${base}/api/health`, { signal: AbortSignal.timeout(5000) });
    return { ok: res.ok, data: await res.json() };
  } catch {
    return { ok: false, error: "offline" };
  }
}

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (!msg || typeof msg.type !== "string" || !msg.type.startsWith("tepo:")) return false;
  if (msg.type === "tepo:optimize") {
    optimize(String(msg.id), String(msg.prompt ?? ""), msg.mode, msg.role).then(sendResponse);
    return true; // keep the channel open for the async response
  }
  if (msg.type === "tepo:cancel") {
    const c = inflight.get(String(msg.id));
    if (c) c.abort("cancelled");
    sendResponse({ ok: true, cancelled: !!c });
    return false;
  }
  if (msg.type === "tepo:health") {
    health().then(sendResponse);
    return true;
  }
  return false;
});

// Toolbar icon: toggle the floating panel in the current tab. On sites outside the
// manifest list the panel is injected on the first click (activeTab + scripting).
if (chrome.action && chrome.action.onClicked) chrome.action.onClicked.addListener(async (tab) => {
  if (!tab || !tab.id) return;
  try {
    await chrome.tabs.sendMessage(tab.id, { type: "tepo:toggle" });
  } catch {
    try {
      await chrome.scripting.executeScript({ target: { tabId: tab.id }, files: ["panel.js"] });
    } catch {
      // chrome:// pages, the Web Store and PDF viewers do not allow extensions.
      chrome.action.setBadgeText({ tabId: tab.id, text: "✕" });
      chrome.action.setTitle({ tabId: tab.id, title: "This page does not allow extensions" });
    }
  }
});
