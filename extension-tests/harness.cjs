// Shared test harness: a simulated ChatGPT page (jsdom) running the real
// chrome-extension/chatgpt.js, with a fake chrome API and backend.
const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { JSDOM } = require("jsdom");

const SRC = fs.readFileSync(path.join(__dirname, "..", "chrome-extension", "chatgpt.js"), "utf8");
const DEBOUNCE = 60;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const LONG_A = "Please explain binary search in Python with a detailed example. Do not use recursion.";
const LONG_B = "Please explain merge sort in Java step by step with an example. Do not use extra libraries.";

function result(prompt, accepted = true, extra = {}) {
  const optimized = accepted ? "Explain binary search in Python with a detailed example. Do not use recursion." : prompt;
  return {
    original_prompt: prompt, optimized_prompt: optimized, original_tokens: 20, optimized_tokens: accepted ? 18 : 20,
    tokens_saved: accepted ? 2 : 0, reduction_percentage: accepted ? 10 : 0, semantic_score: 0.97, accepted,
    reason: accepted ? "Accepted: all checks passed and 2 tokens (10.0%) saved." : "Rejected: negative instruction lost or weakened.",
    rejection_reasons: accepted ? [] : ['negative instruction lost or weakened: "Do not use recursion"'],
    validation: { checks: [
      { name: "intent_preservation", passed: true, description: "", details: [] },
      { name: "negative_instruction_preservation", passed: accepted, description: "", details: accepted ? [] : ["lost"] },
    ] },
    ...extra,
  };
}

const THEME_CSS = ".panel { border-radius: 12px; }";

// A stand-in for ChatGPT's page: a conversation turn plus a ProseMirror composer in a form.
const PAGE = `<body><div id="root"><main>
  <div data-message-author-role="assistant"><p>An earlier answer that must never be read as the prompt.</p></div>
  <form><div id="prompt-textarea" class="ProseMirror" contenteditable="true"><p></p></div></form>
</main></div></body>`;

// `t` is the test context: pass it so the jsdom window and its timers are always torn
// down, even when an assertion fails. A leaked watchdog timer would keep Node running.
async function setup({ t, stored = {}, backend, themeCss = THEME_CSS, watchdogMs = 0, html = PAGE,
                       storageFails = null, health = { ok: true, data: { status: "ok" } } } = {}) {
  const dom = new JSDOM(html,
    { runScripts: "outside-only", pretendToBeVisual: true, url: "https://chatgpt.com/" });
  const w = dom.window;
  const sent = [];
  const pending = []; // optimize requests waiting for a response
  const data = { ...stored };
  const messageListeners = [];
  w.chrome = {
    runtime: {
      getURL: (p) => `chrome-extension://test/${p}`,
      getManifest: () => ({ version: "1.2.0" }),
      onMessage: { addListener: (f) => messageListeners.push(f) },
      sendMessage: (msg) => {
        sent.push(msg);
        if (msg.type === "tepo:health") {
          return health === null ? Promise.reject(new Error("no background worker")) : Promise.resolve(health);
        }
        if (msg.type === "tepo:cancel") return Promise.resolve({ ok: true });
        if (msg.type === "tepo:optimize") {
          if (backend) return Promise.resolve(backend(msg));
          return new Promise((resolve) => pending.push({ msg, resolve }));
        }
        return Promise.resolve();
      },
    },
    storage: { local: {
      data,
      get: (k) => {
        if (storageFails === "throw") throw new Error("storage blocked");
        if (storageFails === "reject") return Promise.reject(new Error("storage blocked"));
        return Promise.resolve({ [k]: data[k] });
      },
      set: (o) => { Object.assign(data, o); return Promise.resolve(); },
    } },
  };
  w.navigator.clipboard = { writeText: (t) => { w.__copied = t; return Promise.resolve(); } };
  w.fetch = (url) => {
    w.__fetched = url;
    return themeCss === null
      ? Promise.reject(new TypeError("blocked"))
      : Promise.resolve({ ok: true, text: () => Promise.resolve(themeCss) });
  };
  // Captured instead of printed, so the suite stays readable and tests can assert on it.
  const logs = [];
  w.console = { info: (...a) => logs.push(a.join(" ")), warn: (...a) => logs.push(a.join(" ")),
                error: (...a) => logs.push(a.join(" ")), log: (...a) => logs.push(a.join(" ")),
                debug: () => {}, trace: () => {} };
  w.__TEPO_TEST_DEBOUNCE_MS = DEBOUNCE;
  w.__TEPO_TEST_WATCHDOG_MS = watchdogMs;
  w.eval(SRC);
  w.eval(SRC); // injected twice: must not create a second panel
  await sleep(10);
  const api = w.__tepoPanel;
  const $ = (id) => api.root.getElementById(id);
  const composer = () => w.document.querySelector("#prompt-textarea, form textarea");

  // Writes text the way ChatGPT's editor does (one <p> per line) and fires the event the
  // given interaction would fire. The panel must never depend on being told what changed.
  const setText = (text, eventType = "input") => {
    const el = composer();
    if (el.tagName === "TEXTAREA") el.value = text;
    else el.replaceChildren(...String(text).split("\n").map((line) => {
      const p = w.document.createElement("p");
      if (line) p.textContent = line;
      else p.appendChild(w.document.createElement("br"));
      return p;
    }));
    el.dispatchEvent(new w.InputEvent(eventType, { bubbles: true }));
  };
  const type = (text) => setText(text, "input");
  // paste fires before the text lands, so the panel must re-read on the next tick
  const paste = (text) => {
    composer().dispatchEvent(new w.Event("paste", { bubbles: true }));
    setText(text, "input");
  };
  // Replaces the whole page the way an SPA route change does, then points the URL elsewhere
  const navigate = (href, text = "") => {
    w.document.querySelector("main").replaceChildren();
    const main = w.document.querySelector("main");
    main.innerHTML = `<div data-message-author-role="user"><p>old conversation text</p></div>
      <form><div id="prompt-textarea" class="ProseMirror" contenteditable="true"><p>${text}</p></div></form>`;
    if (href) w.history.pushState({}, "", href);
  };
  const optimizes = () => sent.filter((m) => m.type === "tepo:optimize");
  // What the toolbar popup does: chrome.tabs.sendMessage into the content script.
  const ping = (msg = { type: "tepo:ping" }) => {
    let answer;
    for (const fn of messageListeners) fn(msg, {}, (r) => { answer = r; });
    return answer;
  };
  const cleanup = () => { try { api.stop(); w.close(); } catch { /* already gone */ } };
  if (t && typeof t.after === "function") t.after(cleanup);
  return { w, api, $, composer, type, setText, paste, navigate, sent, pending, optimizes, data, logs, ping, cleanup };
}


module.exports = { setup, result, sleep, SRC, DEBOUNCE, LONG_A, LONG_B, THEME_CSS, PAGE };
