// Floating optimizer panel for AI chat sites (ChatGPT, Claude, Gemini, Copilot, Perplexity,
// DeepSeek, Grok, Le Chat, Poe, AI Studio, HuggingChat, Meta AI). Content script; the site
// list is in manifest.json. Minimized, it reopens when you click into the
// site's prompt box; drag the header to move it and the corner grip to resize it.
//
// Lifecycle (Issue 1): the panel is a direct child of <body>, outside ChatGPT's React tree,
// and three independent signals re-attach it and re-find the composer, so single-page
// navigation cannot leave it behind: a MutationObserver, URL/history monitoring, and a
// slow watchdog. A guard on window plus a single host id prevent duplicate panels.
//
// Composer detection (Issue 2): the active message composer is found by an ordered search
// that skips conversation turns, and is re-found on every sync, so a composer replaced by
// navigation is picked up. Typing, pasting, cutting, deleting and IME input all trigger a
// read, and the text is extracted so that paragraphs and <br> become line breaks.
//
// Synchronisation (Issue 3): one state field drives the panel. Auto mode optimizes 2 s
// after the last input. New input cancels the pending timer and the in-flight request, and
// a response is applied only if it is the newest request AND the composer still holds the
// text that was sent.
//
// Hands off ChatGPT (Issue 4): the composer is written to only by an explicit Replace
// click, the message is never submitted, conversation text is never read, and only the
// latest complete prompt is sent.
(() => {
  if (window.top !== window) return;              // top frame only, never in an iframe
  if (window.__tepoPanelLoaded) return;           // never two panels in one page
  window.__tepoPanelLoaded = true;

  const T = (name, fallback) => (typeof window[name] === "number" ? window[name] : fallback);
  const DEBOUNCE_MS = T("__TEPO_TEST_DEBOUNCE_MS", 2000);    // typing pause before optimizing
  const WATCHDOG_MS = T("__TEPO_TEST_WATCHDOG_MS", 1000);    // 0 disables (tests)
  const SYNC_THROTTLE_MS = 150;
  // How long "Typing" shows before it becomes "Waiting for pause"; both are states the
  // panel must be able to report, so neither is skipped.
  const TYPING_HINT_MS = Math.min(400, Math.max(10, Math.round(DEBOUNCE_MS / 3)));
  const MIN_CHARS = 20;              // Auto mode ignores shorter prompts
  const PANEL_WIDTH = 360;            // default width; the corner grip resizes the panel
  const MIN_W = 300, MAX_W = 720, MIN_H = 260;

  // Site name shown in the panel ("Replace in Claude"). Unknown hosts get a generic name.
  const SITE_NAMES = [
    [/(^|\.)chatgpt\.com$|(^|\.)openai\.com$/, "ChatGPT"],
    [/(^|\.)claude\.ai$/, "Claude"],
    [/^gemini\.google\.com$/, "Gemini"],
    [/^aistudio\.google\.com$/, "AI Studio"],
    [/(^|\.)copilot\.microsoft\.com$/, "Copilot"],
    [/(^|\.)perplexity\.ai$/, "Perplexity"],
    [/(^|\.)deepseek\.com$/, "DeepSeek"],
    [/(^|\.)grok\.com$/, "Grok"],
    [/^chat\.mistral\.ai$/, "Le Chat"],
    [/(^|\.)poe\.com$/, "Poe"],
    [/(^|\.)huggingface\.co$/, "HuggingChat"],
    [/(^|\.)meta\.ai$/, "Meta AI"],
  ];
  const KNOWN = SITE_NAMES.find(([re]) => re.test(location.hostname));
  const KNOWN_SITE = !!KNOWN;
  const SITE = KNOWN ? KNOWN[1] : "the page";
  const MARGIN = 24;
  const STORAGE_KEY = "tepoPanel";
  // Optimization goal and role, shared with the toolbar popup (same storage keys).
  const GOALS = {
    token_efficient: { icon: "⚡", label: "Shortest", verb: "Optimize", hint: "Token-efficient: saves at least 15%" },
    balanced: { icon: "⚖️", label: "Balanced", verb: "Optimize", hint: "Balanced: light trim, wording kept close" },
    performance: { icon: "🚀", label: "Enhance", verb: "Enhance", hint: "Performance: rewrites and adds role guidance (longer)" },
  };
  const ROLES = ["auto", "developer", "student", "writer", "researcher", "business", "general"];
  const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);

  // Ordered: the first usable match wins. ChatGPT renames classes often, so this goes from
  // the most specific id to the most general textarea.
  const COMPOSER_SELECTORS = [
    "#prompt-textarea[contenteditable='true']",
    "#prompt-textarea",
    "[data-testid='composer'] [contenteditable='true']",
    "[data-type='unified-composer'] [contenteditable='true']",
    "rich-textarea .ql-editor[contenteditable='true']",          // Gemini
    "div.ql-editor[contenteditable='true']",
    "[data-testid='chat-input'] [contenteditable='true']",
    "[data-testid*='chat-input'] textarea",
    "textarea#userInput", "textarea#chat-input", "textarea[name='query']",
    "form div.ProseMirror[contenteditable='true']",
    "div.ProseMirror[contenteditable='true']",
    "form [contenteditable='true']",
    "main [contenteditable='true']",
    "form textarea",
    "main textarea",
    "textarea",
  ];
  // Conversation messages must never be read as the prompt.
  const CONVERSATION = "[data-message-author-role],[data-testid^='conversation-turn'],article";
  const BLOCK_TAGS = new Set(["P", "DIV", "LI", "BR", "PRE", "BLOCKQUOTE", "H1", "H2", "H3", "TR"]);

  const STATE_LABELS = {
    listening: "Listening", nocomposer: "No composer found", typing: "Typing",
    waiting: "Waiting for pause", ready: "Prompt detected", short: "Too short",
    optimizing: "Optimizing", accepted: "Optimized", rejected: "Kept original",
    applied: "Replaced", stale: "Prompt changed", error: "Error",
  };
  const CHECK_LABELS = {
    intent_preservation: "Intent",
    requirement_preservation: "Requirements",
    constraint_preservation: "Constraints",
    technical_term_preservation: "Technical terms",
    number_preservation: "Numbers",
    negative_instruction_preservation: "Negative instructions",
    output_format_preservation: "Output format",
    tone_and_style_preservation: "Tone and style",
    missing_information_detection: "Missing information",
  };

  const norm = (t) => String(t ?? "").replace(/\s+/g, " ").trim();
  const idPrefix = Math.random().toString(36).slice(2, 10);

  const state = {
    mode: "auto",         // when to run: "auto" (after a typing pause) or "manual"
    goal: "balanced",     // token_efficient | balanced | performance
    role: "auto",         // auto or a fixed role
    minimized: false,
    pos: null,            // {x, y}, or null for the default position
    size: null,           // {w, h} set with the corner grip, or null for the default
    userMinimized: false, // minimized by the user on this page: do not reopen on focus
    composer: null,       // the live composer element, re-found on every sync
    lastText: "",         // last composer text seen (raw)
    timer: null,          // debounce timer
    pauseTimer: null,     // "Typing" -> "Waiting for pause"
    seq: 0,               // request counter; only the newest response is applied
    inflightId: null,
    result: null,         // last applied backend response
    resultFor: "",        // normalized composer text the result belongs to
    suppress: null,       // text this panel wrote: never auto-optimize it
    undoText: null,
    status: "listening",
    message: "",
    url: location.href,
  };

  // ------------------------------------------------------------------ composer detection
  function isEditable(el) {
    if (!el || el.nodeType !== 1) return false;
    const tag = el.tagName;
    if (tag === "TEXTAREA") return !el.disabled && !el.readOnly;
    if (tag === "INPUT") return /^(text|search|url|email)?$/i.test(el.type) && !el.disabled && !el.readOnly;
    const attr = el.getAttribute("contenteditable");
    return el.isContentEditable === true || attr === "" || attr === "true" || attr === "plaintext-only";
  }

  // Attribute-based only: layout checks (offsetParent, getClientRects) are unavailable in
  // the test DOM and unreliable while ChatGPT animates the composer in.
  function isUsable(el) {
    return !!el && el.isConnected && isEditable(el) && !el.hidden &&
      el.getAttribute("aria-hidden") !== "true" && el.style.display !== "none" &&
      !el.closest(CONVERSATION);
  }

  // Is the element actually laid out? ChatGPT ships a desktop composer and a hidden mobile
  // one (#mobile-composer-prompt) in the same page, and the hidden one is hidden by class,
  // not by an attribute, so only layout can tell them apart. Environments without layout
  // (the test DOM) report 0x0 for everything, which the caller handles.
  function boxOf(el) {
    try {
      const r = el.getBoundingClientRect();
      return { w: r.width || 0, h: r.height || 0 };
    } catch {
      return { w: 0, h: 0 };
    }
  }

  // Last text field the user typed in, for sites without a known composer.
  let lastField = null;

  function findComposer() {
    // What the user is typing in wins, but only if it looks like the composer and not like
    // a search box somewhere else on the page.
    const active = document.activeElement;
    if (!KNOWN_SITE) {
      if (isUsable(active) && !host.contains(active)) return (lastField = active);
      if (lastField && isUsable(lastField)) return lastField;
    }
    if (isUsable(active) &&
        (active.id === "prompt-textarea" || active.closest("form") ||
         COMPOSER_SELECTORS.some((s) => active.matches(s)))) {
      return active;
    }
    // Candidates in selector priority order, de-duplicated.
    const candidates = [];
    for (const sel of COMPOSER_SELECTORS) {
      for (const el of document.querySelectorAll(sel)) {
        if (isUsable(el) && !candidates.includes(el)) candidates.push(el);
      }
    }
    // Prefer one that occupies space; fall back to priority order when nothing is laid out.
    return candidates.find((el) => {
      const b = boxOf(el);
      return b.w > 0 && b.h > 0;
    }) || candidates[0] || null;
  }

  // ChatGPT's composer is a ProseMirror contenteditable: one <p> per line, <br> for an
  // empty line. innerText handles that in Chrome; extractText is the fallback.
  function extractText(root) {
    const parts = [];
    const walk = (node) => {
      for (const child of node.childNodes) {
        if (child.nodeType === 3) {
          parts.push(child.nodeValue);
        } else if (child.nodeType === 1) {
          const block = BLOCK_TAGS.has(child.nodeName);
          if (child.nodeName === "BR") {
            parts.push("\n");
            continue;
          }
          if (block && parts.length && !parts[parts.length - 1].endsWith("\n")) parts.push("\n");
          walk(child);
          if (block) parts.push("\n");
        }
      }
    };
    walk(root);
    return parts.join("");
  }

  function readComposer(el) {
    if (!el || !el.isConnected) return "";
    if (el.tagName === "TEXTAREA" || el.tagName === "INPUT") return el.value || "";
    const inner = typeof el.innerText === "string" ? el.innerText : "";
    const text = inner || extractText(el);
    return text.replace(/ /g, " ").replace(/\n{3,}/g, "\n\n").replace(/\s+$/, "");
  }

  function writeComposer(el, text) {
    el.focus();
    if (el.tagName === "TEXTAREA" || el.tagName === "INPUT") {
      const proto = el.tagName === "TEXTAREA" ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
      Object.getOwnPropertyDescriptor(proto, "value").set.call(el, text);
      el.dispatchEvent(new Event("input", { bubbles: true }));   // React reads the value back
      return;
    }
    // Select everything and insert through the browser's editing pipeline, so ChatGPT's
    // editor updates its own model. No Enter key is ever sent, so nothing is submitted.
    const sel = window.getSelection();
    const range = document.createRange();
    range.selectNodeContents(el);
    sel.removeAllRanges();
    sel.addRange(range);
    let ok = false;
    try {
      ok = typeof document.execCommand === "function" && document.execCommand("insertText", false, text);
    } catch {
      ok = false;
    }
    if (!ok) {
      el.replaceChildren();
      const p = document.createElement("p");
      p.textContent = text;
      el.appendChild(p);
      el.dispatchEvent(new InputEvent("input", { bubbles: true, inputType: "insertText", data: text }));
    }
  }

  // ------------------------------------------------------------------ panel
  // Size is set twice, both synchronously: inline on the host element and by BASE_CSS below.
  // The panel is therefore never briefly full-width, and stays a small box even if
  // panel.css cannot be loaded at all.
  const HOST_CSS = `position:fixed;z-index:2147483646;top:0;left:0;width:${PANEL_WIDTH}px;` +
    "max-width:calc(100vw - 16px);max-height:calc(100vh - 40px);margin:0;padding:0;display:block;";

  // Minimal layout, used until panel.css arrives and as a fallback if it never does.
  // ChatGPT's Content-Security-Policy blocks a <link> to a chrome-extension:// stylesheet,
  // so panel.css is fetched (the extension may always read its own resources) and added as
  // a <style> element, which a content script is allowed to do.
  const BASE_CSS = `
    :host { all: initial; }
    .panel { box-sizing: border-box; width: 100%; max-height: calc(100vh - 40px);
      display: flex; flex-direction: column; overflow: hidden;
      font: 13px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif;
      color: #1b1f24; background: #ffffff; border: 1px solid #dcdfe5; border-radius: 12px;
      box-shadow: 0 10px 30px rgba(0, 0, 0, 0.18); }
    .panel *, .panel *::before, .panel *::after { box-sizing: border-box; max-width: 100%; }
    .bar { display: flex; align-items: center; gap: 8px; padding: 8px 10px; }
    .title { flex: 1; font-weight: 700; }
    .body { padding: 10px 12px 12px; overflow-y: auto; }
    .text { max-height: 110px; overflow-y: auto; white-space: pre-wrap; word-break: break-word; }
    .panel.minimized .body { display: none; }
  `;

  const host = document.createElement("div");
  host.id = "tepo-panel-host";
  host.style.cssText = HOST_CSS;
  const root = host.attachShadow({ mode: "open" });
  root.innerHTML = `
    <style id="baseCss">${BASE_CSS}</style>
    <style id="themeCss"></style>
    <div class="panel" id="panel">
      <header class="bar" id="bar" title="Drag to move">
        <span class="dot" id="dot"></span>
        <span class="title">Prompt Optimizer</span>
        <span class="chip" id="chip"></span>
        <span class="mini" id="mini"></span>
        <button class="icon" id="reset" title="Reset position" aria-label="Reset position">&#8634;</button>
        <button class="icon" id="toggle" title="Minimize" aria-label="Minimize">&#8211;</button>
      </header>
      <div class="body" id="body">
        <div class="goals" role="radiogroup" aria-label="Optimization goal">
          <button class="goal" id="goal_token_efficient" data-goal="token_efficient" role="radio"></button>
          <button class="goal" id="goal_balanced" data-goal="balanced" role="radio"></button>
          <button class="goal" id="goal_performance" data-goal="performance" role="radio"></button>
        </div>
        <div class="settings">
          <label class="role-label" for="role">Role</label>
          <select id="role" aria-label="Role"></select>
          <div class="modes" role="group" aria-label="When to run">
            <button class="seg" id="modeAuto" title="Runs 2 s after you stop typing">Auto</button>
            <button class="seg" id="modeManual" title="Runs only when you click the button">Manual</button>
          </div>
        </div>
        <div class="hint" id="modeHint"></div>
        <div class="status" id="status" role="status"></div>
        <div class="result">
          <div class="result-head">
            <span class="label">Result</span>
            <span class="tag" id="roleInfo"></span>
            <span class="tag delta" id="delta"></span>
          </div>
          <div class="text optimized" id="optimized"></div>
        </div>
        <div class="stats">
          <div><b id="sOrig">–</b><small>before</small></div>
          <div><b id="sOpt">–</b><small>after</small></div>
          <div><b id="sSaved">–</b><small id="sSavedLabel">saved</small></div>
          <div><b id="sSim">–</b><small>similarity</small></div>
        </div>
        <ul class="reasons" id="reasons"></ul>
        <details class="fold" id="origBox">
          <summary>Your prompt <span class="meta" id="origMeta"></span></summary>
          <div class="text" id="original"></div>
        </details>
        <details class="fold checks-box" id="checksBox">
          <summary id="checksSummary">Validation</summary>
          <ul class="checks" id="checks"></ul>
        </details>
        <div class="actions">
          <button id="undo" hidden>Undo</button>
          <button id="copy">Copy</button>
          <button id="optimize">Optimize now</button>
          <button id="replace" class="primary">Replace in ${SITE}</button>
        </div>
      </div>
      <div class="grip" id="grip" title="Drag to resize" aria-label="Resize"></div>
    </div>`;
  const $ = (id) => root.getElementById(id);

  for (const [id, g] of Object.entries(GOALS)) {
    const b = $(`goal_${id}`);
    b.title = g.hint;
    b.innerHTML = `<span aria-hidden="true">${g.icon}</span> ${g.label}`;
  }
  for (const r of ROLES) {
    const o = document.createElement("option");
    o.value = r;
    o.textContent = r === "auto" ? "Auto-detect" : cap(r);
    $("role").appendChild(o);
  }

  function loadTheme() {
    if (typeof fetch !== "function") return;
    fetch(chrome.runtime.getURL("panel.css"))
      .then((r) => (r && r.ok ? r.text() : Promise.reject(new Error("panel.css not readable"))))
      .then((css) => { $("themeCss").textContent = css; })
      .catch(() => { /* BASE_CSS keeps the panel small and legible */ });
  }

  // ------------------------------------------------------------------ position / drag
  function defaultPos() {
    return { x: Math.max(0, window.innerWidth - PANEL_WIDTH - MARGIN), y: 80 };
  }

  function clamp(p) {
    const w = host.offsetWidth || PANEL_WIDTH;
    return {
      x: Math.min(Math.max(0, p.x), Math.max(0, window.innerWidth - Math.min(w, window.innerWidth))),
      y: Math.min(Math.max(0, p.y), Math.max(0, window.innerHeight - 40)),
    };
  }

  function applyPos() {
    const p = clamp(state.pos || defaultPos());
    host.style.left = `${p.x}px`;
    host.style.top = `${p.y}px`;
  }

  let saveTimer = null;
  function saveSettings() {
    clearTimeout(saveTimer);
    saveTimer = setTimeout(() => {
      chrome.storage.local.set({ [STORAGE_KEY]: { pos: state.pos, size: state.size, minimized: state.minimized, mode: state.mode } })
        .catch(() => {});
    }, 100);
  }

  $("bar").addEventListener("pointerdown", (e) => {
    if (e.button !== undefined && e.button !== 0) return;
    if (e.target.closest && e.target.closest("button")) return;
    const start = clamp(state.pos || defaultPos());
    const dx = e.clientX - start.x;
    const dy = e.clientY - start.y;
    $("panel").classList.add("dragging");
    const move = (ev) => {
      state.pos = clamp({ x: ev.clientX - dx, y: ev.clientY - dy });
      applyPos();
    };
    const up = () => {
      window.removeEventListener("pointermove", move, true);
      window.removeEventListener("pointerup", up, true);
      $("panel").classList.remove("dragging");
      saveSettings();
    };
    window.addEventListener("pointermove", move, true);
    window.addEventListener("pointerup", up, true);
    e.preventDefault();
  });

  $("reset").addEventListener("click", () => {
    state.pos = null;
    applyPos();
    saveSettings();
  });

  $("toggle").addEventListener("click", () => {
    state.userMinimized = !state.minimized;   // remember a deliberate minimize
    setMinimized(!state.minimized);
  });

  // ------------------------------------------------------------------ resize
  function applySize() {
    const s = state.size;
    if (state.minimized) return;
    const w = s ? Math.min(Math.max(s.w, MIN_W), Math.min(MAX_W, window.innerWidth - 16)) : PANEL_WIDTH;
    host.style.width = `${w}px`;
    $("panel").style.height = s && s.h ? `${Math.min(Math.max(s.h, MIN_H), window.innerHeight - 40)}px` : "";
  }

  $("grip").addEventListener("pointerdown", (e) => {
    if (e.button !== undefined && e.button !== 0) return;
    const startX = e.clientX, startY = e.clientY;
    const startW = host.offsetWidth || PANEL_WIDTH;
    const startH = $("panel").offsetHeight || 400;
    $("panel").classList.add("dragging");
    const move = (ev) => {
      state.size = { w: Math.round(startW + ev.clientX - startX), h: Math.round(startH + ev.clientY - startY) };
      applySize();
      applyPos();
    };
    const up = () => {
      window.removeEventListener("pointermove", move, true);
      window.removeEventListener("pointerup", up, true);
      $("panel").classList.remove("dragging");
      saveSettings();
    };
    window.addEventListener("pointermove", move, true);
    window.addEventListener("pointerup", up, true);
    e.preventDefault();
    e.stopPropagation();
  });
  $("grip").addEventListener("dblclick", () => {   // double-click: back to the default size
    state.size = null;
    applySize();
    applyPos();
    saveSettings();
  });

  function setMinimized(min) {
    state.minimized = min;
    $("panel").classList.toggle("minimized", min);
    host.style.width = min ? "auto" : `${PANEL_WIDTH}px`;
    if (min) $("panel").style.height = "";
    else applySize();
    $("toggle").innerHTML = min ? "&#9634;" : "&#8211;";
    $("toggle").title = min ? "Expand" : "Minimize";
    $("toggle").setAttribute("aria-label", $("toggle").title);
    applyPos();
    saveSettings();
  }

  window.addEventListener("resize", () => { applySize(); applyPos(); });

  // ------------------------------------------------------------------ mode
  function setMode(mode) {
    state.mode = mode === "manual" ? "manual" : "auto";
    $("modeAuto").classList.toggle("on", state.mode === "auto");
    $("modeManual").classList.toggle("on", state.mode === "manual");
    updateHint();
    if (state.mode === "manual") cancelPending();
    else scheduleAuto(state.lastText);
    saveSettings();
    render();
  }
  function updateHint() {
    const g = GOALS[state.goal];
    $("modeHint").textContent = `${g.hint} · ${state.mode === "auto" ? "runs 2 s after you stop typing" : `click ${g.verb} now`}`;
  }

  // Goal and role: a change invalidates the current result and, in Auto, re-runs it.
  function setGoal(goal, { save = true, rerun = true } = {}) {
    state.goal = GOALS[goal] ? goal : "balanced";
    for (const b of root.querySelectorAll(".goal")) {
      const on = b.dataset.goal === state.goal;
      b.classList.toggle("on", on);
      b.setAttribute("aria-checked", String(on));
    }
    $("optimize").textContent = `${GOALS[state.goal].verb} now`;
    updateHint();
    if (save) saveChoice({ mode: state.goal });
    if (rerun) settingsChanged();
  }

  function setRole(role, { save = true, rerun = true } = {}) {
    state.role = ROLES.includes(role) ? role : "auto";
    $("role").value = state.role;
    if (save) saveChoice({ role: state.role });
    if (rerun) settingsChanged();
  }

  function saveChoice(values) {
    try {
      Promise.resolve(chrome.storage.local.set(values)).catch(() => {});
    } catch { /* storage unavailable: the choice applies to this tab only */ }
  }

  function settingsChanged() {
    if (!state.result || state.result.applied) return render();
    cancelPending();
    state.result = null;
    state.resultFor = "";
    if (state.mode === "auto" && norm(state.lastText).length >= MIN_CHARS) scheduleAuto(state.lastText);
    else setStatus("ready", `Settings changed. Click ${GOALS[state.goal].verb} now.`);
    render();
  }

  for (const b of root.querySelectorAll(".goal")) b.addEventListener("click", () => setGoal(b.dataset.goal));
  $("role").addEventListener("change", () => setRole($("role").value));

  $("modeAuto").addEventListener("click", () => setMode("auto"));
  $("modeManual").addEventListener("click", () => setMode("manual"));

  // ------------------------------------------------------------------ optimization flow
  function cancelPending() {
    clearTimeout(state.timer);
    clearTimeout(state.pauseTimer);
    state.timer = null;
    state.pauseTimer = null;
    if (state.inflightId) {
      // Invalidate the in-flight request: its response can no longer be applied.
      state.seq++;
      send({ type: "tepo:cancel", id: state.inflightId });
      state.inflightId = null;
    }
  }

  function send(message) {
    try {
      const p = chrome.runtime.sendMessage(message);
      return p && typeof p.then === "function" ? p : Promise.resolve(p);
    } catch (err) {
      // The extension was reloaded, so this content script's context is gone.
      return Promise.reject(err);
    }
  }

  function scheduleAuto(text) {
    clearTimeout(state.timer);
    clearTimeout(state.pauseTimer);
    state.timer = null;
    state.pauseTimer = null;
    if (state.mode !== "auto") return;
    const n = norm(text);
    if (!n || n === state.suppress || n === state.resultFor) return;
    if (n.length < MIN_CHARS) return;
    setStatus("typing", "Typing…");
    state.pauseTimer = setTimeout(() => {
      state.pauseTimer = null;
      setStatus("waiting", "Waiting for you to stop typing…");
    }, TYPING_HINT_MS);
    state.timer = setTimeout(() => {
      state.timer = null;
      runOptimize();
    }, DEBOUNCE_MS);
  }

  async function runOptimize() {
    const text = readComposer(state.composer);
    const sent = norm(text);
    if (!sent) {
      setStatus("listening", `Type a prompt in ${SITE}.`);
      return;
    }
    cancelPending();
    const id = `${idPrefix}-${++state.seq}`;
    const mySeq = state.seq;
    state.inflightId = id;
    setStatus("optimizing", state.goal === "performance" ? "Enhancing…" : "Optimizing…");
    let res;
    try {
      res = await send({ type: "tepo:optimize", id, prompt: text, mode: state.goal, role: state.role });
    } catch {
      res = { ok: false, error: `Extension was reloaded. Refresh this ${SITE} tab.` };
    }
    if (state.inflightId === id) state.inflightId = null;
    // Stale-response guard: a newer request was started, or the prompt changed meanwhile.
    if (mySeq !== state.seq || norm(readComposer(state.composer)) !== sent) return;
    if (!res || res.aborted) return;
    if (!res.ok) {
      setStatus("error", res.error || "Optimization failed.");
      return;
    }
    state.result = res.data;
    state.resultFor = sent;
    setStatus(res.data.accepted ? "accepted" : "rejected", res.data.reason);
  }

  function onComposerText(text, composerChanged) {
    if (text === state.lastText && !composerChanged) return;
    state.lastText = text;
    const n = norm(text);
    cancelPending();                     // new input cancels the timer and the request
    if (n !== state.suppress) state.suppress = null;

    if (!n) {
      if (state.status !== "applied") setStatus("listening", `Type a prompt in ${SITE}.`);
      else render();
      return;
    }
    if (n === state.suppress) {          // text this panel wrote: leave it alone
      render();
      return;
    }
    // A result for different text must never look like the result for this text.
    const stale = !!state.result && !state.result.applied && n !== state.resultFor;
    if (state.mode === "auto") {
      // scheduleAuto reports "Typing", then "Waiting for pause"; it leaves the state alone
      // when there is nothing to optimize, such as text this panel just wrote.
      if (n.length < MIN_CHARS) setStatus("short", `Auto mode waits for at least ${MIN_CHARS} characters.`);
      else scheduleAuto(text);
    } else if (stale) {
      setStatus("stale", "Prompt changed since the last optimization.");
    } else if (!state.result) {
      setStatus("ready", `Prompt detected. Click ${GOALS[state.goal].verb} now when ready.`);
    }
    render();
  }

  // ------------------------------------------------------------------ actions
  $("optimize").addEventListener("click", () => {
    clearTimeout(state.timer);
    state.timer = null;
    state.suppress = null;
    runOptimize();
  });

  $("copy").addEventListener("click", async () => {
    const text = state.result ? state.result.optimized_prompt : "";
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      flash("copy", "Copied ✓");
    } catch {
      flash("copy", "Copy failed");
    }
  });

  function canReplace() {
    return !!(state.result && state.result.accepted && state.composer && state.composer.isConnected &&
      norm(readComposer(state.composer)) === state.resultFor && state.status !== "optimizing");
  }

  $("replace").addEventListener("click", () => {
    // Re-checked at click time: the prompt may have changed since the button was enabled.
    if (!canReplace()) {
      setStatus("stale", "Not replaced: the prompt changed after optimization. Optimize again.");
      return;
    }
    const before = readComposer(state.composer);
    const optimized = state.result.optimized_prompt;
    state.suppress = norm(optimized);
    writeComposer(state.composer, optimized);
    const after = readComposer(state.composer);
    if (norm(after) !== norm(optimized)) {
      state.suppress = null;
      setStatus("error", `${SITE} did not accept the replacement. Use Copy instead.`);
      return;
    }
    state.undoText = before;
    state.lastText = after;
    state.resultFor = norm(after);
    state.result = { ...state.result, applied: true };
    setStatus("applied", `Replaced in ${SITE}. Undo restores your original prompt.`);
  });

  $("undo").addEventListener("click", () => {
    if (state.undoText === null || !state.composer) return;
    const original = state.undoText;
    state.suppress = norm(original);
    writeComposer(state.composer, original);
    state.lastText = readComposer(state.composer);
    state.undoText = null;
    state.result = null;
    state.resultFor = "";
    setStatus("listening", "Original prompt restored.");
  });

  function flash(id, text) {
    const el = $(id);
    const old = el.textContent;
    el.textContent = text;
    setTimeout(() => (el.textContent = old), 1500);
  }

  // ------------------------------------------------------------------ rendering
  function setStatus(status, message) {
    state.status = status;
    state.message = message || "";
    render();
  }

  function render() {
    const r = state.result;
    const text = state.lastText;
    $("original").textContent = text || "—";
    $("origMeta").textContent = text ? `${text.length} chars` : "";
    $("status").textContent = state.message;
    $("status").className = `status ${state.status}`;
    $("dot").className = `dot ${state.status}`;
    $("chip").textContent = STATE_LABELS[state.status] || state.status;

    // outdated = the result belongs to different text than what is in the composer now
    const outdated = r && !r.applied && norm(text) !== state.resultFor;
    $("optimized").textContent = r ? r.optimized_prompt : "—";
    $("optimized").classList.toggle("outdated", !!outdated);
    $("optimized").classList.toggle("rejected", !!(r && !r.accepted));
    $("sOrig").textContent = r ? r.original_tokens : "–";
    $("sOpt").textContent = r ? r.optimized_tokens : "–";
    const grew = !!r && r.tokens_saved < 0;
    $("sSaved").textContent = !r ? "–" : grew
      ? `+${-r.tokens_saved}`
      : `${r.tokens_saved} (${r.reduction_percentage.toFixed(1)}%)`;
    $("sSavedLabel").textContent = grew ? "added" : "saved";
    const roleText = r && r.role ? `${cap(r.role)}${r.role_source === "classifier"
      ? ` · auto${typeof r.role_confidence === "number" ? ` ${Math.round(r.role_confidence * 100)}%` : ""}` : ""}` : "";
    $("roleInfo").textContent = roleText;
    $("delta").textContent = r && r.accepted ? (grew ? `+${-r.tokens_saved} tokens` : `−${r.tokens_saved} tokens`) : "";
    $("delta").className = `tag delta ${grew ? "grow" : "save"}`;
    $("sSim").textContent = r && r.semantic_score !== null && r.semantic_score !== undefined ? r.semantic_score.toFixed(3) : "–";

    const reasons = $("reasons");
    reasons.replaceChildren();
    if (r && !r.accepted) {
      for (const x of (r.rejection_reasons && r.rejection_reasons.length ? r.rejection_reasons : [r.reason])) {
        const li = document.createElement("li");
        li.textContent = x;
        reasons.appendChild(li);
      }
    }

    const checks = $("checks");
    checks.replaceChildren();
    const v = r && r.validation;
    if (v) {
      const failed = v.checks.filter((c) => !c.passed).length;
      $("checksSummary").textContent = failed ? `Validation: ${failed} check(s) failed` : "Validation: all checks passed";
      for (const c of v.checks) {
        const li = document.createElement("li");
        li.className = c.passed ? "ok" : "fail";
        li.textContent = `${c.passed ? "✓" : "✗"} ${CHECK_LABELS[c.name] || c.name}`;
        if (!c.passed && c.details.length && c.name !== "missing_information_detection") li.title = c.details.join("\n");
        checks.appendChild(li);
      }
    } else {
      $("checksSummary").textContent = "Validation";
    }
    $("checksBox").hidden = !v;

    $("replace").disabled = !canReplace() || !!(r && r.applied);
    $("copy").disabled = !r;
    $("undo").hidden = state.undoText === null;
    $("optimize").disabled = state.status === "optimizing" || !norm(text);

    $("mini").textContent =
      state.status === "accepted" && r ? (r.tokens_saved < 0 ? `+${-r.tokens_saved} tokens` : `−${r.tokens_saved} tokens`) :
      state.status === "optimizing" ? "optimizing…" : "";
  }

  // ------------------------------------------------------------------ syncing with ChatGPT
  let syncTimer = null;

  function mount() {
    if (host.isConnected) return;
    // Remove a panel left behind by an older copy of this script before adding ours.
    for (const old of document.querySelectorAll("#tepo-panel-host")) {
      if (old !== host) old.remove();
    }
    (document.body || document.documentElement).appendChild(host);
    applyPos();
  }

  function sync() {
    syncTimer = null;
    mount();                            // ChatGPT's re-render may have dropped the panel
    const el = findComposer();
    const changed = el !== state.composer;
    if (changed) {
      state.composer = el;
      // A new composer means a different conversation: drop the old prompt and result so
      // nothing from the previous conversation is ever shown or replaced.
      cancelPending();
      state.result = null;
      state.resultFor = "";
      state.undoText = null;
      state.suppress = null;
      state.lastText = "\u0000";        // force onComposerText to re-render
      if (!el) setStatus("nocomposer", `Waiting for the ${SITE} message box…`);
    }
    onComposerText(el ? readComposer(el) : "", changed);
  }

  function scheduleSync(immediate) {
    if (immediate) {
      clearTimeout(syncTimer);
      sync();
      return;
    }
    if (!syncTimer) syncTimer = setTimeout(sync, SYNC_THROTTLE_MS);
  }

  // Typing, pasting, cutting, deleting, IME input and clicking into the box. The target is
  // not compared with state.composer: after navigation that still points at the old,
  // detached element, which is exactly why input used to be missed.
  const PAGE_EVENTS = ["input", "beforeinput", "paste", "cut", "keyup", "compositionend", "focusin"];
  function onPageEvent(e) {
    const t = e.target;
    const relevant = isEditable(t) || (t && t.nodeType === 1 && t.closest && t.closest("form"));
    if (relevant) {
      // Clicking or typing in the site's prompt box opens the panel, unless the user
      // minimized it on purpose.
      if (state.minimized && !state.userMinimized && (e.type === "focusin" || e.type === "input")) {
        const c = findComposer();
        if (c && (t === c || (c.contains && c.contains(t)))) setMinimized(false);
      }
      scheduleSync(true);
      // paste, cut and beforeinput fire before the text changes, so read again next tick.
      setTimeout(() => scheduleSync(true), 0);
    } else {
      scheduleSync(false);
    }
  }
  for (const type of PAGE_EVENTS) document.addEventListener(type, onPageEvent, true);

  // Signal 1: DOM changes (fast; ChatGPT swaps the composer and the conversation).
  const observer = new MutationObserver(() => scheduleSync(false));
  observer.observe(document.documentElement, { childList: true, subtree: true, characterData: true });

  // Signal 2: single-page navigation. history.pushState cannot be patched from a content
  // script (it runs in an isolated world), so the URL is compared instead, on the events
  // that navigation does deliver here and on every watchdog tick.
  function checkUrl() {
    if (location.href === state.url) return;
    state.url = location.href;
    state.composer = null;              // force a fresh look for the new conversation
    scheduleSync(true);
  }
  window.addEventListener("popstate", checkUrl);
  window.addEventListener("hashchange", checkUrl);
  window.addEventListener("pageshow", () => scheduleSync(true));
  if (window.navigation && typeof window.navigation.addEventListener === "function") {
    try {
      window.navigation.addEventListener("navigatesuccess", checkUrl);
    } catch { /* Navigation API not usable here */ }
  }

  // Signal 3: slow watchdog, the backstop if both signals above miss a change.
  let watchdog = null;
  function tick() {
    checkUrl();
    if (!host.isConnected || !state.composer || !state.composer.isConnected) scheduleSync(true);
    watchdog = setTimeout(tick, WATCHDOG_MS);
  }
  if (WATCHDOG_MS > 0) watchdog = setTimeout(tick, WATCHDOG_MS);

  function stop() {
    observer.disconnect();
    clearTimeout(watchdog);
    clearTimeout(syncTimer);
    clearTimeout(state.timer);
    clearTimeout(state.pauseTimer);
    clearTimeout(saveTimer);
    for (const type of PAGE_EVENTS) document.removeEventListener(type, onPageEvent, true);
    window.removeEventListener("popstate", checkUrl);
    window.removeEventListener("hashchange", checkUrl);
  }

  // ------------------------------------------------------------------ start
  // The panel is shown first and synchronously. Nothing here waits on chrome.storage, the
  // backend or panel.css: if any of those fail the panel is still on screen and says so,
  // because a panel that never appears gives nothing to diagnose.
  function start() {
    mount();
    loadTheme();
    setMinimized(false);
    setMode("auto");
    state.composer = findComposer();
    state.lastText = readComposer(state.composer);
    setStatus(state.composer ? "listening" : "nocomposer",
              state.composer ? (state.lastText ? "" : `Type a prompt in ${SITE}.`)
                             : `Waiting for the ${SITE} message box…`);
    if (state.lastText) scheduleAuto(state.lastText);
    console.info("[TEPO] panel mounted on", location.href, "| composer found:", !!state.composer);

    // Saved position, mode and minimized state are applied once they arrive.
    try {
      const got = chrome.storage.local.get(STORAGE_KEY);
      Promise.resolve(got).then((stored) => {
        const s = (stored && stored[STORAGE_KEY]) || {};
        if (s.pos && Number.isFinite(s.pos.x) && Number.isFinite(s.pos.y)) {
          state.pos = s.pos;
          applyPos();
        }
        if (s.size && Number.isFinite(s.size.w)) {
          state.size = s.size;
          applySize();
          applyPos();
        }
        if (s.minimized) {
          // Minimized last time: show the pill, but reopen when the prompt box is clicked.
          setMinimized(true);
        }
        if (s.mode === "manual") setMode("manual");
      }).catch((err) => console.warn("[TEPO] saved settings unavailable:", err));
    } catch (err) {
      console.warn("[TEPO] chrome.storage unavailable:", err);
    }

    setGoal("balanced", { save: false, rerun: false });
    setRole("auto", { save: false, rerun: false });
    try {
      Promise.resolve(chrome.storage.local.get(["mode", "role"])).then((s) => {
        if (s && s.mode) setGoal(s.mode, { save: false, rerun: false });
        if (s && s.role) setRole(s.role, { save: false, rerun: false });
      }).catch(() => {});
      // Keep in step with the toolbar popup and other ChatGPT tabs.
      if (chrome.storage.onChanged && chrome.storage.onChanged.addListener) {
        chrome.storage.onChanged.addListener((changes, area) => {
          if (area !== "local") return;
          if (changes.mode && changes.mode.newValue !== state.goal) setGoal(changes.mode.newValue, { save: false });
          if (changes.role && changes.role.newValue !== state.role) setRole(changes.role.newValue, { save: false });
        });
      }
    } catch { /* storage unavailable: defaults apply */ }

    send({ type: "tepo:health" }).then((h) => {
      if (!h || !h.ok) setStatus("error", "Optimizer backend is offline. Start it on port 8000.");
    }).catch((err) => {
      console.warn("[TEPO] background worker unreachable:", err);
      setStatus("error", "Extension background worker unreachable. Reload the extension.");
    });
  }

  // Lets the toolbar popup report whether this panel is live in the current tab, so the
  // user can tell "the script is not running" from "the panel is running but hidden"
  // without opening DevTools.
  chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
    if (msg && msg.type === "tepo:toggle") {     // toolbar icon: show or hide the panel
      if (!host.isConnected) mount();
      state.userMinimized = !state.minimized;
      setMinimized(!state.minimized);
      sendResponse({ ok: true, minimized: state.minimized });
      return false;
    }
    if (!msg || msg.type !== "tepo:ping") return false;
    sendResponse({
      alive: true,
      version: chrome.runtime.getManifest().version,
      mounted: host.isConnected,
      composer: !!state.composer,
      status: state.status,
      chars: state.lastText.length,
    });
    return false;
  });

  if (document.body) start();
  else document.addEventListener("DOMContentLoaded", start, { once: true });

  // test hook (content scripts run in an isolated world, so pages cannot reach this)
  window.__tepoPanel = { state, root, host, sync: () => scheduleSync(true), stop, findComposer, readComposer };
})();
