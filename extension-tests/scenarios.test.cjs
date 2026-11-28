// The 12 scenarios from the brief: composer detection (typing, pasting, deleting,
// editing), persistence across ChatGPT's single-page navigation, the state machine, and
// the promise never to touch ChatGPT without an explicit click.
const { test } = require("node:test");
const assert = require("node:assert/strict");
const { setup, result, sleep, DEBOUNCE, LONG_A, PAGE } = require("./harness.cjs");

// ---------------------------------------------------------------------------
// Composer detection and text extraction
// ---------------------------------------------------------------------------

test("scenario 2: a pasted prompt is picked up, although paste fires before the text lands", async (t) => {
  const { $, paste, optimizes } = await setup({ t });
  const pasted = LONG_A + " Also compare it with linear search in a table.";
  paste(pasted);
  await sleep(10);
  assert.equal($("original").textContent, pasted);
  await sleep(DEBOUNCE + 40);
  assert.equal(optimizes().length, 1);
  assert.equal(optimizes()[0].prompt, pasted);
});

test("scenario 3 and 4: deleting and editing update the panel, and only the final text is sent", async (t) => {
  const { $, type, optimizes, api } = await setup({ t });
  type(LONG_A + " Extra sentence to delete.");
  await sleep(10);
  type(LONG_A);                                    // deletion
  assert.equal($("original").textContent, LONG_A);
  assert.equal(api.state.status, "typing", "reports typing, then waits for the pause");
  type(LONG_A + " Add a table.");                  // edit
  assert.equal($("original").textContent, LONG_A + " Add a table.");
  await sleep(DEBOUNCE + 40);
  assert.equal(optimizes().length, 1, "not one request per keystroke");
  assert.equal(optimizes()[0].prompt, LONG_A + " Add a table.");
});

test("clicking into the composer finds it again, with no input event", async (t) => {
  const { w, api, composer } = await setup({ t });
  api.state.composer = null;                       // as if it had just been replaced
  composer().dispatchEvent(new w.Event("focusin", { bubbles: true }));
  await sleep(10);
  assert.equal(api.state.composer, composer());
});

test("scenario 12: conversation messages are never read as the prompt", async (t) => {
  const { api, composer } = await setup({ t });         // the page includes an assistant message
  assert.equal(api.state.composer, composer());
  assert.equal(api.state.lastText, "");
  assert.equal(api.findComposer().id, "prompt-textarea");
});

test("an editable element inside a conversation turn is skipped", async (t) => {
  const html = `<body><main>
    <div data-message-author-role="assistant"><div contenteditable="true"><p>assistant text</p></div></div>
    <form><textarea id="prompt-textarea"></textarea></form></main></body>`;
  const { api } = await setup({ t, html });
  assert.equal(api.state.composer.tagName, "TEXTAREA");
});

test("a textarea composer is read, and written through the value setter React watches", async (t) => {
  const html = `<body><main><form><textarea id="prompt-textarea"></textarea></form></main></body>`;
  const { w, api, $, composer } = await setup({ t, html, backend: (m) => ({ ok: true, data: result(m.prompt) }) });
  const ta = composer();
  ta.value = LONG_A;
  ta.dispatchEvent(new w.InputEvent("input", { bubbles: true }));
  assert.equal($("original").textContent, LONG_A);
  await sleep(DEBOUNCE + 40);
  assert.equal(api.state.status, "accepted");
  $("replace").click();
  assert.equal(ta.value, result(LONG_A).optimized_prompt);
});

test("paragraphs and <br> are read back as line breaks", async (t) => {
  const { api, setText, $ } = await setup({ t });
  setText("First line\nSecond line\n\nFourth line");
  assert.equal(api.readComposer(api.state.composer), "First line\nSecond line\n\nFourth line");
  assert.match($("original").textContent, /First line\nSecond line/);
});

// ---------------------------------------------------------------------------
// Persistence across navigation
// ---------------------------------------------------------------------------

test("scenario 6 and 10: the panel survives a conversation switch and finds the new composer", async (t) => {
  const { w, api, $, navigate, composer } = await setup({ t });
  const draft = "Draft in the new conversation that is long enough.";
  navigate("/c/second-chat", draft);
  await sleep(250);                                // MutationObserver plus throttle
  assert.equal(w.document.querySelectorAll("#tepo-panel-host").length, 1, "still present, exactly once");
  assert.equal(api.state.composer, composer(), "new composer found");
  assert.equal($("original").textContent, draft);
});

test("scenario 6: a result from the previous conversation is dropped, not shown", async (t) => {
  const { api, $, type, navigate } = await setup({ t, backend: (m) => ({ ok: true, data: result(m.prompt) }) });
  type(LONG_A);
  await sleep(DEBOUNCE + 40);
  assert.equal(api.state.status, "accepted");
  navigate("/c/other", "");
  await sleep(250);
  assert.equal(api.state.result, null, "nothing carried over");
  assert.equal($("optimized").textContent, "—");
  assert.equal($("replace").disabled, true);
});

test("scenario 7 and 8: returning to a conversation keeps the panel and reads that composer", async (t) => {
  const { w, api, $, navigate, composer } = await setup({ t });
  navigate("/c/second", "Second conversation draft prompt text here.");
  await sleep(250);
  navigate("/", "First conversation draft prompt text here.");
  await sleep(250);
  assert.equal(w.document.querySelectorAll("#tepo-panel-host").length, 1);
  assert.equal(api.state.composer, composer());
  assert.equal($("original").textContent, "First conversation draft prompt text here.");
});

test("scenario 11: the panel keeps its saved position across navigation", async (t) => {
  const { api, navigate } = await setup({ t, stored: { tepoPanel: { pos: { x: 120, y: 240 } } } });
  assert.equal(api.host.style.left, "120px");
  navigate("/c/third", "");
  await sleep(250);
  assert.equal(api.host.style.left, "120px");
  assert.equal(api.host.style.top, "240px");
});

test("scenario 9: after a reload, text already in the composer is picked up", async (t) => {
  const { $, api, optimizes } = await setup({ t, html: PAGE.replace("<p></p>", `<p>${LONG_A}</p>`) });
  assert.equal($("original").textContent, LONG_A);
  await sleep(DEBOUNCE + 40);
  assert.equal(optimizes().length, 1);
  assert.equal(api.state.status, "optimizing");
});

test("the watchdog re-attaches the panel when no DOM change follows", async (t) => {
  const { w, api } = await setup({ t, watchdogMs: 40 });
  api.host.remove();
  await sleep(200);
  assert.equal(w.document.querySelectorAll("#tepo-panel-host").length, 1);
});

test("a URL change on its own invalidates the old result", async (t) => {
  // Manual mode, so nothing re-optimizes after the navigation and the drop is visible.
  const { w, api, $, type } = await setup({
    t, watchdogMs: 40, stored: { tepoPanel: { mode: "manual" } },
    backend: (m) => ({ ok: true, data: result(m.prompt) }),
  });
  type(LONG_A);
  $("optimize").click();
  await sleep(20);
  assert.equal(api.state.status, "accepted");
  w.history.pushState({}, "", "/c/url-only-change");
  await sleep(200);
  assert.equal(api.state.result, null, "dropped when the conversation URL changes");
  assert.equal($("optimized").textContent, "—");
});

test("a panel left behind by an older copy of the script is removed, never duplicated", async (t) => {
  const { w, api } = await setup({ t });
  api.host.remove();
  const stale = w.document.createElement("div");
  stale.id = "tepo-panel-host";
  w.document.body.appendChild(stale);
  api.sync();
  const hosts = w.document.querySelectorAll("#tepo-panel-host");
  assert.equal(hosts.length, 1);
  assert.equal(hosts[0], api.host, "ours is the one left");
});

// ---------------------------------------------------------------------------
// States, and leaving ChatGPT alone
// ---------------------------------------------------------------------------

test("the panel names each state it passes through", async (t) => {
  const { $, type, api } = await setup({ t, backend: (m) => ({ ok: true, data: result(m.prompt) }) });
  assert.equal($("chip").textContent, "Listening");
  type(LONG_A);
  assert.equal($("chip").textContent, "Typing");
  await sleep(Math.round(DEBOUNCE / 3) + 15);
  assert.equal($("chip").textContent, "Waiting for pause");
  await sleep(DEBOUNCE + 40);
  assert.equal($("chip").textContent, "Optimized");
  type(LONG_A + " Edited.");
  assert.equal(api.state.status, "typing");
  $("modeManual").click();
  type(LONG_A + " Edited again.");
  assert.equal($("chip").textContent, "Prompt changed");
});

test("a screen with no composer says so instead of reading something else", async (t) => {
  const { api, $ } = await setup({ t, html: "<body><main><p>no composer on this screen</p></main></body>" });
  assert.equal(api.state.composer, null);
  assert.equal($("chip").textContent, "No composer found");
  assert.equal($("original").textContent, "—");
});

test("the ChatGPT message is never submitted, and the composer is untouched until Replace", async (t) => {
  const { w, api, $, type, composer } = await setup({ t, backend: (m) => ({ ok: true, data: result(m.prompt) }) });
  let submits = 0;
  let enters = 0;
  w.document.querySelector("form").addEventListener("submit", () => submits++);
  w.document.addEventListener("keydown", (e) => { if (e.key === "Enter") enters++; });
  type(LONG_A);
  await sleep(DEBOUNCE + 40);
  assert.equal(api.state.status, "accepted");
  assert.equal(composer().textContent, LONG_A, "composer unchanged while a result is shown");
  $("replace").click();
  assert.equal(composer().textContent, result(LONG_A).optimized_prompt);
  assert.equal(submits, 0, "never submitted");
  assert.equal(enters, 0, "no Enter key sent");
});
