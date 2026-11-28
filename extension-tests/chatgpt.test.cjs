// Tests for chrome-extension/chatgpt.js: panel, modes, debounce and stale-response guards.
// Run: npm test   (in extension-tests/)
const { test } = require("node:test");
const assert = require("node:assert/strict");
const { setup, result, sleep, DEBOUNCE, LONG_A, LONG_B, THEME_CSS } = require("./harness.cjs");

test("mounts one floating panel in a shadow root at the default position", async () => {
  const { w, api } = await setup();
  assert.equal(w.document.querySelectorAll("#tepo-panel-host").length, 1);
  assert.ok(api.root.getElementById("panel"));
  assert.equal(api.host.style.left, `${1024 - 360 - 24}px`);
  assert.equal(api.host.style.top, "80px");
});

test("restores saved position, minimized state and mode", async () => {
  const { api, $ } = await setup({ stored: { tepoPanel: { pos: { x: 100, y: 200 }, minimized: true, mode: "manual" } } });
  assert.equal(api.host.style.left, "100px");
  assert.equal(api.host.style.top, "200px");
  assert.ok($("panel").classList.contains("minimized"));
  assert.equal(api.state.mode, "manual");
});

test("live sync: typing in the composer shows in the panel", async () => {
  const { $, type } = await setup();
  type(LONG_A);
  assert.equal($("original").textContent, LONG_A);
});

test("auto mode waits for the debounce, then sends one request", async () => {
  const { type, optimizes, $ } = await setup();
  type(LONG_A);
  assert.equal(optimizes().length, 0);
  assert.match($("status").textContent, /Typing/);
  await sleep(Math.round(DEBOUNCE / 3) + 15);
  assert.match($("status").textContent, /stop typing/);
  assert.equal(optimizes().length, 0, "still nothing sent before the pause elapses");
  await sleep(DEBOUNCE + 40);
  assert.equal(optimizes().length, 1);
  assert.equal(optimizes()[0].prompt, LONG_A);
});

test("typing again before the debounce restarts it: only the final text is sent", async () => {
  const { type, optimizes } = await setup();
  type(LONG_A);
  await sleep(DEBOUNCE / 2);
  type(LONG_B);
  await sleep(DEBOUNCE / 2);
  assert.equal(optimizes().length, 0);
  await sleep(DEBOUNCE + 40);
  assert.equal(optimizes().length, 1);
  assert.equal(optimizes()[0].prompt, LONG_B);
});

test("typing during a request cancels it and its late response is ignored", async () => {
  const { type, optimizes, sent, pending, api } = await setup();
  type(LONG_A);
  await sleep(DEBOUNCE + 40);
  const first = optimizes()[0];
  type(LONG_B);
  assert.ok(sent.some((m) => m.type === "tepo:cancel" && m.id === first.id), "cancel sent for the old request");
  pending[0].resolve({ ok: true, data: result(LONG_A) }); // stale answer arrives late
  await sleep(10);
  assert.equal(api.state.result, null, "stale result must not be shown");
});

test("a response is ignored if the prompt changed without a new request (manual mode)", async () => {
  const { type, $, pending, api, w, composer } = await setup({ stored: { tepoPanel: { mode: "manual" } } });
  type(LONG_A);
  $("optimize").click();
  await sleep(5);
  // text changes but sync has not run yet (no input event)
  composer().replaceChildren(Object.assign(w.document.createElement("p"), { textContent: LONG_B }));
  pending[0].resolve({ ok: true, data: result(LONG_A) });
  await sleep(10);
  assert.equal(api.state.result, null);
});

test("accepted result: stats, replace, no re-optimize loop, undo", async () => {
  const { type, $, composer, optimizes, api } = await setup({ backend: (m) => ({ ok: true, data: result(m.prompt) }) });
  type(LONG_A);
  await sleep(DEBOUNCE + 40);
  assert.equal(api.state.status, "accepted");
  assert.equal($("sSaved").textContent, "2 (10.0%)");
  assert.equal($("sSim").textContent, "0.970");
  assert.equal($("replace").disabled, false);
  assert.match($("checksSummary").textContent, /all checks passed/);

  $("replace").click();
  assert.equal(composer().textContent, result(LONG_A).optimized_prompt);
  assert.equal(api.state.status, "applied");
  assert.equal($("replace").disabled, true, "cannot replace twice");
  assert.equal($("undo").hidden, false);
  await sleep(DEBOUNCE + 200);
  assert.equal(optimizes().length, 1, "replacing must not trigger another optimization");

  $("undo").click();
  assert.equal(composer().textContent, LONG_A);
  await sleep(DEBOUNCE + 200);
  assert.equal(optimizes().length, 1, "undo must not trigger another optimization");
});

test("replace is refused when the prompt changed after optimization", async () => {
  const { type, $, composer, api, w } = await setup({ backend: (m) => ({ ok: true, data: result(m.prompt) }) });
  type(LONG_A);
  await sleep(DEBOUNCE + 40);
  assert.equal($("replace").disabled, false);
  // user edits; the button is clicked before the panel has synced
  composer().replaceChildren(Object.assign(w.document.createElement("p"), { textContent: LONG_A + " Also add tests." }));
  $("replace").click();
  assert.equal(composer().textContent, LONG_A + " Also add tests.", "composer must not be overwritten");
  assert.equal(api.state.status, "stale");
});

test("an edited prompt marks the old result as outdated and disables replace", async () => {
  const { type, $, api } = await setup({ backend: (m) => ({ ok: true, data: result(m.prompt) }),
                                         stored: { tepoPanel: { mode: "manual" } } });
  type(LONG_A);
  $("optimize").click();
  await sleep(10);
  type(LONG_A + " More.");
  assert.equal(api.state.status, "stale");
  assert.ok($("optimized").classList.contains("outdated"));
  assert.equal($("replace").disabled, true);
});

test("rejected result: reasons shown, replace disabled, copy gives the original", async () => {
  const { type, $, w } = await setup({ backend: (m) => ({ ok: true, data: result(m.prompt, false) }) });
  type(LONG_A);
  await sleep(DEBOUNCE + 40);
  assert.match($("reasons").textContent, /negative instruction/);
  assert.equal($("replace").disabled, true);
  $("copy").click();
  await sleep(5);
  assert.equal(w.__copied, LONG_A);
});

test("manual mode never sends automatically; Optimize now does", async () => {
  const { type, $, optimizes } = await setup({ stored: { tepoPanel: { mode: "manual" } } });
  type(LONG_A);
  await sleep(DEBOUNCE + 60);
  assert.equal(optimizes().length, 0);
  $("optimize").click();
  await sleep(5);
  assert.equal(optimizes().length, 1);
});

test("switching to manual cancels a pending auto optimization", async () => {
  const { type, $, optimizes } = await setup();
  type(LONG_A);
  $("modeManual").click();
  await sleep(DEBOUNCE + 60);
  assert.equal(optimizes().length, 0);
});

test("short prompts are not sent in auto mode", async () => {
  const { type, optimizes, $ } = await setup();
  type("hi there");
  await sleep(DEBOUNCE + 60);
  assert.equal(optimizes().length, 0);
  assert.match($("status").textContent, /at least/);
});

test("backend errors are shown", async () => {
  const { type, $, api } = await setup({ backend: () => ({ ok: false, error: "Cannot reach the optimizer backend." }) });
  type(LONG_A);
  await sleep(DEBOUNCE + 40);
  assert.equal(api.state.status, "error");
  assert.match($("status").textContent, /Cannot reach/);
});

test("drag moves the panel, clamps to the screen and saves; reset restores default", async () => {
  const { w, $, api, data } = await setup();
  const ev = (type, x, y) => new w.MouseEvent(type, { bubbles: true, clientX: x, clientY: y, button: 0 });
  $("bar").dispatchEvent(ev("pointerdown", 700, 90));
  w.dispatchEvent(ev("pointermove", 300, 300));
  w.dispatchEvent(ev("pointerup", 300, 300));
  assert.equal(api.host.style.left, `${300 - (700 - 640)}px`);
  assert.equal(api.host.style.top, `${300 - 10}px`);
  await sleep(150);
  assert.deepEqual(JSON.parse(JSON.stringify(data.tepoPanel.pos)), { x: 240, y: 290 });

  $("bar").dispatchEvent(ev("pointerdown", 250, 300));
  w.dispatchEvent(ev("pointermove", -5000, 99999));
  w.dispatchEvent(ev("pointerup", 0, 0));
  assert.equal(api.host.style.left, "0px");
  assert.equal(api.host.style.top, `${768 - 40}px`);

  $("reset").click();
  assert.equal(api.host.style.left, `${1024 - 360 - 24}px`);
  assert.equal(api.host.style.top, "80px");
});

test("minimize and expand, persisted", async () => {
  const { $, data } = await setup();
  $("toggle").click();
  assert.ok($("panel").classList.contains("minimized"));
  await sleep(150);
  assert.equal(data.tepoPanel.minimized, true);
  $("toggle").click();
  assert.ok(!$("panel").classList.contains("minimized"));
});

test("finds a re-rendered composer (ChatGPT navigation)", async () => {
  const { w, $, api } = await setup();
  w.document.querySelector("form").remove();
  const form = w.document.createElement("form");
  form.innerHTML = `<div id="prompt-textarea" class="ProseMirror" contenteditable="true"><p>${LONG_B}</p></div>`;
  w.document.querySelector("main").appendChild(form);
  await sleep(250); // MutationObserver + sync throttle
  assert.equal($("original").textContent, LONG_B);
  assert.equal(api.state.composer, w.document.getElementById("prompt-textarea"));
});

test("the panel is a small fixed box, never a full-page element", async () => {
  const { api, $ } = await setup();
  const s = api.host.style;
  assert.equal(s.position, "fixed");
  assert.equal(s.width, "360px");
  assert.equal(s.maxWidth, "calc(100vw - 16px)");
  assert.equal(s.maxHeight, "calc(100vh - 40px)");
  // sizing must not depend on panel.css, which ChatGPT's CSP blocks as a <link>
  assert.equal(api.root.querySelector("link"), null, "no <link> stylesheet is used");
  assert.match($("baseCss").textContent, /\.panel \{[^}]*width: 100%/);
});

test("panel.css is fetched and added as a <style> element", async () => {
  const { api, $, w } = await setup();
  assert.equal(w.__fetched, "chrome-extension://test/panel.css");
  assert.equal($("themeCss").textContent, THEME_CSS);
  // the theme comes after the base rules so it can override them
  const styles = [...api.root.querySelectorAll("style")].map((s) => s.id);
  assert.deepEqual(styles, ["baseCss", "themeCss"]);
});

test("a blocked panel.css still leaves a small, usable panel", async () => {
  const { api, $, type } = await setup({ themeCss: null });
  assert.equal($("themeCss").textContent, "");
  assert.equal(api.host.style.width, "360px");
  type(LONG_A);
  assert.equal($("original").textContent, LONG_A, "panel still works without the theme");
});

test("minimizing shrinks the host to fit, expanding restores the width", async () => {
  const { api, $ } = await setup();
  $("toggle").click();
  assert.equal(api.host.style.width, "auto");
  $("toggle").click();
  assert.equal(api.host.style.width, "360px");
});

test("the panel re-attaches itself if ChatGPT removes it", async () => {
  const { w, api, $, type } = await setup();
  api.host.remove();
  assert.equal(w.document.getElementById("tepo-panel-host"), null);
  w.document.querySelector("main").appendChild(w.document.createElement("div")); // triggers the observer
  await sleep(250);
  assert.equal(w.document.querySelectorAll("#tepo-panel-host").length, 1, "re-attached exactly once");
  type(LONG_A);
  assert.equal($("original").textContent, LONG_A, "still synced after re-attaching");
});
