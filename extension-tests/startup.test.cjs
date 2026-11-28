// The panel must appear even when the things it depends on are unavailable. A panel that
// never mounts leaves nothing to diagnose, which is exactly what used to happen when
// chrome.storage was slow or rejected.
const { test } = require("node:test");
const assert = require("node:assert/strict");
const { setup } = require("./harness.cjs");

const mounted = (w) => w.document.querySelectorAll("#tepo-panel-host").length;

test("the panel mounts before any saved settings arrive", async (t) => {
  const { w, api, logs } = await setup({ t });
  assert.equal(mounted(w), 1);
  assert.equal(api.host.style.position, "fixed");
  assert.equal(api.host.style.width, "360px");
  assert.match(logs.join("\n"), /\[TEPO\] panel mounted/);
});

test("the panel still mounts when chrome.storage rejects", async (t) => {
  const { w, api, logs, $ } = await setup({ t, storageFails: "reject" });
  assert.equal(mounted(w), 1, "visible despite the storage failure");
  assert.equal(api.host.style.left, `${1024 - 360 - 24}px`, "falls back to the default position");
  assert.match(logs.join("\n"), /saved settings unavailable/);
  assert.equal($("chip").textContent, "Listening", "and it is working");
});

test("the panel still mounts when chrome.storage throws", async (t) => {
  const { w, logs } = await setup({ t, storageFails: "throw" });
  assert.equal(mounted(w), 1);
  assert.match(logs.join("\n"), /chrome.storage unavailable/);
});

test("the panel still mounts when panel.css is blocked", async (t) => {
  const { w, api } = await setup({ t, themeCss: null });
  assert.equal(mounted(w), 1);
  assert.equal(api.host.style.width, "360px");
});

test("an unreachable background worker is reported on the panel, not hidden", async (t) => {
  const { w, api, $, logs } = await setup({ t, health: null });
  assert.equal(mounted(w), 1);
  assert.equal(api.state.status, "error");
  assert.match($("status").textContent, /Reload the extension/);
  assert.match(logs.join("\n"), /background worker unreachable/);
});

test("an offline backend is reported on the panel", async (t) => {
  const { api, $ } = await setup({ t, health: { ok: false } });
  assert.equal(api.state.status, "error");
  assert.match($("status").textContent, /backend is offline/);
});

test("saved position, mode and minimized state are applied once they load", async (t) => {
  const { api, $ } = await setup({ t, stored: { tepoPanel: { pos: { x: 60, y: 90 }, minimized: true, mode: "manual" } } });
  assert.equal(api.host.style.left, "60px");
  assert.equal(api.host.style.top, "90px");
  assert.ok($("panel").classList.contains("minimized"));
  assert.equal(api.state.mode, "manual");
});

test("the panel mounts when the script runs before <body> exists", async (t) => {
  // document_idle normally guarantees a body; this covers the early-injection case.
  const { w } = await setup({ t, html: "<html><head><title>loading</title></head></html>" });
  assert.equal(mounted(w), 1);
});
