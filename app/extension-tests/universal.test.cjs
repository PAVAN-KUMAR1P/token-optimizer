// Tests for the universal panel: site name, opening on prompt focus, and the resize grip.
const test = require("node:test");
const assert = require("node:assert/strict");
const { setup, sleep } = require("./harness.cjs");

test("uses the site name in the Replace button", async (t) => {
  const { $ } = await setup({ t });
  assert.equal($("replace").textContent, "Replace in ChatGPT");
});

test("a panel minimized on load opens when the prompt box is focused, a user minimize does not", async (t) => {
  const { w, api, $, composer } = await setup({ t });
  $("toggle").click();                                 // user minimizes
  assert.ok($("panel").classList.contains("minimized"));
  composer().dispatchEvent(new w.FocusEvent("focusin", { bubbles: true }));
  await sleep(20);
  assert.ok($("panel").classList.contains("minimized"), "user minimize is respected");
  $("toggle").click();                                 // user expands again
  assert.ok(!$("panel").classList.contains("minimized"));
});

test("the grip resizes the panel, size is saved and restored, double-click resets", async (t) => {
  const { w, api, $, data } = await setup({ t });
  const grip = $("grip");
  assert.ok(grip);
  const ev = (type, x, y) => new w.MouseEvent(type, { bubbles: true, clientX: x, clientY: y, button: 0 });
  grip.dispatchEvent(Object.assign(ev("pointerdown", 100, 100)));
  w.dispatchEvent(ev("pointermove", 200, 400));
  w.dispatchEvent(ev("pointerup", 200, 400));
  assert.equal(api.host.style.width, "460px");
  assert.ok($("panel").style.height.endsWith("px"));
  await sleep(150);
  assert.equal(data.tepoPanel.size.w, 460);

  const again = await setup({ t, stored: { tepoPanel: { size: { w: 500, h: 420 } } } });
  await sleep(50);
  assert.equal(again.api.host.style.width, "500px");
  assert.equal(again.$("panel").style.height, "420px");

  grip.dispatchEvent(new w.MouseEvent("dblclick", { bubbles: true }));
  assert.equal(api.host.style.width, "360px");
  assert.equal($("panel").style.height, "");
});

test("width is clamped to the allowed range", async (t) => {
  const { w, api, $ } = await setup({ t });
  const ev = (type, x) => new w.MouseEvent(type, { bubbles: true, clientX: x, clientY: 0, button: 0 });
  $("grip").dispatchEvent(ev("pointerdown", 500));
  w.dispatchEvent(ev("pointermove", 0));
  w.dispatchEvent(ev("pointerup", 0));
  assert.equal(api.host.style.width, "300px");
});

test("a panel restored minimized opens when the prompt box is focused", async (t) => {
  const { w, $, composer } = await setup({ t, stored: { tepoPanel: { minimized: true } } });
  await sleep(50);
  assert.ok($("panel").classList.contains("minimized"));
  composer().dispatchEvent(new w.FocusEvent("focusin", { bubbles: true }));
  await sleep(20);
  assert.ok(!$("panel").classList.contains("minimized"));
});
