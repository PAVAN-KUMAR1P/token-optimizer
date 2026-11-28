// The toolbar popup asks the content script whether the panel is live in this tab. If the
// loaded extension is stale (older than the version with the panel), nothing answers, which
// is what the popup reports. This is the no-DevTools way to tell those two cases apart.
const { test } = require("node:test");
const assert = require("node:assert/strict");
const { setup, LONG_A } = require("./harness.cjs");

test("a running panel answers the popup's ping with its version and state", async (t) => {
  const { ping } = await setup({ t });
  const r = ping();
  assert.equal(r.alive, true);
  assert.equal(r.version, "1.2.0");
  assert.equal(r.mounted, true);
  assert.equal(r.composer, true, "reports that it found the message box");
  assert.equal(r.status, "listening");
  assert.equal(r.chars, 0);
});

test("the ping reports the text length currently in the composer", async (t) => {
  const { ping, type } = await setup({ t });
  type(LONG_A);
  assert.equal(ping().chars, LONG_A.length);
});

test("the ping says so when no message box was found", async (t) => {
  const { ping } = await setup({ t, html: "<body><main><p>no composer here</p></main></body>" });
  const r = ping();
  assert.equal(r.alive, true);
  assert.equal(r.composer, false);
  assert.equal(r.status, "nocomposer");
});

test("unrelated messages are ignored", async (t) => {
  const { ping } = await setup({ t });
  assert.equal(ping({ type: "something:else" }), undefined);
  assert.equal(ping({}), undefined);
});
