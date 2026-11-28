// Tests for chrome-extension/background.js with a fake fetch and chrome API.
const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const SRC = fs.readFileSync(path.join(__dirname, "..", "chrome-extension", "background.js"), "utf8");

function load(fetchImpl, stored = {}) {
  let listener;
  const ctx = {
    chrome: {
      runtime: { onMessage: { addListener: (f) => (listener = f) } },
      storage: { local: { get: (k) => Promise.resolve({ [k]: stored[k] }) } },
    },
    fetch: fetchImpl, AbortController, AbortSignal, setTimeout, clearTimeout, JSON, Promise, Map, String, Array,
  };
  vm.runInNewContext(SRC, ctx);
  const send = (msg) => new Promise((resolve) => {
    const async = listener(msg, {}, resolve);
    if (async !== true) { /* sync responses already resolved */ }
  });
  return { send };
}

const json = (status, body) => ({ ok: status < 400, status, json: () => Promise.resolve(body) });

test("optimize posts to the backend and returns the response", async () => {
  let call;
  const { send } = load((url, init) => { call = { url, init }; return Promise.resolve(json(200, { accepted: true })); });
  const r = await send({ type: "tepo:optimize", id: "a", prompt: "Explain DNS." });
  assert.deepEqual(JSON.parse(JSON.stringify(r)), { ok: true, data: { accepted: true } });
  assert.equal(call.url, "http://127.0.0.1:8000/api/optimize");
  assert.equal(JSON.parse(call.init.body).prompt, "Explain DNS.");
});

test("uses the backend URL saved in settings", async () => {
  let url;
  const { send } = load((u) => { url = u; return Promise.resolve(json(200, {})); }, { backendUrl: "http://localhost:9000/" });
  await send({ type: "tepo:optimize", id: "a", prompt: "x" });
  assert.equal(url, "http://localhost:9000/api/optimize");
});

test("validation errors are passed through readably", async () => {
  const { send } = load(() => Promise.resolve(json(422, { detail: [{ msg: "Prompt must not be empty." }] })));
  const r = await send({ type: "tepo:optimize", id: "a", prompt: " " });
  assert.equal(r.ok, false);
  assert.equal(r.error, "Prompt must not be empty.");
});

test("network failure gives a clear message", async () => {
  const { send } = load(() => Promise.reject(new TypeError("Failed to fetch")));
  const r = await send({ type: "tepo:optimize", id: "a", prompt: "x" });
  assert.match(r.error, /Cannot reach/);
});

test("cancel aborts the in-flight request", async () => {
  const { send } = load((_u, init) => new Promise((_res, rej) => {
    init.signal.addEventListener("abort", () => rej(new Error("aborted")));
  }));
  const pending = send({ type: "tepo:optimize", id: "req-1", prompt: "x" });
  await new Promise((r) => setTimeout(r, 5));
  const c = await send({ type: "tepo:cancel", id: "req-1" });
  assert.equal(c.cancelled, true);
  assert.deepEqual(JSON.parse(JSON.stringify(await pending)), { ok: false, aborted: true });
});

test("health reports offline when the backend is down", async () => {
  const { send } = load(() => Promise.reject(new TypeError("Failed to fetch")));
  const r = await send({ type: "tepo:health" });
  assert.equal(r.ok, false);
});

test("ignores messages from other extensions' formats", () => {
  const { send } = load(() => Promise.resolve(json(200, {})));
  // listener returns false synchronously and never calls sendResponse
  let called = false;
  const res = new Promise((resolve) => setTimeout(() => resolve(called), 20));
  send({ type: "other:thing" }).then(() => (called = true));
  return res.then((c) => assert.equal(c, false));
});
