// Tests for chrome-extension/content.js (used by the toolbar popup on any page).
const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { JSDOM } = require("jsdom");

const SRC = fs.readFileSync(path.join(__dirname, "..", "chrome-extension", "content.js"), "utf8");

function setup(html) {
  const dom = new JSDOM(`<body>${html}</body>`, { runScripts: "outside-only" });
  let listener;
  dom.window.chrome = { runtime: { onMessage: { addListener: (f) => (listener = f) } } };
  dom.window.eval(SRC);
  dom.window.eval(SRC); // injected twice: must stay single
  const send = (msg) => { let out; listener(msg, null, (r) => (out = r)); return out; };
  return { w: dom.window, d: dom.window.document, send };
}

test("reads and replaces a whole textarea, firing one input event", () => {
  const { d, send } = setup('<textarea id="t">Please explain DNS in detail.</textarea>');
  const t = d.getElementById("t");
  let inputs = 0;
  t.addEventListener("input", () => inputs++);
  t.focus();
  const r = send({ type: "tepo:getPrompt" });
  assert.equal(r.text, "Please explain DNS in detail.");
  assert.equal(r.replaceable, true);
  assert.equal(send({ type: "tepo:replacePrompt", text: "Explain DNS in detail." }).ok, true);
  assert.equal(t.value, "Explain DNS in detail.");
  assert.equal(inputs, 1);
});

test("replaces only the selected part of a textarea", () => {
  const { d, send } = setup('<textarea id="t">KEEP. Please explain DNS. KEEP</textarea>');
  const t = d.getElementById("t");
  t.focus();
  t.setSelectionRange(6, 25);
  assert.equal(send({ type: "tepo:getPrompt" }).text, "Please explain DNS.");
  send({ type: "tepo:replacePrompt", text: "Explain DNS." });
  assert.equal(t.value, "KEEP. Explain DNS. KEEP");
});

test("reads and replaces a contenteditable editor", () => {
  const { d, send } = setup('<div id="e" contenteditable="true"><p>Please write a haiku about rain.</p></div>');
  const e = d.getElementById("e");
  e.focus();
  const r = send({ type: "tepo:getPrompt" });
  assert.equal(r.replaceable, true);
  assert.equal(send({ type: "tepo:replacePrompt", text: "Write a haiku about rain." }).ok, true);
  assert.equal(e.textContent, "Write a haiku about rain.");
});

test("plain page selection is read-only", () => {
  const { d, w, send } = setup('<p id="p">Explain binary search in Python.</p>');
  const range = d.createRange();
  range.selectNodeContents(d.getElementById("p"));
  w.getSelection().addRange(range);
  const r = send({ type: "tepo:getPrompt" });
  assert.equal(r.text, "Explain binary search in Python.");
  assert.equal(r.replaceable, false);
  assert.equal(send({ type: "tepo:replacePrompt", text: "x" }).ok, false);
});

test("nothing selected returns empty text", () => {
  const { send } = setup("<p>hi</p>");
  assert.equal(send({ type: "tepo:getPrompt" }).text, "");
});
