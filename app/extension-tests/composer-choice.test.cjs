// ChatGPT ships two composers in one page: the desktop one and a hidden mobile textarea
// (#mobile-composer-prompt), hidden by CSS class rather than by an attribute. Reading the
// hidden one would show an empty prompt while the user types in the visible one.
// Observed on the real chatgpt.com during browser testing.
const { test } = require("node:test");
const assert = require("node:assert/strict");
const { setup } = require("./harness.cjs");

// jsdom has no layout, so sizes are stubbed to say which element is on screen.
const layout = (w, el, visible) => {
  el.getBoundingClientRect = () => ({ width: visible ? 320 : 0, height: visible ? 40 : 0,
                                      top: 0, left: 0, right: 0, bottom: 0 });
};

const TWO_COMPOSERS = `<body><main>
  <form>
    <textarea id="mobile-composer-prompt"></textarea>
    <div id="prompt-textarea" class="ProseMirror" contenteditable="true"><p></p></div>
  </form>
</main></body>`;

test("the visible composer is chosen over a hidden one earlier in the DOM", async (t) => {
  const { w, api } = await setup({ t, html: TWO_COMPOSERS });
  const mobile = w.document.getElementById("mobile-composer-prompt");
  const desktop = w.document.getElementById("prompt-textarea");
  layout(w, mobile, false);     // hidden by a CSS class, as on the real site
  layout(w, desktop, true);
  assert.equal(api.findComposer(), desktop);
});

test("the hidden desktop composer is skipped in favour of the visible mobile one", async (t) => {
  const { w, api } = await setup({ t, html: TWO_COMPOSERS });
  const mobile = w.document.getElementById("mobile-composer-prompt");
  const desktop = w.document.getElementById("prompt-textarea");
  layout(w, mobile, true);      // narrow window: the mobile composer is the real one
  layout(w, desktop, false);
  assert.equal(api.findComposer(), mobile);
});

test("with no layout information, selector priority still decides", async (t) => {
  // Every element reports 0x0 here, which is also what a test DOM reports.
  const { w, api } = await setup({ t, html: TWO_COMPOSERS });
  assert.equal(api.findComposer(), w.document.getElementById("prompt-textarea"));
});

test("the focused composer wins over a visible one", async (t) => {
  const { w, api } = await setup({ t, html: TWO_COMPOSERS });
  const mobile = w.document.getElementById("mobile-composer-prompt");
  layout(w, w.document.getElementById("prompt-textarea"), true);
  mobile.focus();
  assert.equal(api.findComposer(), mobile, "the box the user is typing in is the prompt");
});

test("typing in the visible composer is mirrored, not the hidden one's empty text", async (t) => {
  const { w, api, $ } = await setup({ t, html: TWO_COMPOSERS });
  const mobile = w.document.getElementById("mobile-composer-prompt");
  const desktop = w.document.getElementById("prompt-textarea");
  layout(w, mobile, false);
  layout(w, desktop, true);
  const text = "Explain five differences between SQL and NoSQL in a table for beginners.";
  desktop.replaceChildren(Object.assign(w.document.createElement("p"), { textContent: text }));
  desktop.dispatchEvent(new w.InputEvent("input", { bubbles: true }));
  assert.equal($("original").textContent, text);
  assert.equal(api.state.composer, desktop);
});
