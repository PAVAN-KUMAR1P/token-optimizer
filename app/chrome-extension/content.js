// Injected into the active tab only when the popup asks (activeTab + scripting).
// Reads the selected text or the focused prompt box, and can replace it later.
// Guarded so that injecting twice does not register two listeners.
(() => {
  if (window.__tepoContentLoaded) return;
  window.__tepoContentLoaded = true;

  // Remembered by getPrompt so replacePrompt writes back to the same place.
  let target = null;

  const isTextField = (el) =>
    el instanceof HTMLTextAreaElement ||
    (el instanceof HTMLInputElement && /^(text|search|url|email)?$/i.test(el.type));

  const isEditable = (el) =>
    !!el && (el.isContentEditable === true ||
             ["", "true", "plaintext-only"].includes((el.getAttribute && el.getAttribute("contenteditable")) ?? "-"));

  // Outermost contenteditable element containing node (the editor itself, not an inner paragraph).
  function editableRoot(node) {
    let el = node && node.nodeType === Node.TEXT_NODE ? node.parentElement : node;
    let root = null;
    while (el && el !== document.body) {
      if (isEditable(el)) root = el;
      el = el.parentElement;
    }
    return root;
  }

  function getPrompt() {
    const active = document.activeElement;

    if (isTextField(active)) {
      const { selectionStart: s, selectionEnd: e, value } = active;
      const hasSel = s !== null && e !== null && e > s;
      target = { kind: "field", el: active, start: hasSel ? s : 0, end: hasSel ? e : value.length };
      return { text: hasSel ? value.slice(s, e) : value, source: hasSel ? "selected text in input" : "focused input", replaceable: true };
    }

    const sel = window.getSelection();
    const root = editableRoot(sel && sel.rangeCount ? sel.anchorNode : null) || editableRoot(active);
    if (root) {
      const range = sel && sel.rangeCount && !sel.isCollapsed && root.contains(sel.anchorNode) ? sel.getRangeAt(0).cloneRange() : null;
      target = { kind: "editable", el: root, range };
      return { text: range ? range.toString() : root.innerText, source: range ? "selected text in editor" : "focused editor", replaceable: true };
    }

    if (sel && !sel.isCollapsed) {
      target = null;
      return { text: sel.toString(), source: "page selection (read-only)", replaceable: false };
    }

    target = null;
    return { text: "", source: "", replaceable: false };
  }

  function setNativeValue(el, value) {
    // Frameworks such as React track the value property; use the prototype setter so they notice.
    const proto = el instanceof HTMLTextAreaElement ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
    Object.getOwnPropertyDescriptor(proto, "value").set.call(el, value);
    el.dispatchEvent(new Event("input", { bubbles: true }));
  }

  function replacePrompt(text) {
    if (!target || !target.el.isConnected) return { ok: false, error: "The original text box is no longer on the page." };

    if (target.kind === "field") {
      const { el, start, end } = target;
      setNativeValue(el, el.value.slice(0, start) + text + el.value.slice(end));
      el.focus();
      el.setSelectionRange(start, start + text.length);
      return { ok: true };
    }

    // contenteditable editors (e.g. chat apps): select the old text and insert through the
    // browser's editing pipeline so the editor's own state is updated.
    const { el, range } = target;
    el.focus();
    const sel = window.getSelection();
    sel.removeAllRanges();
    if (range) {
      sel.addRange(range);
    } else {
      const all = document.createRange();
      all.selectNodeContents(el);
      sel.addRange(all);
    }
    let ok = false;
    try {
      ok = typeof document.execCommand === "function" && document.execCommand("insertText", false, text);
    } catch {
      ok = false;
    }
    if (!ok) {
      // Fallback for pages that block execCommand
      if (range) {
        range.deleteContents();
        range.insertNode(document.createTextNode(text));
      } else {
        el.textContent = text;
      }
      el.dispatchEvent(new InputEvent("input", { bubbles: true, data: text, inputType: "insertText" }));
    }
    return { ok: true };
  }

  chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
    try {
      if (msg && msg.type === "tepo:getPrompt") sendResponse(getPrompt());
      else if (msg && msg.type === "tepo:replacePrompt") sendResponse(replacePrompt(String(msg.text ?? "")));
    } catch (err) {
      sendResponse({ ok: false, error: String(err && err.message ? err.message : err) });
    }
  });
})();
