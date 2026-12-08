# TEPO Chrome extension

Shortens or enhances the prompt you are typing, using the local TEPO backend
(`http://127.0.0.1:8000`, started by `start.bat`).

## Install
1. Start the backend.
2. Open `chrome://extensions`, turn on **Developer mode**, click **Load unpacked**, pick this folder.
3. After editing files here, click the reload icon on the extension card and refresh open chat tabs.

## Floating panel
Runs on ChatGPT, Claude, Gemini, AI Studio, Copilot, Perplexity, DeepSeek, Grok, Le Chat,
Poe, HuggingChat and Meta AI (list: `manifest.json` → `content_scripts.matches`).

- Click into the site's prompt box and the panel opens (unless you minimized it yourself).
- Drag the header to move it; drag the bottom-right grip to resize; double-click the grip to reset the size; ↺ resets the position.
- Goal: ⚡ Shortest, ⚖️ Balanced, 🚀 Enhance. Role: auto-detect or fixed. Auto runs 2 s after you stop typing; Manual waits for the button.
- **Replace** writes the result into the prompt box; **Undo** brings your text back.

The toolbar popup works on any page (selected text or the focused box) and shares the goal and role settings.

## Files
| File | Purpose |
|---|---|
| `manifest.json` | MV3 manifest, site list, icons |
| `background.js` | Talks to the backend (the panel and popup go through it) |
| `panel.js`, `panel.css` | Floating panel (Shadow DOM) on chat sites |
| `popup.html`, `popup.js`, `styles.css` | Toolbar popup |
| `content.js` | Injected by the popup to read/replace text on any page |
| `icons/` | Extension icons |

Tests: `cd ../extension-tests && npm test`.
