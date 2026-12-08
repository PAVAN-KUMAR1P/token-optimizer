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

- Click the toolbar icon to show or hide the floating panel. It works on any web page; on other sites it reads the text box you type in.
- On the chat sites it also opens by itself when you click into the prompt box (unless you minimized it).
- It reads your prompt live as you type; **Replace in …** writes the result back into the prompt bar.
- Drag the header to move it; drag the bottom-right grip to resize; double-click the grip to reset the size; ↺ resets the position.
- Goal: ⚡ Shortest, ⚖️ Balanced, 🚀 Enhance. Role: auto-detect or fixed. Auto runs 2 s after you stop typing; Manual waits for the button.
- **Replace** writes the result into the prompt box; **Undo** brings your text back.

Settings (backend URL, goal, role) are on the extension's Options page: right-click the toolbar icon → Options.

## Files
| File | Purpose |
|---|---|
| `manifest.json` | MV3 manifest, site list, icons |
| `background.js` | Talks to the backend (the panel and popup go through it) |
| `panel.js`, `panel.css` | Floating panel (Shadow DOM) on chat sites |
| `popup.html`, `popup.js`, `styles.css` | Options page |
| `content.js` | Injected by the popup to read/replace text on any page |
| `icons/` | Extension icons |

Tests: `cd ../extension-tests && npm test`.
