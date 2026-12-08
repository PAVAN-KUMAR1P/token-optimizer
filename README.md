# Token-Efficient Prompt Optimizer

Shortens or enhances prompts with two fine-tuned `google/flan-t5-base` models and a role classifier, then checks every result for lost meaning. A result is kept only if it passes every check and meets its mode's rule. Otherwise the original prompt is returned with the reasons.

The project has four parts: the trained models, a FastAPI backend, a React dashboard and a Chrome extension. It runs locally on a CPU and needs no external API.

> **Status:** working application on the Plan 2 models (trained 8 Dec 2026). On their own, seq2seq models often weaken or drop requirements; the validation layer catches most of these losses but not all (see [Known limitations](#known-limitations)). Training reports, figures and metrics are in [models/trained_models/](models/trained_models/); the plan is [docs/plan2.md](docs/plan2.md) and the product requirements [docs/PRD.md](docs/PRD.md).

## Modes and roles

| Mode | Model | Rule to accept a result |
|---|---|---|
| ⚡ **Token-efficient** | compress model, `level=strong` | saves at least 15% of tokens, similarity ≥ 0.85, every check passes |
| ⚖️ **Balanced** (default) | compress model, `level=light` | saves at least 1 token, similarity ≥ 0.90, every check passes |
| 🚀 **Performance** | enhance model | rewrites the prompt and adds role guidelines; at most 3× longer, similarity ≥ 0.70 |

**Role** is one of developer, student, writer, researcher, business or general. Pick it yourself, or leave it on **Auto-detect**: the role classifier (MiniLM + logistic regression, v2) predicts it from the prompt. The role is passed to the model, so the compressor keeps what matters for that role and the enhancer adds role-specific guidance.

## How it works

```mermaid
flowchart LR
    A[Prompt + mode + role] --> R0{Role = auto?}
    R0 -- yes --> RC[Role classifier v2]
    R0 -- no --> M
    RC --> M{Mode}
    M -- Token-efficient / Balanced --> C[Rule-based pre-clean<br/>+ compress model: 4 candidates]
    M -- Performance --> E[Enhance model: 4 rewrites<br/>+ role guidelines]
    C --> G[tiktoken counts<br/>MiniLM similarity<br/>9 rule checks<br/>mode rule]
    E --> G
    G --> H{A candidate passes?}
    H -- yes --> I[Return it]
    H -- no --> O[Return original + reasons]
```

1. **Role:** your choice, or the classifier's prediction ([role_classifier.py](backend/app/models/role_classifier.py)).
2. **Pre-clean** (compress modes) removes greetings, "Please", "Can you", duplicate sentences and wordy phrases ([rules.py](backend/app/services/rules.py)). The cleaned text also competes as a candidate.
3. **Generation** ([generator.py](backend/app/models/generator.py)):
   - Compress model input: `compress [level=<light|strong>] [role=<role>]: <prompt>`. Prompts over 384 T5 tokens are split at sentence boundaries. Prompts with line breaks are returned unchanged in the compress modes, because the model would flatten them.
   - Enhance model input: `enhance [role=<role>]: <prompt>`, with line breaks written as `||`. It loads on the first Performance request.
   - A model is skipped for text containing characters its tokenizer deletes (`{ } < \ ^ ~` and backtick).
4. **Each candidate is checked** against the *original* prompt ([rule_validator.py](backend/app/services/rule_validator.py)):

   | Check | Catches |
   |---|---|
   | Intent | MiniLM cosine similarity below the mode's threshold, or the main task missing |
   | Requirements | An instruction sentence mostly absent |
   | Constraints | Lost limits ("under 250 words"), conditions ("if …") and restrictions ("only …") |
   | Technical terms | Lost languages, algorithms, identifiers and names |
   | Numbers | Missing or invented numbers ("five" and "5" count as equal) |
   | Negative instructions | A "Do not" that is lost or weakened to ", not X" or "avoid X" |
   | Output format | JSON, table, bullet points, numbered list, email, … |
   | Tone and style | simple, detailed, polite, neutral, beginner-friendly, … |
   | Missing information | Summary of everything above |

   For Performance, similarity is measured on the rewritten prompt without its `Guidelines:` block.
5. **Acceptance** ([prompt_optimizer.py](backend/app/services/prompt_optimizer.py)): compress modes return the accepted candidate that saves the most tokens; Performance returns the model's top-ranked accepted rewrite.

The semantic score alone is not enough. MiniLM rated "Write Python code **using** recursion" at 0.925 similarity to "… **without** using recursion", the same score as a faithful paraphrase. This is why the explicit rule checks exist.

## Results

From notebook 04 (`models/trained_models/04_evaluate_all/`): 391 test prompts (200 BPO, 200 real WildChat prompts, 40 Phase 11 prompts, single-line only), role detected by classifier v2.

| Mode | Accepted | Token change (accepted) | Mean reduction, accepted | Top-1 candidate passes checks | CPU median / p90 |
|---|---|---|---|---|---|
| ⚡ Token-efficient | 65.2% | −7.0 tokens | 31.6% | 83.1% | 1.6 s / 4.4 s |
| ⚖️ Balanced | 81.3% | −3.5 tokens | 14.2% | 90.0% | 1.4 s / 3.7 s |
| 🚀 Performance | 62.2% | +22.9 tokens | (adds guidance) | 93.3% | 4.8 s / 7.2 s |

- Token-efficient beats the previous single compression model on the same prompts: 65% vs 48% accepted, 31.6% vs 26.3% saved on accepted prompts.
- **Role detection:** classifier v2 is 0.54 accurate on held-out hand-labelled real prompts (v1: 0.355), and 0.51 against notebook 04's automatic labels (v1: 0.40).
- Notebook 04 met 3 of its 6 plan targets. Per-role and per-source tables are in its [report](models/trained_models/04_evaluate_all/report.md).

These are automatic checks, not human verdicts: an accepted result can still lose a detail the rules miss.

## Project structure

```
aiml/
├── README.md                        this file
├── start.bat, stop.bat              start / stop backend and dashboard on Windows
├── requirements.txt                 notebook / training packages
├── docs/                            PRD, plan2, implementation log
├── app/
│   ├── frontend/                    React + TypeScript dashboard (Vite)
│   ├── chrome-extension/            Manifest V3 extension (ChatGPT panel + toolbar popup)
│   └── extension-tests/             Node tests for the extension
├── backend/                         FastAPI app (app/), pytest suite (tests/), evaluation (eval/)
├── notebooks/
│   ├── kaggle/                      Plan 2 Kaggle notebooks 01–04 (+ tepo-assets)
│   └── laptop/                      Plan 2 laptop notebooks 01–04, 01b (+ generators)
├── data/                            raw/ training inputs, role_labels/ (hand-labelled roles)
└── models/
    └── trained_models/              models 01–04 used by the backend, with figures, metrics, reports
```

## Setup

Tested on Windows 11 with Python 3.14.2, Node.js 24.12, an Intel Core Ultra 5 125H and 16 GB RAM.

### 1. Python environment

```powershell
python -m venv "$env:USERPROFILE\.venvs\aiml"
& "$env:USERPROFILE\.venvs\aiml\Scripts\Activate.ps1"

pip install torch                     # CPU build; for NVIDIA or Intel Arc see pytorch.org
pip install -r backend\requirements.txt
```

Keeping the virtual environment outside OneDrive avoids syncing several gigabytes of packages.

### 2. Models

The backend loads three models from `models/trained_models/` (the weights are not in git):

| Model | Folder | Setting |
|---|---|---|
| Compress (Token-efficient, Balanced) | `02_compress_model/model/` | `TEPO_COMPRESS_DIR` |
| Enhance (Performance) | `03_enhance_model/model/` | `TEPO_ENHANCE_DIR` |
| Role classifier v2 | `01_persona_classifier/model/persona_classifier.joblib` | `TEPO_CLASSIFIER_PATH` |

If they are missing, train them with the notebooks in `notebooks/laptop/` (see [Model training](#model-training)) and archive each run with `python models/trained_models/archive_run.py <notebook>`. On first start, sentence-transformers downloads `all-MiniLM-L6-v2` (about 90 MB) unless it is already cached.

### 3. Frontend

```powershell
cd approntend
npm install
```

## Run

**Quick start (Windows):** double-click `start.bat` in the project folder.
- It opens a "TEPO Backend" window and a "TEPO Frontend" window, waits until the models are loaded (up to 10 minutes, showing progress), then opens the dashboard.
- On the first run it also installs the frontend packages.
- `start.bat nobrowser` skips opening the browser.
- If a server is already running, it is reused rather than started twice.

Double-click `stop.bat` to stop both servers and close their windows. It frees ports 8000 and 5173 and is safe to run when nothing is running.

Both scripts expect the virtual environment at `%USERPROFILE%\.venvs\aiml`; set `TEPO_PYTHON` to use a different Python.

To start the servers by hand instead:

**Backend** (terminal 1):
```powershell
cd backend
uvicorn app.main:app --host 127.0.0.1 --port 8000
```
The backend answers only after the compress model, MiniLM and the role classifier have loaded. This usually takes 10–20 s, but a cold start (for example, after a reboot) can take much longer. Check that it is ready at http://127.0.0.1:8000/api/health, and see the interactive API docs at http://127.0.0.1:8000/docs.

**Frontend** (terminal 2):
```powershell
cd approntend
npm run dev
```
Open http://localhost:5173. Vite forwards `/api` requests to the backend. If the backend is not answering yet, the dashboard shows "Backend starting…" and checks again every 3 seconds, so no refresh is needed. A `502` during this time means nothing is listening on port 8000 yet.

**Chrome extension:**
1. Open `chrome://extensions` and switch on **Developer mode**.
2. Click **Load unpacked** and choose the `app/chrome-extension` folder. After any code change, click the extension's reload button and refresh open ChatGPT tabs.

*On ChatGPT* (chatgpt.com), a floating **Prompt Optimizer** panel appears:
- **Live sync:** the panel mirrors the message box as you type, paste, cut or delete, and when you click into it.
- **Stays put while you navigate.** The panel is a direct child of `<body>`, outside ChatGPT's React tree, and three independent signals re-attach it and re-find the message box: a MutationObserver, URL monitoring, and a one-second watchdog. Switching conversations, moving between screens or a page re-render cannot leave it behind, and only ever one panel exists.
- **Each conversation starts clean.** When the message box is replaced, the previous conversation's prompt and result are dropped, so a result from another chat is never shown or used.
- **State is always visible** in the header: Listening, Typing, Waiting for pause, Prompt detected, Optimizing, Optimized, Kept original, Prompt changed, Replaced, No composer found, or Error.
- **Auto mode:** optimizes 2 seconds after you stop typing, for prompts of at least 20 characters. Typing again cancels the pending timer and any request in progress, so only the latest complete prompt is ever sent — never one request per keystroke.
- **Manual mode:** optimizes only when you click **Optimize now**.
- **What it shows:** the original and optimized prompt, tokens before and after, tokens saved, similarity, and every validation check, with failure reasons on hover.
- **Replace in ChatGPT** writes the optimized prompt into the message box, then **Undo** restores yours. Replace is enabled only when the result was accepted and the message box still holds exactly the text that was optimized. It re-checks this when clicked and never runs automatically. The message is never submitted: no Enter key is sent and the form is never submitted.
- **Stale results:** a result that arrives after you have changed the prompt is discarded. A result for older text is struck through and cannot be used to replace.
- **Panel controls:** drag the header to move the panel anywhere, use **–** to minimize or expand it, and **↺** to reset its position. Position, minimized state and mode are remembered.

*On any other page*, select text or click into a prompt box, then click the toolbar icon. The popup reads the text, optimizes it, and lets you **Copy** it or **Replace on page**.

The popup has the **mode** (⚡ Token-efficient, ⚖️ Balanced, 🚀 Performance) and **role** (Auto-detect or a fixed role) pickers. They are saved, and the ChatGPT panel uses the same settings.

Requests go through the extension's background worker to `http://127.0.0.1:8000`; you can change the address under the popup's **Settings**. Chrome blocks extensions on `chrome://` pages and the Web Store.

**If the panel does not appear**, open DevTools (F12) on the ChatGPT tab and look in the Console for lines beginning `[TEPO]`. `panel mounted` means the panel is on the page; anything else names what failed. If there is no `[TEPO]` line at all, the content script did not run: reload the extension at `chrome://extensions` and then refresh the tab, since a content script is only injected into pages loaded after the reload.

The panel is a fixed 360 px box, sized inline on its host element rather than by `panel.css`, because ChatGPT's Content-Security-Policy blocks a `<link>` to an extension stylesheet. `panel.css` is fetched and added as a `<style>` element instead; if that fails the panel keeps its small size and stays usable, just plainer. The panel also re-attaches itself if ChatGPT's page re-render removes it. If ChatGPT changes its layout the panel may not find the message box; it looks for `#prompt-textarea`, then any ProseMirror editor, then a form textarea.

## API

### `POST /api/optimize`

```json
{ "prompt": "Explain binary search in Python. Give me a detailed step-by-step explanation with an example. Do not use recursion.",
  "mode": "balanced", "role": "auto" }
```

`mode` is `token_efficient`, `balanced` (default) or `performance`; `role` is `auto` (default), `developer`, `student`, `writer`, `researcher`, `business` or `general`. The response fields (all values come from the real pipeline):

| Field | Meaning |
|---|---|
| `original_prompt`, `optimized_prompt` | `optimized_prompt` is the original prompt when not accepted |
| `original_tokens`, `optimized_tokens`, `tokens_saved`, `reduction_percentage` | tiktoken counts (`token_encoding`); negative savings in Performance mode |
| `semantic_score` | MiniLM similarity of the accepted candidate, or of the closest rejected one |
| `accepted`, `reason`, `source` | `source` is `model`, `rule_based_cleanup` or `original` |
| `validation` | `intent_preserved`, `constraints_preserved`, `requirements_preserved`, `missing_information`, and `checks` (all 9) |
| `rejection_reasons`, `best_candidate`, `candidates` | Every candidate tried, with its savings, score and reasons |
| `mode`, `role`, `role_source`, `role_confidence` | Mode used; role used and whether it came from you (`user`), the classifier (`classifier`, with its confidence) or the fallback (`default`) |
| `notes`, `timings_ms` | Skipped model, chunking, token-estimate note; timings |

| Status | When |
|---|---|
| 200 | Optimized or not; check `accepted` |
| 413 | Prompt longer than `TEPO_MAX_INPUT_CHARS` (20,000) |
| 422 | Empty or invalid prompt, unknown mode or role |
| 503 | The model this mode needs is not loaded (see `/api/health`) |

### `GET /api/health`

Returns `status` (`ok` or `degraded`), `compress_loaded`, `enhance_loaded` (loads on first use), `enhance_available`, `classifier_loaded`, `classifier_version`, `semantic_model_loaded`, `device`, the usable `modes`, `token_encoding` and any load `errors`.

## Configuration

Every setting can be changed with an environment variable or a `backend/.env` file; see [backend/.env.example](backend/.env.example). The most important are:

- `TEPO_COMPRESS_DIR`, `TEPO_ENHANCE_DIR`, `TEPO_CLASSIFIER_PATH`: model locations (defaults under `models/trained_models/`).
- `TEPO_SEM_TOKEN_EFFICIENT` (0.85), `TEPO_MIN_REDUCTION_TOKEN_EFFICIENT` (0.15), `TEPO_SEM_BALANCED` (0.90), `TEPO_SEM_PERFORMANCE` (0.70), `TEPO_MAX_GROWTH_PERFORMANCE` (3.0): the mode rules.
- `TEPO_TOKEN_ENCODING`: `cl100k_base` (GPT-4, GPT-3.5) or `o200k_base` (GPT-4o). Counts are exact only for models that use that tokenizer and are estimates for others, such as Claude, Gemini and Llama.
- `TEPO_STRICT_NEGATION` (true): treats "avoid X" and ", not X" as weaker than "Do not X".
- `TEPO_DEVICE`: `cpu` by default. `auto` uses CUDA or Intel XPU if present; the XPU driver workaround from the notebook is applied automatically.

## Testing

```powershell
cd backend
python -m pytest                 # all 161 tests (~2–3 min; loads the real models)
python -m pytest -m "not model"  # 142 fast tests with fake models (~3 s)
python -m eval.run_eval          # Balanced-mode evaluation on 40 prompts; writes backend/eval/results/
```

| Test file | Covers |
|---|---|
| `test_rules.py` | Every rule, with real model outputs as fixtures |
| `test_token_counter.py` | Known counts, empty input, negative savings, zero tokens, configurable encoding |
| `test_generator.py` | Real compress and enhance models: loading, determinism, chunking, refusing an overlong sentence, the `||` line-break marker, missing-folder errors |
| `test_semantic.py` | Real MiniLM: similar vs unrelated prompts; negation, number and format losses the score misses but the rules catch |
| `test_validation.py` | The 9 checks, threshold behaviour, the spec's SQL/NoSQL and recursion examples |
| `test_acceptance.py` | Accept/reject decisions, the three mode rules, role auto/user/default, and the full pipeline with fake models |
| `test_api.py` | Endpoints, mode/role parameters, error codes, CORS, model-load failure; one end-to-end test with real models |

Frontend: `npm run build` in `app/frontend/` type-checks and builds it.

Extension (73 tests, about 65 s):
```powershell
cd extension-tests
npm install
npm test
```

| File | Covers |
|---|---|
| `harness.cjs` | Shared fake ChatGPT page (jsdom), fake `chrome` API and fake backend |
| `chatgpt.test.cjs` | Panel, modes, the 2-second debounce, cancellation, stale-response guards, drag/minimize/reset, saved settings, sizing and the fetched stylesheet |
| `startup.test.cjs` | The panel appears even when `chrome.storage`, `panel.css` or the background worker fail, and reports the problem on screen |
| `composer-choice.test.cjs` | Picks the composer that is actually on screen when ChatGPT ships both a desktop and a hidden mobile one |
| `scenarios.test.cjs` | Typing, pasting, deleting, editing; conversation switches and returns; URL-only navigation; re-render; reload; watchdog recovery; duplicate prevention; textarea composers; line breaks; the state labels; never submitting |
| `ping.test.cjs` | The panel's reply to the popup's status check |
| `content.test.cjs` | The popup's read/replace on any page |
| `background.test.cjs` | The service worker, with a fake backend |
| `integration.test.cjs` | 3 real requests through the worker to the running backend (FLAN-T5, MiniLM, rules, tiktoken); skipped when the backend is off |

Tests run one file at a time: the live-backend tests do real CPU inference and time out if they compete with the rest for the processor.

### Real-browser testing

The panel was also driven in a real browser over the Chrome DevTools Protocol, against a mock ChatGPT page and against the live chatgpt.com (signed out). Results: **24/24** on the mock page — mounted once, `position: fixed`, 360×343 px, inside the viewport, `panel.css` applied, composer mirrored, a real backend round trip, Replace, and survival of a conversation switch and a DOM re-render — and **7/7** on live chatgpt.com, where the panel mounted, applied `panel.css` despite the site's CSP, mirrored text typed into the real composer, and completed a backend round trip.

Two things that testing established:

- **Stable Chrome refuses `--load-extension`** (`"--load-extension is not allowed in Google Chrome, ignoring"`), so automated runs use Microsoft Edge, which is the same Chromium extension platform. The **Load unpacked** button in Chrome is unaffected.
- **A tab must be reloaded after the extension is loaded or reloaded.** Chrome and Edge inject a content script only into pages that load afterwards; this was reproduced twice in the harness.

The one thing still unverified is a *signed-in* chatgpt.com, whose composer markup may differ from the signed-out page.

## Dataset

[data/](data/) holds the hand-labelled role data used for classifier v2 (`role_labels/`) and raw inputs for the training notebooks (`raw/`). The other training sets (Dolly-15k, BPO, WildChat-2k, MeetingBank-LLMCompressed) are downloaded by the notebooks. See [data/README.md](data/README.md).

## Why each library

| Library | Used for |
|---|---|
| PyTorch, Transformers | Running the fine-tuned FLAN-T5 models |
| scikit-learn, joblib | The role classifier (logistic regression) |
| sentence-transformers (all-MiniLM-L6-v2) | Embedding similarity between original and candidate |
| tiktoken | Counting tokens the way the target LLM does (separate from the T5 tokenizer) |
| FastAPI, Uvicorn, Pydantic | HTTP API, server and request/response validation |
| pytest, httpx | Tests; httpx is required by FastAPI's TestClient |
| React, TypeScript, Vite | Dashboard UI with type-checked API types and a dev proxy |

## Known limitations

- **Role detection is approximate.** Classifier v2 is right about half the time on real prompts; choose the role yourself when it matters.
- **Performance mode makes prompts longer** (about +23 tokens on average) and is slower (about 5 s on CPU). Its guidelines are generic per role.
- **Word-based checks.** The rules compare words, not meaning. A replaced everyday noun can pass if similarity stays high, and a lost phrase can pass if its words appear elsewhere in the prompt.
- **Multi-line prompts are returned unchanged** in the compress modes, because the model flattens line breaks (Performance mode handles them). Prompts with code or JSON characters skip the model and can only be pre-cleaned.
- **English only.** The rules and models are English-specific.

## Model training

The models are trained with the Plan 2 notebooks: `notebooks/laptop/` for a laptop GPU (Intel Arc or NVIDIA; see its [README](notebooks/laptop/README.md)) or `notebooks/kaggle/` for Kaggle.

| Notebook | Trains | Laptop time (Intel Arc) |
|---|---|---|
| `01_persona_classifier` | role classifier v1 (mapped labels) | ~7 min |
| `01b_persona_classifier_v2` | role classifier v2 (hand-labelled real prompts) — the one in use | ~5 min, CPU |
| `02_compress_model` | flan-t5-base compress model | ~2 h |
| `03_enhance_model` | flan-t5-base enhance model | ~2 h 20 min |
| `04_evaluate_all` | evaluation of all modes | ~20–35 min |

After each run, copy it into the repo with `python models/trained_models/archive_run.py <notebook>`. For classifier v2, copy `persona_classifier_v2.joblib` over `01_persona_classifier/model/persona_classifier.joblib`.

## Files not in the repository

Model weights (`models/trained_models/*/model/`) are too large for GitHub and are listed in `.gitignore`. Keep a backup copy of those folders.
