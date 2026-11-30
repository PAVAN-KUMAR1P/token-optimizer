# Token-Efficient Prompt Optimizer

Shortens long prompts using fine-tuned `google/flan-t5-small` models (supporting **dual-model** parallel inference with **Model A** and **Model B**), then checks each shortened version for lost meaning. A result is kept only if it passes every check and uses fewer tokens. Otherwise the original prompt is returned with the reasons.

The project has four parts: the trained models, a FastAPI backend, a React dashboard and a Chrome extension. It runs locally on a CPU and needs no Ollama, Qwen or external API.

> **Status:** working dual-model application, small-scale evaluation. On their own, seq2seq models often weaken or drop requirements. The validation layer catches most of these losses but not all; see [Known limitations](#known-limitations). For detailed model training metrics, loss curves, and 10-prompt dual-model sample runs, see [report.md](report.md) and [training_results/](training_results/).

## How it works

```mermaid
flowchart LR
    A[Prompt] --> B{Input checks}
    B -- multi-line / too long --> R[Return original]
    B --> C[Rule-based pre-clean]
    C --> D{T5 can represent<br/>all characters?}
    D -- yes --> E[FLAN-T5: 4 beam candidates]
    D -- no --> F
    C --> F[Candidates]
    E --> F
    F --> G[tiktoken counts<br/>MiniLM similarity<br/>9 rule checks]
    G --> H{Any candidate passes<br/>every check and<br/>saves tokens?}
    H -- yes --> I[Return the one that saves most]
    H -- no --> R
```

1. **Pre-clean** removes greetings, "Please", "Can you", "I want you to", duplicate sentences and wordy phrases ([rules.py](backend/app/services/rules.py)).
2. **FLAN-T5 (Model A & Model B)** runs both loaded models in parallel (`ThreadPoolExecutor`), each generating up to 4 beam-search candidates from the cleaned text ([generator.py](backend/app/models/generator.py)). Prompts over 512 T5 tokens are split at sentence boundaries. A model is skipped for text containing characters its tokenizer deletes (`{ } < \ ^ ~` and backtick).
   - **Model A** (`trained_prompt_optimizer/`): trained on `MeetingBank-LLMCompressed` + instruction seed pairs with prefix `"compress: "`.
   - **Model B** (`TEPO_MODEL_B_DIR`, default `~/train2_work/train2_outputs/final_model`): trained on `pavan11112233/token_dataset` (`train 2/`) for structured agent working-memory compression (`MODEL_B_PREFIX`). If only one model is loaded, the backend uses that model alone.
3. **Each candidate is checked** against the *original* prompt ([rule_validator.py](backend/app/services/rule_validator.py)):

   | Check | Catches |
   |---|---|
   | Intent | MiniLM cosine similarity below the threshold, or the main task missing |
   | Requirements | An instruction sentence mostly absent |
   | Constraints | Lost limits ("under 250 words"), conditions ("if …") and restrictions ("only …") |
   | Technical terms | Lost languages, algorithms, identifiers and names |
   | Numbers | Missing or invented numbers ("five" and "5" count as equal) |
   | Negative instructions | A "Do not" that is lost or weakened to ", not X" or "avoid X" |
   | Output format | JSON, table, bullet points, numbered list, email, … |
   | Tone and style | simple, detailed, polite, neutral, beginner-friendly, … |
   | Missing information | Summary of everything above |

4. **Acceptance & Quality Ranking** ([acceptance_engine.py](backend/app/services/acceptance_engine.py), [quality.py](backend/app/services/quality.py)): a candidate is accepted only if every check passes and it saves at least 1 tiktoken token. Each candidate is scored (`0–100`) across meaning, completeness, instructions, clarity, and conciseness to select the winning model (`winner`: `"A"` or `"B"`) and the best accepted candidate.

The semantic score alone is not enough. In testing, MiniLM rated "Write Python code **using** recursion" at 0.925 similarity to "… **without** using recursion", the same score as a faithful paraphrase. This is why the explicit rule checks exist.

## Results

### Application (Phase 11 evaluation)

The evaluation set is 40 new prompts in 8 categories ([backend/eval/prompts.json](backend/eval/prompts.json)), none of them from the training review set. Every number was produced by `python -m eval.run_eval`.

| Metric | Run 1 (held-out) | Final |
|---|---|---|
| Prompts optimized (shorter prompt returned) | 29 / 40 | 28 / 40 |
| ...by the FLAN-T5 model / by pre-clean only | 20 / 9 | 21 / 7 |
| Mean token reduction of optimized prompts | 13.5% | 14.3% |
| Tokens saved across all 40 prompts | 8.7% | 9.8% |
| Faithful compressions accepted (should be 100%) | 33 / 40 | 40 / 40 |
| Corrupted compressions rejected (should be 100%) | 187 / 208 (89.9%) | 193 / 208 (92.8%) |
| Median request time on CPU | 2.6 s | 1.9 s |

**Run 1** used the rules and the 0.80 threshold exactly as designed before seeing this set. After run 1, I fixed four rule weaknesses it exposed and one bad reference. I also fixed a negation bug found by reading the accepted outputs, and raised the threshold to 0.85 based on the sweep. The **final** numbers are measured on the same set the fixes came from, so they are optimistic. Run 1's files are kept in [eval/results_run1_before_rule_fixes/](backend/eval/results_run1_before_rule_fixes/).

Detection by corruption type (final run). Each corruption puts one known defect into a faithful compression:

| Corruption | Rejected |
|---|---|
| Negation flipped / weakened | 19/19, 15/15 |
| Number dropped / changed | 30/30, 30/30 |
| Last instruction dropped | 34/34 |
| Tone word dropped | 13/13 |
| Technical term swapped | 20/21 |
| Format word dropped | 12/15 |
| **Ordinary topic word swapped** ("ocean" → "furniture") | **20/31** |

The full tables, including results by category, rejection reasons and the threshold sweep, are in [backend/eval/results/summary.md](backend/eval/results/summary.md).

**Still unmeasured: how often an *accepted* model output is actually correct.** That needs a human verdict. Fill in [human_review.csv](backend/eval/results/human_review.csv). An AI reading of the accepted outputs (not a human verdict) found two with a lost detail that the validator missed:
- prog-3: "checking the balance" was garbled.
- edu-3: "Show the formula" was dropped.

### Model training (baseline)

Measured on 126 held-out examples (123 meeting-transcript chunks and 3 instruction prompts).

| Metric | Base FLAN-T5 (instruction prompt) | Fine-tuned |
|---|---|---|
| Numbers retained | 13% | 95% |
| Constraint words retained (not, only, exactly, ...) | 3% | 70% |
| ROUGE-L against reference | 0.12 | 0.72 |
| Semantic similarity to input | 0.38 | 0.81 |
| T5 tokens removed | 93% | 39% |

The base model removes more tokens because it discards most of the content. These metrics are proxies and do not prove that meaning is preserved. Test loss was 0.9955. A separate manual review of 12 instruction prompts gave **5 pass, 2 minor failures and 5 major failures**, with 18% of words removed on average; see [prompt_review.md](prompt_review.md).

## Project structure

```
aiml/
├── trained_prompt_optimizer/        fine-tuned Model A (not in git; created by the notebook)
├── Token_Efficient_Prompt_Optimizer_VSCode*.ipynb   Model A training notebooks
├── train 2/                         Model B training notebooks (train2.ipynb, train2_tuning.ipynb)
├── training_results/                organized training logs, loss curves, evals (m1/, m2/) & 10-prompt runs
├── report.md                        Model 1 & Model 2 training/evaluation report
├── FLAN_T5_COMPLETE_PROJECT_KNOWLEDGE.md   complete technical & chapter-wise project knowledge base
├── prompt_review.md                 manual review of 12 model outputs
├── requirements.txt                 notebook / training packages
├── backend/
│   ├── app/
│   │   ├── main.py                  FastAPI app; loads Model A, Model B & MiniLM at startup
│   │   ├── api/routes.py            /api/optimize and /api/health
│   │   ├── core/config.py           all settings (env vars with TEPO_ prefix)
│   │   ├── models/generator.py      FLAN-T5 loading (Model A & B), chunking, candidate generation
│   │   ├── models/semantic_evaluator.py   MiniLM cosine similarity
│   │   ├── services/rules.py        optimization rules (extract / missing_* functions)
│   │   ├── services/token_counter.py      tiktoken counts and savings
│   │   ├── services/rule_validator.py     the 9 checks
│   │   ├── services/acceptance_engine.py  accept / reject with reasons
│   │   ├── services/quality.py      0–100 candidate quality scoring for Model A vs Model B
│   │   ├── services/prompt_optimizer.py   dual-model parallel pipeline
│   │   └── schemas/                 Pydantic request and response models
│   ├── tests/                       pytest suite (144 tests)
│   ├── eval/                        evaluation set, script and results
│   ├── requirements.txt, .env.example, pytest.ini
├── frontend/                        React + TypeScript dashboard (Vite)
│   └── src/{pages/Home.tsx, components/*, services/api.ts}
├── chrome-extension/                Manifest V3
│   ├── chatgpt.js, panel.css        floating live panel on ChatGPT
│   ├── background.js                service worker: all backend requests, cancellation
│   ├── popup.html/js, styles.css    toolbar popup for any page
│   └── content.js                   reads/replaces text on any page (injected on demand)
├── extension-tests/                 Node tests for the extension (jsdom + live backend)
└── data/                            copy of Model A training dataset (see data/README.md)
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

### 2. Model

The backend loads `trained_prompt_optimizer/` from the project root by default. If the folder is missing, run the training notebook (see [Model training](#model-training)) or unzip `trained_prompt_optimizer.zip`. To use another location, set `TEPO_MODEL_DIR`. On first start, sentence-transformers downloads `all-MiniLM-L6-v2` (about 90 MB) unless it is already cached.

### 3. Frontend

```powershell
cd frontend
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
The backend answers only after both models have loaded. This usually takes 10–20 s, but a cold start (for example, after a reboot) can take much longer. Check that it is ready at http://127.0.0.1:8000/api/health, and see the interactive API docs at http://127.0.0.1:8000/docs.

**Frontend** (terminal 2):
```powershell
cd frontend
npm run dev
```
Open http://localhost:5173. Vite forwards `/api` requests to the backend. If the backend is not answering yet, the dashboard shows "Backend starting…" and checks again every 3 seconds, so no refresh is needed. A `502` during this time means nothing is listening on port 8000 yet.

**Chrome extension:**
1. Open `chrome://extensions` and switch on **Developer mode**.
2. Click **Load unpacked** and choose the `chrome-extension` folder. After any code change, click the extension's reload button and refresh open ChatGPT tabs.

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

Requests go through the extension's background worker to `http://127.0.0.1:8000`; you can change the address under the popup's **Settings**. Chrome blocks extensions on `chrome://` pages and the Web Store.

**If the panel does not appear**, open DevTools (F12) on the ChatGPT tab and look in the Console for lines beginning `[TEPO]`. `panel mounted` means the panel is on the page; anything else names what failed. If there is no `[TEPO]` line at all, the content script did not run: reload the extension at `chrome://extensions` and then refresh the tab, since a content script is only injected into pages loaded after the reload.

The panel is a fixed 360 px box, sized inline on its host element rather than by `panel.css`, because ChatGPT's Content-Security-Policy blocks a `<link>` to an extension stylesheet. `panel.css` is fetched and added as a `<style>` element instead; if that fails the panel keeps its small size and stays usable, just plainer. The panel also re-attaches itself if ChatGPT's page re-render removes it. If ChatGPT changes its layout the panel may not find the message box; it looks for `#prompt-textarea`, then any ProseMirror editor, then a form textarea.

## API

### `POST /api/optimize`

```json
{ "prompt": "Explain binary search in Python. Give me a detailed step-by-step explanation with an example. Do not use recursion." }
```

The response fields (all values come from the real pipeline):

| Field | Meaning |
|---|---|
| `original_prompt`, `optimized_prompt` | `optimized_prompt` is the original prompt when not accepted |
| `original_tokens`, `optimized_tokens`, `tokens_saved`, `reduction_percentage` | tiktoken counts (`token_encoding`) |
| `semantic_score` | MiniLM similarity of the accepted candidate, or of the closest rejected one |
| `accepted`, `reason`, `source` | `source` is `model`, `rule_based_cleanup` or `original` |
| `validation` | `intent_preserved`, `constraints_preserved`, `requirements_preserved`, `missing_information`, and `checks` (all 9) |
| `rejection_reasons`, `best_candidate`, `candidates` | Every candidate tried, with its savings, score and reasons |
| `winner`, `model_outputs` | Winning model (`A` or `B`) and per-model best output, quality score and error |
| `notes`, `timings_ms` | Skipped model, chunking, token-estimate note; timings |

| Status | When |
|---|---|
| 200 | Optimized or not; check `accepted` |
| 413 | Prompt longer than `TEPO_MAX_INPUT_CHARS` (20,000) |
| 422 | Empty or invalid prompt |
| 503 | A model failed to load (see `/api/health`) |

### `GET /api/health`

Returns `status` (`ok` or `degraded`), `model_loaded`, `model_a_loaded`, `model_b_loaded`, `semantic_model_loaded`, `device`, `model_dir`, `model_b_dir`, `token_encoding`, `semantic_threshold` and any load `errors`.

## Configuration

Every setting can be changed with an environment variable or a `backend/.env` file; see [backend/.env.example](backend/.env.example). The most important are:

- `TEPO_MODEL_DIR` (`trained_prompt_optimizer`): Folder of Model A's fine-tuned FLAN-T5 checkpoint.
- `TEPO_MODEL_B_DIR` (`~/train2_work/train2_outputs/final_model`): Folder of Model B's fine-tuned FLAN-T5 checkpoint. Set to empty (`TEPO_MODEL_B_DIR=`) to disable Model B.

- `TEPO_TOKEN_ENCODING`: `cl100k_base` (GPT-4, GPT-3.5) or `o200k_base` (GPT-4o). Counts are exact only for models that use that tokenizer and are estimates for others, such as Claude, Gemini and Llama.
- `TEPO_SEMANTIC_THRESHOLD` (0.85): calibrated on the 40-prompt set only. Re-run the sweep on your own prompts before relying on it.
- `TEPO_STRICT_NEGATION` (true): treats "avoid X" and ", not X" as weaker than "Do not X".
- `TEPO_DEVICE`: `cpu` by default. `auto` uses CUDA or Intel XPU if present; the XPU driver workaround from the notebook is applied automatically.

## Testing

```powershell
cd backend
python -m pytest                 # all 144 tests (~1 min; loads both models)
python -m pytest -m "not model"  # 122 fast tests with fake models (~3 s)
python -m eval.run_eval          # full evaluation; writes backend/eval/results/ (~3 min)
```

| Test file | Covers |
|---|---|
| `test_rules.py` | Every rule, using the real model outputs from `prompt_review.md` as fixtures |
| `test_token_counter.py` | Known counts, empty input, negative savings, zero tokens, configurable encoding |
| `test_generator.py` | Real model: loading, determinism, chunking long prompts, refusing an overlong sentence, missing-folder errors |
| `test_semantic.py` | Real MiniLM: similar vs unrelated prompts; negation, number and format losses the score misses but the rules catch |
| `test_validation.py` | The 9 checks, threshold behaviour, the spec's SQL/NoSQL and recursion examples |
| `test_acceptance.py` | Accept/reject decisions and the full pipeline with fake models |
| `test_api.py` | Endpoints, error codes, CORS, model-load failure; one end-to-end test with real models |

Frontend: `npm run build` in `frontend/` type-checks and builds it.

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

[data/](data/) holds an exact copy of the training data: train, validation and test splits, the 24 hand-written pairs, and model-ready JSONL. Re-create it with `python data/export_training_data.py`, which checks every count against the training run. See [data/README.md](data/README.md) for sources, licence (CC BY-NC-SA 4.0) and preparation steps.

## Why each library

| Library | Used for |
|---|---|
| PyTorch, Transformers | Running the fine-tuned FLAN-T5 model |
| sentence-transformers (all-MiniLM-L6-v2) | Embedding similarity between original and candidate |
| tiktoken | Counting tokens the way the target LLM does (separate from the T5 tokenizer) |
| FastAPI, Uvicorn, Pydantic | HTTP API, server and request/response validation |
| pytest, httpx | Tests; httpx is required by FastAPI's TestClient |
| React, TypeScript, Vite | Dashboard UI with type-checked API types and a dev proxy |

## Known limitations

- **Modest compression.** Optimized prompts average about 14% fewer tokens, and 12 of 40 prompts were not shortened. The model was trained mostly on meeting transcripts and often weakens "do not" sentences, so many of its candidates are rejected. This is safe, but it limits savings.
- **Word-based checks.** The rules compare words, not meaning. A replaced everyday noun passes about a third of the time if similarity stays high, and a lost phrase can pass if its words appear elsewhere in the prompt.
- **Small, AI-written evaluation set.** The 40 prompts and references were written by an AI assistant and not human-verified. The final numbers are optimistic because rule fixes were based on the same set.
- **Multi-line prompts are returned unchanged**, because the model flattens line breaks. Prompts with code or JSON characters skip the model and can only be pre-cleaned.
- **Speed.** About 2 s per prompt on CPU, and up to 5 s for long prompts.
- **English only.** The rules and model are English-specific.

## Model training

### Run the notebook

1. Open `Token_Efficient_Prompt_Optimizer_VSCode.ipynb` in VS Code with the Python and Jupyter extensions.
2. Select the virtual environment above as the kernel, and `pip install -r requirements.txt` (notebook packages).
3. Choose **Run All**.

The first run downloads the dataset and models. On the Arc GPU, training took about 10 minutes and the whole notebook about 20 minutes. A rerun overwrites `trained_prompt_optimizer/` and its zip.

### Data and training

| Item | Value |
|---|---|
| Public data | `microsoft/MeetingBank-LLMCompressed` (meeting transcripts) |
| Added data | 24 hand-written instruction pairs in the notebook, AI-written and **not human-verified** |
| Training rows | 1,176: 986 MeetingBank rows and 19 instruction pairs repeated 10 times |
| Validation / test rows | 121 / 126 |
| Split | 80/10/10 by source document |
| Epochs / learning rate | 3 / 3e-4 |
| Batch | 4 with gradient accumulation 4 on Arc; 8 with 2 on CUDA |

To add your own pairs, put a `custom_pairs.csv` with columns `input_text,target_text` next to the notebook.

### Intel Arc changes

The original notebook supported only NVIDIA GPUs and CPU. These changes were made:

- Detects the Arc GPU (`xpu` device).
- Uses a batch size of 4, because 8 ran out of GPU memory.
- Works around a driver fault. Building padding masks failed with `UR_RESULT_ERROR_OUT_OF_RESOURCES`, so on `xpu` the notebook replaces that step in `transformers` with `index_select`. Tested with `transformers` 5.24.1 and PyTorch 2.15.0+xpu; recheck after upgrading.

One fix applies to every device: `d.empty` became `d["empty"]`, because pandas treats `.empty` as a built-in property.

### Improving the model

1. Filter out long MeetingBank rows before sampling.
2. Add human-checked instruction pairs that keep "do not" sentences and tone words. Keep the review and evaluation prompts out of them.
3. Retrain, then re-run `python -m eval.run_eval` and compare with the tables above.

## Files not in the repository

The trained model, its zip and the checkpoints are too large for GitHub and are listed in `.gitignore`. `checkpoints/` (about 1.8 GB) holds intermediate training saves and is not needed to run the application.
