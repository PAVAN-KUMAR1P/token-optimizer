# Product Requirements Document — Token-Efficient Prompt Optimizer (TEPO)

| | |
|---|---|
| **Product** | Token-Efficient Prompt Optimizer (TEPO) |
| **Owner** | Pavan Kumar P |
| **Status** | Working prototype (dual-model), small-scale evaluation complete |
| **Last updated** | 8 December 2026 |
| **Related docs** | [README.md](../README.md), [report.md](report.md), [FLAN_T5_COMPLETE_PROJECT_KNOWLEDGE.md](FLAN_T5_COMPLETE_PROJECT_KNOWLEDGE.md), [prompt_review.md](prompt_review.md), [data/README.md](../data/README.md) |

---

## 1. Problem

People send long, wordy prompts to LLMs ("Hello, can you please…", repeated sentences, filler phrases). Every extra token costs money and adds latency. Existing ways to shorten prompts have two problems:

- **Generic summarisers throw away meaning.** Base FLAN-T5 removes about 92% of tokens but keeps only 13% of numbers and 3% of constraint words.
- **Similarity scores can't tell when meaning flips.** MiniLM rates "Write Python code *using* recursion" 0.925 similar to "*without* using recursion". That's the same score it gives a faithful paraphrase.

## 2. Goal

Shorten English prompts **locally, with no external API**, and **never return a shorter prompt that has lost an instruction, constraint, negation, number, technical term, format or tone**. If the system can't guarantee this, it returns the original prompt and explains why.

### Non-goals
- Languages other than English.
- Multi-line prompts, code blocks or templates. These are returned unchanged.
- Measuring how a target LLM actually responds to the shortened prompt.
- Hosted or cloud deployment. This version is local only.

## 3. Users

| User | Need |
|---|---|
| Heavy ChatGPT user | Shorter prompts while typing, without leaving the chat page |
| Developer / API user | An HTTP endpoint that shortens prompts before sending them to a paid LLM |
| Researcher / evaluator | Transparent per-check results, token counts and candidate lists to judge the system |

## 4. Functional requirements

### 4.1 Optimisation pipeline
| ID | Requirement | Status |
|---|---|---|
| F1 | Reject empty prompts (422) and prompts over 20,000 characters (413) | Done |
| F2 | Return multi-line prompts unchanged with a reason | Done |
| F3 | Rule-based pre-clean: greetings, "Please", "Can you", "I want you to", duplicate sentences, wordy phrases | Done |
| F4 | Generate up to 4 beam-search candidates from **Model A** and **Model B** in parallel | Done |
| F5 | Split prompts over 512 T5 tokens at sentence boundaries | Done |
| F6 | Skip a model when the text has characters its tokenizer drops (`{ } < \ ^ ~` and backtick) | Done |
| F7 | Count tokens with tiktoken (`cl100k_base` / `o200k_base`) | Done |
| F8 | Score each candidate with MiniLM cosine similarity (threshold 0.85, configurable) | Done |
| F9 | Run 9 rule checks against the **original** prompt: intent, requirements, constraints, technical terms, numbers, negations, output format, tone/style, missing information | Done |
| F10 | Accept a candidate only if every check passes **and** it saves ≥ 1 token | Done |
| F11 | Score candidates 0–100 (30% meaning, 25% completeness, 25% instructions, 10% clarity, 10% conciseness) and report the winning model (A or B) | Done |
| F12 | If nothing is accepted, return the original prompt with the rejection reasons and the closest candidate | Done |

### 4.2 Backend API (FastAPI, `127.0.0.1:8000`)
| ID | Requirement | Status |
|---|---|---|
| A1 | `POST /api/optimize` returns optimised prompt, token stats, semantic score, accepted flag, reason, source, all 9 checks, candidates, winner, per-model outputs, notes, timings | Done |
| A2 | `GET /api/health` reports status, which models are loaded, device, model paths, encoding, threshold, load errors | Done |
| A3 | Return 503 when a model failed to load | Done |
| A4 | All settings configurable through `TEPO_*` environment variables or `backend/.env` | Done |

### 4.3 Web dashboard (React + TypeScript + Vite, `localhost:5173`)
| ID | Requirement | Status |
|---|---|---|
| D1 | Prompt input and optimise action | Done |
| D2 | Show original vs optimised prompt, token statistics, validation status per check, winner and per-model outputs | Done |
| D3 | Show "Backend starting…" and retry every 3 s until the backend is ready | Done |

### 4.4 Chrome extension (Manifest V3)
| ID | Requirement | Status |
|---|---|---|
| C1 | Floating panel on chatgpt.com that mirrors the message box live | Done |
| C2 | Auto mode (optimise 2 s after typing stops, prompts ≥ 20 chars) and manual mode | Done |
| C3 | Cancel pending and in-flight requests when the user types again; discard stale results | Done |
| C4 | **Replace** writes the accepted prompt into the message box; **Undo** restores it; never submits the message | Done |
| C5 | Survive conversation switches, navigation and React re-renders; only one panel at a time | Done |
| C6 | Draggable, minimisable panel that remembers its position, state and mode | Done |
| C7 | Toolbar popup that optimises selected text on any page, with Copy and Replace on page | Done |
| C8 | Configurable backend address | Done |

### 4.5 Operations
| ID | Requirement | Status |
|---|---|---|
| O1 | `start.bat` starts backend and frontend, waits for models, opens the dashboard; `stop.bat` stops both | Done |
| O2 | Runs on CPU on a 16 GB Windows laptop | Done |

## 5. Models

| | Model A — Prompt Compressor | Model B — Working-Memory Compressor |
|---|---|---|
| Base | `google/flan-t5-small` (77M) | `google/flan-t5-small` (77M) |
| Data | MeetingBank-LLMCompressed + 24 hand-written instruction pairs (1,176 train rows) | `pavan11112233/token_dataset` (17,872 train rows) |
| Training | 3 epochs, lr 3e-4, Intel Arc `xpu`, ~10 min | ~2.5 epochs (early stop), bf16, Intel Arc `xpu`, ~94 min |
| Test loss | 0.9955 | 0.3693 |
| Location | `trained_prompt_optimizer/` | `~/train2_work/train2_outputs/final_model/` (outside this folder) |
| Notebooks | `notebooks/model_a/` | `notebooks/model_b/` |

### 5.1 Plan 2 models (in training; see `docs/plan2.md`)

Replaces Models A and B with three models and three modes (⚡ Token-efficient, ⚖️ Balanced, 🚀 Performance) and
role-aware output. Trained on the laptop with `notebooks/laptop/`; each finished model, with all its graphs, metrics
and reports, is kept in `models/trained_models/<notebook>/`.

| Model | Base | Purpose | Status (8 Dec 2026) | Key result |
|---|---|---|---|---|
| 01 Persona classifier | MiniLM + logistic regression | Auto role detection (6 roles) | ✅ Trained (6.7 min) | WildChat-2k accuracy 37.8% (target 85%) ❌; Dolly/BPO held-out 70.3% |
| 02 Compress model | `google/flan-t5-base` (248M) | ⚡ Token-efficient + ⚖️ Balanced | ✅ Trained (102 min, best epoch 2) | Test: ⚡ 31.8% reduction, 86.0% top-1 pass; ⚖️ 15.8% reduction, 97.1% pass; vs Model A on 864 rows |
| 03 Enhance model | `google/flan-t5-base` | 🚀 Performance | ✅ Trained (129 min, best epoch 2) | Test (140): validator pass 97.1%, role compliance 100%, accepted 54.3% (+26 tokens avg) | — |
| 04 Pipeline evaluation | — | All modes vs Model A | ✅ Done (18.5 min, 391 prompts) | 3 of 6 targets met; ⚡ saves 20.7% of all tokens vs Model A 12.7% |

### 5.2 Plan 2 target tracking

| Target (plan2 §11) | Needed | Current |
|---|---|---|
| Token-efficient mean reduction when accepted | ≥ 25% | **31.8% ✅** (02 test); 31.4% ✅ (04) |
| Token-efficient top-1 validator pass | ≥ 95% | **86.0% ❌** (02 test); 82.9% ❌ (04) |
| Balanced mean reduction when accepted | ≥ 5% | **15.8% ✅** (02 test); 14.4% ✅ (04) |
| Performance top-1 validator pass | ≥ 95% | 97.1% ✅ (03 test); **93.6% ❌** (04, mixed prompts) |
| Auto role accuracy on WildChat-2k | ≥ 85% | **37.8% ❌** (01); 40.0% ❌ (04) |
| Beats Model A on mean reduction | > Model A | **✅ 20.7% vs 12.7%** of all tokens (04) |

## 6. Non-functional requirements

| Area | Requirement | Current |
|---|---|---|
| Privacy | No prompt leaves the machine; no external LLM/API at inference | Met |
| Latency | ≤ 3 s median per prompt on CPU | 1.9 s median (up to ~5 s for long prompts) |
| Safety of output | Faithful compressions accepted: 100% | 40 / 40 |
| Safety of output | Corrupted compressions rejected: ≥ 90% | 193 / 208 (92.8%) |
| Startup | Models loaded and `/api/health` ready | 10–20 s warm; longer on cold start |
| Testability | Automated tests for backend and extension | 144 pytest + 73 extension tests |

## 7. Success metrics

| Metric | Target | Current (final run, 40 prompts) |
|---|---|---|
| Prompts shortened | ≥ 70% | 28 / 40 (70%) |
| Mean token reduction on shortened prompts | ≥ 20% | 14.3% |
| Tokens saved over all prompts | ≥ 10% | 9.8% |
| Corruptions rejected | ≥ 95% | 92.8% |
| Accepted outputs judged correct by a human | ≥ 95% | **Not yet measured** |

## 8. Known gaps and risks

1. **Compression is modest.** About 14% on average. Model A was trained mostly on meeting transcripts and often weakens "do not" sentences, so many of its candidates are rejected.
2. **Model B doesn't fit general prompts.** On normal prompts it outputs memory labels (`evidence: …`) and lost every one of the 10 sample runs.
3. **Word-based checks have holes.** A swapped everyday noun is caught only 20 / 31 times.
4. **Evaluation is optimistic.** The 40-prompt set is AI-written, and the rules were tuned on that same set.
5. **No human review yet.** `backend/eval/results/human_review.csv` is still empty.
6. **Test gap.** No tests cover `compressor_b`, `winner` or `model_outputs`.
7. **Untested environment.** The extension hasn't been tested on a signed-in chatgpt.com.
8. **Fragile dependency.** The ChatGPT page layout can change and break the composer lookup.

## 9. Roadmap

| Priority | Item |
|---|---|
| P0 | Finish Plan 2 training (02 → 03 → 04), then wire the new models into the backend (plan2 §12) |
| P0 | Fill in `human_review.csv` to measure the real correctness of accepted outputs |
| P1 | Improve role detection: one shared role mapping for train and test, or a human-labelled sample (01 is at 37.8%) |
| P0 | Add tests for Model B, `winner` and `model_outputs` |
| P1 | Retrain Model A with several hundred human-checked instruction pairs that keep explicit "Do not …" sentences and tone words; filter long MeetingBank rows |
| P1 | Build a new held-out evaluation set written by humans |
| P1 | Decide Model B's role: retrain for general prompts, or use it only for agent-memory inputs |
| P2 | Support multi-line prompts by compressing line by line |
| P2 | Add a meaning-level check for swapped topic words |
| P2 | Support other chat sites (Claude, Gemini) in the extension |

## 10. Project layout

See the project structure section of [README.md](../README.md).
