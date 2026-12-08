# TEPO Implementation details

This file records **how TEPO is actually built**: what was done, where it lives, and the exact formats and settings used. Each piece of work is added to the **Implementation log** at the end, newest last. Plans and decisions are in [plan2.md](plan2.md).

| | |
|---|---|
| Started | 8 December 2026 |
| Base model | `google/flan-t5-base` |
| Training platform | Kaggle T4 (fp32) |

---

## 1. Project layout (current)

```
aiml/
├── README.md
├── docs/            PRD.md, plan2.md, implementation.md, report.md, prompt_review.md, FLAN_T5_COMPLETE_PROJECT_KNOWLEDGE.md
├── notebooks/
│   ├── model_a/     Model A training notebook (+ executed copy)
│   ├── model_b/     Model B notebooks (Model B is being dropped)
│   └── kaggle/      01_persona_classifier … 04_evaluate_all, README.md, tepo-assets/ (upload as a Kaggle dataset)
├── backend/         FastAPI app, rules, validator, tests, eval
├── app/frontend/        React dashboard
├── app/chrome-extension/, app/extension-tests/
├── data/
│   ├── processed/   Model A train/validation/test splits
│   └── raw/         meetingbank_llmcompressed/, bpo_github/   (git-ignored)
├── trained_prompt_optimizer/   Model A
└── models/training_results/           m1/, m2/
```

## 2. Data formats

### 2.1 Generator rows (compress and enhance)

| Column | Type | Meaning |
|---|---|---|
| `input` | str | Tagged model input, e.g. `compress [level=strong] [role=developer]: …` |
| `target` | str | Expected output |
| `task` | str | `compress` or `enhance` |
| `level` | str | `light`, `medium`, `strong` (compress only) |
| `role` | str | `developer`, `student`, `writer`, `researcher`, `business`, `general` |
| `source` | str | `gravitee`, `meetingbank`, `bpo`, `bpo_aug`, `bpo_xrole`, `noop`, … |
| `split` | str | `train`, `validation`, `test` |

### 2.2 Classifier rows

| Column | Meaning |
|---|---|
| `text` | User prompt |
| `label` | One of the 6 roles |
| `source` | `dolly`, `wildchat2k`, … |

### 2.3 Tag grammar

```
compress [level=<light|medium|strong>] [role=<role>]: <prompt>
enhance [role=<role>]: <prompt>
```

## 3. Mapping rules

| From | To | Rule |
|---|---|---|
| compressed/original tiktoken ratio | level | ≥ 0.85 light · 0.70–0.85 medium · < 0.70 strong (see §5) |
| Dolly `category` | role | creative_writing→writer · open_qa, general_qa→student · closed_qa, information_extraction, summarization→researcher · brainstorming, classification→general. Keyword override first: code words→developer, business words→business |
| BPO code prompts | role | +1,500 BPO prompts matching the code regex → developer (Dolly has almost no code) |
| WildChat-2k `type`/`topic` | role | coding or programming/cybersecurity topic→developer · creative, rewriting, roleplay, messaging, creative_writing→writer · analysis, summarization, evaluation→researcher · planning_design, decision_making→business · explanation, knowledge_recall, problem_solving→student · else general |
| Classifier confidence | role | below the tuned threshold → general |

## 4. Cleaning rules

- **BPO, first look at the 200-row test split:** 8 rows unchanged, 7 add safety wording, 47 multi-line, 153 of 200 (76%) pass the validator's preservation checks. Expect about 11k of 14.4k training rows to survive.
- **Gravitee:** keep `cosine_similarity` ≥ 0.85 and validator pass.
- **All sources:** strip whitespace, drop empty rows and duplicate inputs, cap at 256 input / 384 target tokens.

## 5. Training configuration

| Setting | Value |
|---|---|
| Model | `google/flan-t5-base`, full fine-tune |
| Max length | compress **384 in / 256 out** (keeps MeetingBank chunks; outputs are shorter) · enhance 256 in / 384 out |
| Optimizer | Adafactor, lr 1e-3, linear schedule, warmup = 3% of steps (as `warmup_steps`, works on old and new transformers) |
| Epochs | 3; **best epoch chosen by generation metrics** instead of an early-stopping callback (see below) |
| Batch | 8 × grad-accum 2, `group_by_length=True` |
| Precision | fp32 |
| Seed | 42 |

**Best-epoch selection** (one checkpoint per epoch, 200 validation prompts generated per checkpoint):
- compress: score = 0.6 × validator pass + 0.2 × level compliance + 0.2 × ROUGE-L
- enhance: score = 0.6 × validator pass + 0.25 × role compliance + 0.15 × ROUGE-L

**Levels (compress):** from the tiktoken ratio compressed/original (consistent with evaluation), not gravitee's own column:
≥ 0.85 light · 0.70–0.85 medium · < 0.70 strong. Test-time bands: light 0.80–1.00, medium 0.60–0.92, strong ≤ 0.80.

**Acceptance (both training notebooks and notebook 04):**
| Mode | Rule |
|---|---|
| Token-efficient | all checks pass (MiniLM ≥ 0.85) and ≥ 15% tokens saved (medium level: ≥ 8%) |
| Balanced | all checks pass, ≥ 1 token saved, similarity ≥ 0.90 |
| Performance | all checks pass (similarity of the rewritten body ≥ 0.70), output ≤ 3× original tokens |

**Line breaks (enhance):** the T5 tokenizer drops `\n`, so line breaks are written as a marker. The notebook picks the first
of `||`, `¶`, `##`, `|` that the tokenizer keeps intact and stores it in `model/tepo_config.json` (`newline_marker`).
The backend must turn the marker back into new lines.

**Role guidelines (enhance):** 6 roles × 3–5 slots × 3 wordings, stored in `model/tepo_config.json` (`guidelines`).
A slot is used only when it applies (`when`), is not already covered (`skip`), and does not clash with a "Do not …"
in the prompt (`conflict`). At most 3 per target. No wording contains numbers or negations (asserted).

## 6. Output contract for every notebook

Saved to `/kaggle/working/<model_name>/` and shown inline (full list in [plan2.md §10](plan2.md#10-required-outputs-from-every-notebook)):

```
<model_name>/
├── model/                 weights, tokenizer, config, generation config
├── figures/               data, training and evaluation charts (.png)
├── metrics/               metrics.json, metrics.csv, training_log.csv
├── samples/               sample_outputs.csv, worst_cases.csv
├── trainer_state.json
├── training_config.json
├── report.md              auto-generated report with every figure and table
├── README.md              model card
└── <model_name>.zip       everything above
```

## 7. Notebooks (built 8 Dec 2026)

| Notebook | Cells | Key settings at the top | Local test |
|---|---|---|---|
| `01_persona_classifier` | 26 | `MAX_PER_ROLE`, `EXTRA_CODE_PROMPTS`, `C_GRID`, `THRESHOLDS` | ✅ ran end to end |
| `02_compress_model` | 38 | `SMOKE_TEST`, `RESUME`, `LEVEL_CUTS`, `MIN_COSINE`, `MAX_PER_LEVEL`, `AUG_FRAC`, `NOOP_FRAC` | ✅ full + smoke mode |
| `03_enhance_model` | 31 | `SMOKE_TEST`, `RESUME`, `MAX_GUIDES`, `N_XROLE`, `AUG_FRAC`, `USE_ALPACA52K` | ✅ ran end to end |
| `04_evaluate_all` | 30 | `N_BPO`, `N_WILDCHAT`, `MODE_RULES`, `JUDGE_ENABLED` | ✅ ran end to end, with Model A |

- All four share the same setup, report, validator and role code, so outputs and checks are identical.
- **How inputs are found:** attached files are searched under `/kaggle/input` first (by file name plus a path hint),
  otherwise downloaded from the Hugging Face Hub. Notebook outputs are chained with Add Data → Notebook Output.
- **Validator on Kaggle:** `rules.py` + `rule_validator.py` from `tepo-assets` are copied into a temporary `app/services`
  package so the original imports work unchanged.
- **Tested locally** with stand-in data (same file names and columns: BPO test split, Dolly eval rows, generated gravitee
  rows, the real `data/processed` CSVs and eval prompts) and tiny random models (a 0.2M-parameter T5 and a small
  sentence embedder). This checks that the code runs and writes every output; it says nothing about real model quality.
- Version fixes made during testing: no `groupby().apply` (pandas 3), `warmup_steps` instead of `warmup_ratio`
  (removed in new transformers), unknown training arguments are dropped automatically, `processing_class` with a
  fallback to `tokenizer`, boxplot tick labels set separately (matplotlib API change).

## 8. Backend and extension changes (planned)

| Area | Change | Status |
|---|---|---|
| API request | add `mode`, `role` | not started |
| API response | add `mode`, `role`, `role_source`, `added_guidance` | not started |
| Model loading | compress model + classifier at start-up, enhance model lazily | not started |
| Validator | role-protected terms; mode-aware acceptance | not started |
| Extension | mode switch + role dropdown | not started |
| Dashboard | mode switch + role dropdown | not started |
| Tests | modes, roles, classifier, fallbacks | not started |

## 9. Known issues found during implementation

| Issue | Where | Status |
|---|---|---|
| `split_sentences` treats words ending in "ms." ("terms.", "items.") as the abbreviation "Ms.", so sentences aren't split there; this weakens the requirement check | `backend/app/services/rules.py` | Not fixed (the notebooks use the same file, so data and app stay consistent) |
| BPO targets can contain invented facts (an LLM wrote them); the validator only checks that nothing was lost | BPO data | Known limit |
| Cross-role copies can pair a prompt with guidelines that fit it poorly (e.g. business guidelines on a story title); intended, to make the model use the tag | notebook 03 | By design; capped at 1,500 rows |

---

## Implementation log

### 8 Dec 2026: Project cleanup and setup
- Moved docs into `docs/` and notebooks into `notebooks/model_a/` and `notebooks/model_b/`; fixed all links and the notebook output path; checked every link.
- Removed checkpoints (~1.8 GB), the model zip, the old notebook copy (all to the Recycle Bin), plus `node_modules`, `dist` and caches. The folder went from ~2.5 GB to ~460 MB.
- Wrote `docs/PRD.md`.

### 8 Dec 2026: Dataset collection
- Saved BPO's GitHub data to `data/raw/bpo_github/`: `alpaca_reproduced_52k.json` (51,968 rows) and `testset/` (`bpo_test.json` 200, `dolly_eval.json` 200, `self_instruct_eval.json` 252, `vicuna_eval.jsonl` 80).
- Hugging Face datasets will be loaded directly inside the Kaggle notebooks, so they aren't downloaded locally.
- Profiled the BPO test split with the existing validator (see §4).

### 8 Dec 2026: Planning files
- Created `docs/plan2.md` (plans) and `docs/implementation.md` (this file).

### 8 Dec 2026: Kaggle notebooks built
- Wrote `notebooks/kaggle/01_persona_classifier.ipynb`, `02_compress_model.ipynb`, `03_enhance_model.ipynb`,
  `04_evaluate_all.ipynb`, plus `notebooks/kaggle/README.md` (Kaggle steps) and `notebooks/kaggle/tepo-assets/`
  (validator, Model A data, eval prompts) to upload as a private Kaggle dataset.
- Every notebook writes the full output set from plan2 §10 (data, training and evaluation reports, figures, metrics,
  samples, `report.md`, model card, zip).
- Ran all four end to end locally on stand-in data with tiny models (see §7). Not yet run on Kaggle with real data.

### 8 Dec 2026: Laptop training setup
- `notebooks/laptop/make_laptop_notebooks.py` builds `0X_*_laptop.ipynb` from `tepo_kaggle_notebooks/`. Changes:
  inputs read from the repo (`backend/app/services`, `backend/eval`, `data/processed`, `trained_prompt_optimizer/`),
  outputs to `~/tepo_work/<notebook>/` (outside OneDrive); device order CUDA → Intel Arc (XPU, with the Model A
  padding-mask fix) → CPU; bf16 on RTX 30/40 and Arc; micro-batch from GPU memory (8 GB: 4 × accumulation 4 =
  effective 16) with gradient checkpointing (required on Arc: without it flan-t5-base hits XPU out-of-memory at
  7.9 GiB; with it peak 2.95 GB); `SMOKE_TEST` also shrinks evaluation; 04 gets `QUICK`.
- Runner `~/tepo_work/run_notebook.py` executes a notebook headless with nbclient, saves the executed copy after every
  cell to `~/tepo_work/runs/`, and accepts overrides such as `SMOKE_TEST=True`.
- Bugs found and fixed: (1) the runner crashed printing `≥` on the Windows cp1252 console → UTF-8 stdout;
  (2) every second notebook run failed with `SameFileError`: `setup_validator` copied `rules.py` into
  `~/tepo_work/tepo_pkg`, which is also an input root, so the copy was found next time → notebooks now look up the
  validator with `hint="backend"` (runner also clears `tepo_pkg`).
- Archive script `models/trained_models/archive_run.py <notebook>` copies a finished run into `models/trained_models/`.

### 8 Dec 2026: 01 persona classifier trained (Intel Arc laptop)
- 6.7 min. Data: Dolly-15k 14,779 unique + 1,295 BPO code prompts → capped 3,000/role → 11,420 rows
  (train 9,136 · val 1,142 · test 1,142); WildChat-2k 1,880 test prompts. Embedding 13,300 prompts: 19 s on the Arc.
- Chosen: C = 8, confidence threshold 0.35 (below → `general`).
- Results: Dolly/BPO held-out accuracy **0.703** (macro-F1 0.673); WildChat-2k accuracy **0.378** (macro-F1 0.332);
  target 0.85 not met. Archived to `models/trained_models/01_persona_classifier/`.

### 8 Dec 2026: 02 compress model — smoke test and full run
- Smoke test (500 rows, 1 epoch): 8.9 min total, 32 steps in 206 s (6.4 s/step incl. ~2 min warm-up);
  validation pass rate 0.95, level compliance 0.75, ROUGE-L 0.78, mean reduction 19.5% after one tiny epoch.
- Full data: gravitee level split light 2,310 · medium 3,422 · strong 1,997 after the validator; roles (01 classifier)
  student 3,033 · researcher 2,912 · general 2,546 · writer 1,327 · business 419 · developer 379; final 9,274 rows,
  **7,548 train** → 1,416 steps (3 epochs).
- Full run training started 16:45; expected ~3.5–5 h. Results will be logged here when it finishes.

### 8 Dec 2026, 18:52: 02 compress model finished
- Full run: 7,548 train rows, 3 epochs, 1,416 steps, 4.3 s/step, 102 min training (128 min whole notebook) on Intel Arc.
- Best checkpoint: epoch 2 (checkpoint-944), val pass 88.5%, ROUGE-L 0.80, reduction 22.2%.
- Test (864 rows): accepted 87.2%, mean reduction when accepted 26.6%, top-1 validator pass 89.6%, 825 ms/prompt.
  - Token-efficient: 31.8% reduction, 86.0% pass (light 97.1%, medium 93.6%, strong 73.9%).
  - Balanced: 15.8% reduction, 97.1% pass.
  - Weakest roles: developer (75% pass), business (80%).
- Archived to `models/trained_models/02_compress_model/` (model, 6 figures, metrics CSVs, samples, report, executed notebook, log).
- 03 enhance model started right after.

### 8 Dec 2026: 03 enhance model finished
- Full run: 12,074 train rows, 3 epochs, 2,265 steps, 3.4 s/step, 129 min training (140 min notebook) on Intel Arc.
- Best checkpoint: epoch 2 (checkpoint-1510), val pass 96.5%, role compliance 100%.
- Test (140 rows): validator pass 97.1%, role compliance 100%, similarity 0.969, accepted 54.3%, mean +26 tokens (median 2.7× growth), 626 ms/prompt.
  - Acceptance by role: developer 85%, business 73%, researcher 58%, student 44%, writer 42%, general 27% (prompts grow too much for general/writer).
- Archived to `models/trained_models/03_enhance_model/`. 04 evaluation started right after.

### 8 Dec 2026: 04 full-pipeline evaluation finished (Plan 2 training complete)
- 391 prompts (BPO test 151, WildChat-2k 200, phase-11 40), 18.5 min on Intel Arc.

| Mode | Accepted | Reduction when accepted | Reduction over all | Top-1 pass | ms/prompt |
|---|---|---|---|---|---|
| ⚡ Token-efficient | 65.7% | 31.4% | 20.7% | 82.9% | 624 |
| ⚖️ Balanced | 80.3% | 14.4% | 11.5% | 89.8% | 643 |
| 🚀 Performance | 63.2% | +22 tokens | — | 93.6% | 943 |
| Model A (current) | 48.3% | 26.3% | 12.7% | 85.7% | 285 |

- Targets: ✅ ⚡ reduction ≥25%, ✅ ⚖️ reduction ≥5%, ✅ beats Model A (20.7% vs 12.7% of all tokens);
  ❌ ⚡ pass 82.9% (<95%), ❌ 🚀 pass 93.6% (<95%), ❌ role accuracy 40% (<85%).
- Archived to `models/trained_models/04_evaluate_all/`.
- Next: wire 02 + 03 into the backend (plan2 §12); improve the strong compression level and role detection.
