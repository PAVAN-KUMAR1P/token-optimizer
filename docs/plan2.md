# TEPO Plan 2: Modes, roles and two specialist models

This file holds the **plans** for the next version of TEPO. New plans and changes of plan are added to the **Plan log** at the end, newest last. How things are actually built is recorded in [implementation.md](implementation.md).

| | |
|---|---|
| Started | 8 December 2026 |
| Status | Notebooks written and tested locally; not yet run on Kaggle |
| Training platform | Kaggle (free T4 GPU, fp32, Internet on) |
| Related | [PRD.md](PRD.md), [report.md](report.md), [implementation.md](implementation.md) |

---

## 1. Goal

Let each user choose **what they want from the rewrite** (a mode) and **who they are** (a role). The app should give the best possible result for that choice, and never lose an instruction, constraint, negation, number, technical term, format or tone.

## 2. Modes

| Mode | Goal | How | Tokens |
|---|---|---|---|
| ⚡ Token-efficient | Shortest safe prompt | Compress model, `[level=strong]` | ↓ 20–40% |
| ⚖️ Balanced | Cleaner, a bit shorter, wording kept | Pre-clean + compress model, `[level=light]` | ↓ 5–15% |
| 🚀 Performance | Best answer quality | Enhance model + role guidelines | ↑ allowed |

## 3. Roles

Auto (detected) · Developer · Student · Writer · Researcher · Business · General

| Role | Protected when compressing | Added in Performance mode |
|---|---|---|
| Developer | Code, identifiers, versions, paths, error messages | Language and version, edge cases, error handling, tests, code blocks |
| Student | Key terms, numbers | Step by step, one example, beginner level, short summary |
| Writer | Tone words, audience, length limits | Audience, tone, length, structure |
| Researcher | Numbers, names, citations, dates | Sources, uncertainty, no guessing, compare views |
| Business | Figures, deadlines, names | Summary first, action points, professional tone |
| General | The standard 9 checks | General structure hints only |

## 4. Architecture decision

**Two specialist generators plus one small classifier**, chosen for output quality.

| # | Model | Serves | Base model |
|---|---|---|---|
| 1 | Compress model | Token-efficient, Balanced | `google/flan-t5-base` (248M) |
| 2 | Enhance model | Performance | `google/flan-t5-base` (248M) |
| 3 | Persona classifier | Role = Auto | `all-MiniLM-L6-v2` + logistic regression |

Why:
- Compressing deletes words and enhancing adds them, so one small model would have the two jobs competing.
- Token-efficient and Balanced are the same job at different strengths, so they share one model through the `[level]` tag.
- Model B (agent working memory) is dropped: it never won on normal prompts.

This is a **modular pipeline with mode-based routing**, not an ensemble. An optional output-selection ensemble (new compress model vs old Model A, picked by the validator) can be added later.

flan-t5-large + LoRA is the upgrade path if base is not good enough. It takes about 5–9 h per run on a T4 and makes the app slower.

## 5. Inference pipeline

```
Request {prompt, mode, role}
 → Input checks + pre-clean (rules)
 → Role resolver (classifier if Auto; confidence < 0.6 → general)
 → Mode router
     Token-efficient → compress model  "compress [level=strong] [role=x]: …"
     Balanced        → compress model  "compress [level=light] [role=x]: …"
     Performance     → enhance model   "enhance [role=x]: …" + role guidelines
 → Validator (9 checks + MiniLM similarity + the role's protected terms)
 → Accepted result, or the original prompt with reasons
```

Acceptance by mode:
- **Token-efficient:** every check passes and at least 15% of tokens are saved.
- **Balanced:** every check passes, at least 1 token is saved, and similarity is ≥ 0.9.
- **Performance:** every check passes; tokens may go up, to at most about 3× the original.

Fallbacks: if the compress model fails, use the pre-clean result. If the enhance model fails, use the rule-based structure. Otherwise return the original prompt. The enhance model is loaded only on the first Performance request.

## 6. Datasets (final)

| Use | Dataset | Licence | Fields used | Rows (after cleaning) |
|---|---|---|---|---|
| Compress | `gravitee-io/dolly-15k-prompt-compression` | CC-BY-SA 3.0 | `original` → `compressed`; `compression_ratio` → level; `cosine_similarity` for filtering | ~8k |
| Compress | Own Model A data (MeetingBank-LLMCompressed + 24 seed pairs), `data/processed/` | CC BY-NC-SA | `input_text` → `target_text` | ~1.2k |
| Enhance | `THUDM/BPO` | Apache-2.0 | `prompt` → `optimized_prompt` | ~8k |
| Enhance (optional) | MePO / POP (GitHub MidiyaZhu/MePO) | check before use | raw → golden prompt | sample ~5k |
| Classifier train | `databricks/databricks-dolly-15k` | CC BY-SA 3.0 | `instruction`, `category` | 15k |
| Classifier test | `dpaleka/WildChat-2k-TypeTopic` | check card | prompt + type/topic | 1,880 |

Local copies already saved: `data/raw/bpo_github/` (BPO's 52k Alpaca rewrite set and 4 test sets).
Dropped: Tulu (not prompt-optimization data), image-prompt sets, tiny sets, WildChat-1M (not needed now).

## 7. How the features are learned (data design)

Every dataset is mapped to one shared format: `input`, `target`, plus `task`, `source`, `level` and `role` columns for balancing and evaluation. Other columns are used only for filtering.

Tag grammar:
```
compress [level=light|medium|strong] [role=developer|student|writer|researcher|business|general]: <prompt>
enhance [role=…]: <prompt>
```

- **Level** comes from gravitee's `compression_ratio`: ≥ 0.85 is light, 0.70–0.85 medium, < 0.70 strong. MeetingBank rows are strong.
- **Role** comes from the persona classifier.
- **Role-specific enhance targets:** BPO's improved prompt plus that role's guideline lines (3–4 wordings each, only when they apply, never conflicting with the prompt).
- **Cross-role copies:** the same prompt with two role tags and different targets, so the model has to use the tag.
- **Constraint augmentation:** an added "Do not…", number or limit sentence that the target keeps.
- **"Nothing to change" rows:** about 5% of compress rows, where target = input.
- Every tag combination needs at least about 1,000 rows. Sources are balanced, everything is shuffled together, and the split is 80/10/10 within each source.

## 8. Kaggle notebooks

| # | Notebook | Contains | Time |
|---|---|---|---|
| 01 | `01_persona_classifier` | Dolly → role mapping → MiniLM + logistic regression → test on WildChat-2k | ~10 min |
| 02 | `02_compress_model` | Data prep (gravitee + MeetingBank) → train → evaluate → save | ~3–4 h |
| 03 | `03_enhance_model` | Data prep (BPO + role guidelines, using 01's output) → train → evaluate → save | ~3–4 h |
| 04 | `04_evaluate_all` | The whole pipeline per mode and per role, compared with Model A | ~30 min |

Shared code (`rules.py`, `rule_validator.py`) lives in a private Kaggle dataset, `tepo-assets`. Notebooks pass outputs to each other with "Add Data → Notebook Output".
Total: about 7–9 GPU hours of the free 30 per week.

## 9. Training settings (both generators)

| Setting | Value |
|---|---|
| Model | `google/flan-t5-base`, full fine-tune (no LoRA) |
| Max length | input 256 / target 384 tokens |
| Optimizer | Adafactor, lr 1e-3 (fallback AdamW 3e-4) |
| Epochs | 3, early stopping |
| Batch | 8 × gradient accumulation 2, `group_by_length=True` |
| Precision | fp32 (T4 has no bf16; fp16 breaks T5) |
| Checkpoints | every epoch; pick the best by validator pass rate + tag compliance, not by loss |
| Start-up | 500-row, 1-epoch smoke test first, to measure seconds per step |

## 10. Required outputs from every notebook

Every training notebook must save **all of the following** to `/kaggle/working/<model_name>/`, and they must also be shown inline in the notebook.

**Data report**
- Cleaning funnel table (rows kept and dropped at each step, with the reason)
- Rows per source, task, level, role and split (table + bar chart)
- Input and target token-length histograms
- Compression-ratio histogram by level (compress) and tokens-added histogram (enhance)
- Role distribution bar chart
- 10 random training examples

**Training report**
- Training and validation loss curve
- Learning-rate curve
- Per-epoch metric curves: validator pass rate, ROUGE-L, average token change, tag compliance
- Training time, seconds per step, peak GPU memory, number of steps, best epoch

**Evaluation report**
- Metrics table per mode, per role and per level
- Validator failures per check (bar chart)
- Token-reduction distribution (compress) and tokens-added distribution (enhance)
- Level compliance: actual ratio per `[level]` tag (box plot)
- Role compliance: guideline presence per role (heatmap)
- Controllability test: one prompt × every tag, outputs side by side
- Comparison with Model A (bar chart: reduction %, pass rate, latency)
- 20 sample outputs and the 20 worst cases (error analysis)
- Classifier (notebook 01): accuracy, per-class precision/recall/F1, confusion matrix, confidence histogram

**Files**
- `model/` (weights, tokenizer, config, generation config)
- `figures/*.png`
- `metrics/metrics.json`, `metrics/metrics.csv`, `metrics/training_log.csv`, `trainer_state.json`, `training_config.json`
- `samples/sample_outputs.csv`, `samples/worst_cases.csv`
- `report.md`: an auto-generated summary with every figure and table embedded
- `README.md`: a model card (data, settings, results, limits, licence)
- `<model_name>.zip`: everything above, for one-click download

## 11. Success targets

| Area | Target |
|---|---|
| Token-efficient | ≥ 25% average reduction, ≥ 95% validator pass; beats Model A (14.3% reduction, 92.8% corruption rejection) |
| Balanced | ~100% pass, ≥ 5% saved, and light cuts less than strong |
| Performance | ≥ 60% LLM-judge wins against the original prompt, ≥ 95% validator pass |
| Classifier | ≥ 85% accuracy on WildChat-2k |
| Roles | Each role's output contains only its own guidelines |

## 12. Integration (after training, on the laptop)

- **API:** `POST /api/optimize` gets `mode` and `role`; the response adds `mode`, `role`, `role_source` (chosen or auto) and `added_guidance`.
- **Backend:** load the compress model and classifier at start-up, the enhance model lazily; mode-aware acceptance; role-protected terms in the validator.
- **Extension and dashboard:** a mode switch (⚡/⚖️/🚀), a role dropdown with "Detected: X", and token change shown as −N or +N.
- **Tests:** add tests for modes, roles, the classifier and the fallbacks.

## 13. Build order

1. `01_persona_classifier`
2. `02_compress_model`
3. `03_enhance_model`
4. `04_evaluate_all`
5. Backend wiring → extension and dashboard UI → tests → docs

## 14. Open questions

- MePO / POP and PAS data: is it downloadable, and under what licence?
- Teacher-distilled role data (BPO or MePO model on Kaggle) is a later upgrade, after the first evaluation.
- Whether to add the output-selection ensemble with Model A.

---

## Plan log

### 8 Dec 2026: Plan 2 created
- Decided: flan-t5-base, two specialist generators + persona classifier, trained on Kaggle.
- Decided: modes = Token-efficient / Balanced / Performance; roles = 6 + Auto.
- Decided: datasets in section 6; Tulu and Model B dropped.
- Decided: one notebook per model + one evaluation notebook.
- Added requirement: every notebook outputs the full data, training and evaluation report (section 10).

### 8 Dec 2026: Notebooks built
- All four Kaggle notebooks written and tested locally (see implementation.md §7).
- Small refinements during building: compress uses 384/256 tokens (to keep MeetingBank chunks); the best epoch is
  chosen by generation metrics rather than an early-stopping callback; levels come from the tiktoken ratio.
- Next: upload `tepo-assets`, run 01 → 02 (smoke test, then full) → 03 → 04 on Kaggle.

### 8 Dec 2026: Training moved from Kaggle to laptops
- Decided: train locally instead of Kaggle. Laptop notebooks in `notebooks/laptop/` (generated from the Kaggle ones by
  `make_laptop_notebooks.py`; setup in `notebooks/laptop/README.md`). Target machine: RTX 4060 laptop (8 GB VRAM,
  ~3–4 h for all four); this run uses the Intel Arc laptop (Core Ultra 5 125H, shared memory, ~9–12 h).
- Decided: trained models and all results are kept in `models/trained_models/<notebook>/` (model, figures, metrics, samples,
  report, executed notebook). Weights are git-ignored (~1 GB each) and need a separate backup.
- Result 01: classifier trained, but WildChat-2k accuracy is **37.8%** against the 85% target (Dolly/BPO held-out 70.3%).
  Main cause: training and test role labels come from two different rule mappings, not human labels; business (206)
  and writer (520) training rows are thin. Kept for now (role tags only steer guidelines); revisit after 04.
- Open: better role labels (human-labelled sample, or one shared mapping for train and test); align 04's WildChat
  mapping with 01 (`problem_solving` outside STEM).
- Next: 02 full run (training started 16:45) → 03 → 04 → backend integration (§12).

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
