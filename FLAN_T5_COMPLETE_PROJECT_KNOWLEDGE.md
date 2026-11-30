# Token-Efficient Prompt Optimization Using Fine-Tuned FLAN-T5 Models — Complete Technical Knowledge Base

> **Document Purpose:** Exhaustive, source-verified technical knowledge extraction from the `aiml` repository and `train2_work` artifacts. Every metric, hyperparameter, path, symbol name, and dataset count is directly observed from source files, executed notebooks, logs, and live verification runs. Items not present in the codebase or logs are explicitly marked as unavailable or unverified.

---

## 1. Project Overview

- **Project Title:** Token-Efficient Prompt Optimizer (TEPO)
- **Core Objective:** Shorten natural-language prompts locally on CPU (or GPU/XPU) without external LLM APIs (no Ollama, Qwen, or OpenAI calls at inference time), while preserving intent, instructions, constraints, negations, numbers, technical terms, output formats, and tone/style. A compressed candidate is accepted **only** if it passes all 9 deterministic rule checks, exceeds the semantic similarity threshold, and saves at least 1 `tiktoken` token; otherwise, the original prompt is returned unchanged with explicit rejection reasons.
- **System Components:**
  1. **Model A (Prompt Compressor):** Fine-tuned `google/flan-t5-small` (`trained_prompt_optimizer/`).
  2. **Model B (Agent Working-Memory Compressor):** Separately fine-tuned `google/flan-t5-small` (`~/train2_work/train2_outputs/final_model/`).
  3. **Semantic Evaluator:** `sentence-transformers/all-MiniLM-L6-v2` cosine similarity scorer (`backend/app/models/semantic_evaluator.py`).
  4. **Rule Engine & Validator:** Deterministic pre-cleaning (`rules.py`), 9-check validator (`rule_validator.py`), `tiktoken` token counter (`token_counter.py`), acceptance gate (`acceptance_engine.py`), and 0–100 candidate quality scorer (`quality.py`).
  5. **FastAPI Backend:** `backend/app/main.py` and `backend/app/api/routes.py` exposing `GET /api/health` and `POST /api/optimize`.
  6. **React + TypeScript Dashboard:** `frontend/` served via Vite (`http://localhost:5173`) with `/api` proxy to `http://127.0.0.1:8000`.
  7. **Chrome Extension (Manifest V3):** `chrome-extension/` providing a live floating panel on `chatgpt.com` / `chat.openai.com` (`chatgpt.js`) and a toolbar popup (`popup.html` / `popup.js`) for any webpage via `background.js` and `content.js`.

---

## 2. Complete Architecture

### End-to-End Inference Flow

```text
User Input (React UI / Chrome Extension / REST Client)
  │
  ▼  POST /api/optimize  {"prompt": "..."}
FastAPI Route (backend/app/api/routes.py :: optimize)
  │  Validates non-empty (422), <= 20,000 chars (413), models loaded (503)
  ▼
PromptOptimizer.optimize() (backend/app/services/prompt_optimizer.py)
  ├─► Line-break check (rules.has_line_structure): if '\n' in text -> reject, return original
  ├─► Normalization (rules.normalize_text)
  ├─► Pre-clean (rules.pre_clean): strips filler openings, duplicate sentences, wordy phrases
  │     └─► Adds rule_based_cleanup candidate if changed
  │
  ├─► Parallel Model Generation (ThreadPoolExecutor, same model_input to both):
  │     ├─► Model A (PromptCompressor): checks unsupported_characters -> beam search (prefix "compress: ")
  │     └─► Model B (load_model_b):     checks unsupported_characters -> beam search (MODEL_B_PREFIX)
  │
  ├─► Semantic Scoring (SemanticEvaluator.similarities): all-MiniLM-L6-v2 cosine similarity vs original
  ├─► Validation & Scoring (per candidate):
  │     ├─► rule_validator.validate() -> 9 checks
  │     ├─► token_counter.compute_token_stats() -> tiktoken (cl100k_base)
  │     ├─► acceptance_engine.decide() -> accepted iff all 9 checks pass & tokens_saved >= 1
  │     └─► quality.quality_score() -> 0–100 weighted score
  │
  └─► Selection:
        ├─► Best candidate per model (Model A, Model B) -> winner = max by (accepted, quality, tokens_saved)
        └─► Best accepted contender (Model A, Model B, or rule_based_cleanup) -> return optimized_prompt
            (or original_prompt if none accepted, with closest rejected candidate & reasons)
```

### Workspace & Artifact Directory Structure

```text
aiml/
├── README.md                                        # Project overview, Phase 11 eval, setup/run guide
├── report.md                                        # Technical summary of Model 1 & Model 2 + 10 sample runs
├── prompt_review.md                                 # Manual AI review of 12 Model A outputs
├── start.bat / stop.bat                             # Windows launchers for ports 8000 & 5173
├── requirements.txt                                 # Notebook/training Python packages
├── Token_Efficient_Prompt_Optimizer_VSCode.ipynb    # Model A training notebook
├── Token_Efficient_Prompt_Optimizer_VSCode.executed.ipynb  # Executed notebook with outputs & plots
├── trained_prompt_optimizer/                        # Model A checkpoint + weights + extracted plots/logs
├── checkpoints/                                     # Model A intermediate checkpoints (148, 222)
├── data/                                            # Reproducible copy of Model A dataset (export_training_data.py)
├── train 2/                                         # Model B training notebooks (train2.ipynb, train2_tuning.ipynb)
├── training_results/                                # Organized results under m1/, m2/, and sample_runs_10.*
├── backend/
│   ├── app/
│   │   ├── main.py                                  # FastAPI app, lifespan model loader, CORS, logging
│   │   ├── api/routes.py                            # /api/health, /api/optimize
│   │   ├── core/config.py                           # Settings dataclass (TEPO_* env vars)
│   │   ├── models/                                  # generator.py, semantic_evaluator.py
│   │   ├── schemas/                                 # request.py, response.py
│   │   └── services/                                # prompt_optimizer.py, rules.py, rule_validator.py,
│   │                                                # acceptance_engine.py, quality.py, token_counter.py
│   ├── eval/                                        # prompts.json (40 prompts), run_eval.py, results/
│   └── tests/                                       # 144 pytest tests (122 fast + 22 @pytest.mark.model)
├── frontend/                                        # React 19 + TypeScript + Vite dashboard
├── chrome-extension/                                # Manifest V3 extension
└── extension-tests/                                 # 73 Node/jsdom + live-backend tests

External to workspace (default Model B location):
C:\Users\Pavan Kumar P\train2_work\
├── train2_run.py, evaluate_test.py, train.log, eval.log
└── train2_outputs/
    ├── final_model/                                 # Model B weights, tokenizer, config, training_args.bin
    ├── evaluation/                                  # metrics.csv, test_predictions.csv
    └── loss_curve.png, training_log.csv, training_summary.json, sample_predictions.csv
```

---

## 3. Dataset Information

### Verification of Referenced Dataset Clues
- `https://huggingface.co/datasets/homerquan/mn-context-compression-dataset-v1`: **NOT used** anywhere in the inspected training notebooks, Python scripts, or `data/` files.
- `https://huggingface.co/datasets/pavan11112233/1234`: **NOT used** anywhere in the inspected training notebooks or `train2_run.py`. (The actual Model B dataset repo is `pavan11112233/token_dataset`.)

### Dataset 1A — MeetingBank-LLMCompressed (Used by Model A)
- **Repository ID / URL:** `microsoft/MeetingBank-LLMCompressed` (`https://huggingface.co/datasets/microsoft/MeetingBank-LLMCompressed`), introduced in the LLMLingua-2 paper (Pan et al., 2024; source MeetingBank from ACL 2023).
- **Licence:** CC BY-NC-SA 4.0.
- **Local Copy:** `data/raw/meetingbank_llmcompressed/data/train-00000-of-00001.parquet` (Parquet, ~131 MB).
- **Total Records:** **5,169** full meeting records; expanded chunk-by-chunk into **39,126** chunk pairs.
- **Columns:**
  - `idx`: meeting record ID.
  - `prompt`: full original meeting transcript.
  - `compressed_prompt`: full compressed meeting transcript.
  - `prompt_list`: list of original transcript chunks.
  - `compressed_prompt_list`: list of GPT-4-compressed chunk targets.
  - `summary`: meeting summary.
- **Chosen / Rejected Fields:** Not present (supervised SFT pairs only).
- **Sample Record (from `Token_Efficient_Prompt_Optimizer_VSCode.executed.ipynb`, Cell 11):**
  - `ORIGINAL`: `"Please refrain from profane or obscene speech. Direct your comments to council as a whole and refrain from individual or personal attacks..."` (27,515 -> 8,941 words at full-record level).

### Dataset 1B — Hand-Written Manual Seed Pairs (Used by Model A)
- **Source:** Hardcoded `MANUAL_SEED_PAIRS` in `Token_Efficient_Prompt_Optimizer_VSCode.executed.ipynb` and exported to `data/processed/manual_seed_pairs.csv`.
- **Total Records:** **24** pairs across 7 categories (`programming`: 5, `ai_ml`: 5, `technical`: 4, `educational`: 3, `repetitive`: 3, `output_format`: 2, `constraints`: 2). Written by an AI assistant and **not human-verified**.
- **Sample Record (`data/processed/train.csv`, row 1):**
  - `input_text`: `"Write a Python function that reverses a linked list. Please make sure that you explain the code line by line. The function should work in place and must not create a new list. Also include the time complexity and the space complexity at the end."`
  - `target_text`: `"Write an in-place Python function to reverse a linked list without creating a new list. Explain the code line by line and state the time and space complexity at the end."`
  - `source`: `manual_seed`, `origin`: `hand_written_unreviewed`, `group_id`: `manual_0`.

### Model A Combined Splits (`data/README.md` & `data/processed/*.csv`)
- **Columns in processed CSVs:** `input_text`, `target_text`, `source` (`meetingbank` / `manual_seed`), `origin`, `group_id`.
- **Splits:**
  - `train.csv`: **1,005** rows (986 MeetingBank + 19 `manual_seed`).
  - `train_upsampled_as_trained.csv`: **1,176** rows (986 MeetingBank + 19 `manual_seed` repeated 10× = 190 rows, shuffled with `seed=42`).
  - `validation.csv`: **121** rows (119 MeetingBank + 2 `manual_seed`).
  - `test.csv`: **126** rows (123 MeetingBank + 3 `manual_seed`).
  - `*.jsonl`: Same splits formatted with `"compress: "` prefix.

### Dataset 2 — `pavan11112233/token_dataset` (Used by Model B)
- **Repository ID / URL:** `pavan11112233/token_dataset` (`https://huggingface.co/datasets/pavan11112233/token_dataset`).
- **Downloaded Filenames & Format:** `smollm3_v3_sft_train.jsonl` and `smollm3_v3_sft_eval.jsonl` (JSON Lines, loaded via `hf_hub_download` in `C:\Users\Pavan Kumar P\train2_work\train2_run.py`).
- **Total Raw Records (observed in `train.log`):**
  - `train` file: **151,515** rows.
  - `eval` file: **15,030** rows.
  - Combined raw total: **166,545** rows.
- **Columns:** `['prompt', 'response', 'run_id', 'scenario', 'target_tokens', 'teacher_sources']`.
  - `prompt`: Structured agent working-memory compression instruction + protected fact ledger + `Input context:`.
  - `response`: Compressed structured memory using compact labels (`task:`, `constraints:`, `latest:`, `decisions:`, `evidence:`, `errors:`, `next:`, `refs:`, `warnings:`).
  - `run_id`: Document/budget identifier (400/800/1200 token budget variants share a prefix before `:`).
  - `scenario`, `target_tokens`, `teacher_sources`: Metadata fields (not fed to the model).
- **Chosen / Rejected Fields:** Not present (SFT `prompt` -> `response` pairs).
- **Actual Splits After Cleaning & 512/256 Token Filter (`train.log` & `training_summary.json`):**
  - After cleaning: 131,293 train, 14,796 eval.
  - After cross-split overlap removal & moving 70 docs from train to eval: `train = 130,717`, `validation = 1,524`, `test = 1,482`.
  - After `MAX_INPUT_LEN=512` / `MAX_TARGET_LEN=256` token filter: **`train = 17,872`**, **`validation = 540`**, **`test = 490`**.
- **Sample Record (`test_predictions.csv` / `sample_predictions.csv`):**
  - `prompt` (prefix): `"Compress this agent working-memory context.\n\nTarget tokens: 400\nProtected fact ledger: copy these exact spans if they are relevant and not private.\n- none\n\nReturn only compressed memory..."`
  - `reference`: `"task: preserve compression-relevant context\nevidence: and"`

---

## 4. Data Preprocessing

### Model A Preprocessing (`Token_Efficient_Prompt_Optimizer_VSCode.executed.ipynb` & `data/README.md`)
1. **Chunk Expansion:** Expanded 5,169 MeetingBank records (`prompt_list`, `compressed_prompt_list`) into 39,126 chunk pairs (0 misaligned/skipped).
2. **Normalization & Deduplication:** Normalized whitespace and curly quotes; checked missing/empty values (0 missing in raw MeetingBank).
3. **Quality Filtering (Flag & Drop):** Dropped pairs that were too short, not shorter than original (`flag_not_shorter`: 7 rows), had word compression ratio outside `[0.15, 0.90]`, or retained `< 50%` of numbers. Kept **37,332 of 39,126** pairs (95.4%) across 5,163 meetings.
4. **Sampling & Merging:** Randomly sampled 6,000 MeetingBank pairs (`seed=42`) and merged 24 `MANUAL_SEED_PAIRS` -> 6,024 rows (0 duplicate `input_text`).
5. **Token-Length Filtering:** Dropped **4,772** rows exceeding 512 FLAN-T5 tokens on input or target (no silent truncation), leaving **1,252** rows. (Notebook notes filtering before sampling would retain more data.)
6. **Group-Based Splitting (`group_split`, Cell 25):** 80/10/10 split by `group_id` within each `source` (`seed=42`), with assertions verifying zero shared `group_id` and zero identical `input_text` across `train`, `validation`, and `test`.
7. **Upsampling:** Repeated the 19 `manual_seed` training pairs 10× (`INSTRUCTION_UPSAMPLE = 10`) in the training split only, then shuffled (`seed=42`) -> 1,176 training rows.
8. **Tokenization (Cell 27):** Prepended `PREFIX = "compress: "` to `input_text`, tokenized with `AutoTokenizer.from_pretrained("google/flan-t5-small")` (`max_length=512`, `truncation=True`) and `text_target=batch["target_text"]` (`max_length=512`). Dynamic padding performed during batching via `DataCollatorForSeq2Seq(..., label_pad_token_id=-100, pad_to_multiple_of=8)`. Mean train tokens: 313 input (max 512), 144 target (max 391).

### Model B Preprocessing (`train2_run.py`, Sections 4–5)
1. **Missing & Type Filtering:** Kept rows where both `prompt` and `response` are non-empty strings.
2. **Normalization & Hashing:** `norm(s) = re.sub(r"\s+", " ", s).strip().lower()`; MD5 hash (`p_hash`) of normalized prompt and (`c_hash`) of `Input context:` substring.
3. **Deduplication & Conflict Removal:** Dropped exact `(p_hash, response)` duplicates, dropped prompts with conflicting targets (`nunique > 1`), and deduplicated by `p_hash`. Grouped variants by `doc = run_id.rsplit(":", 1)[0]`.
   - Raw `train`: 151,515 -> 131,293; raw `eval`: 15,030 -> 14,796.
4. **Leak-Free Splitting:** Removed `eval` rows overlapping `train` on `doc`, `c_hash`, or `p_hash` (leaving 2,430). Moved 70 whole documents from `train` to `eval` to satisfy `MIN_EVAL_ROWS = 3000`. Split `eval` 50/50 by `doc` into `validation` (1,524) and `test` (1,482), asserting zero overlap across all three pairs.
5. **Tokenization & Length Filtering:** Set `tokenizer.model_max_length = 10**9`, pre-filtered by character length (`<= MAX_INPUT_LEN * 8`, `<= MAX_TARGET_LEN * 8`), tokenized in batches of 256, and filtered strictly to `in_len <= 512` and `out_len <= 256` (no truncation). Retained **17,872** train, **540** validation, **490** test rows. Dynamic padding via `DataCollatorForSeq2Seq(..., label_pad_token_id=-100, pad_to_multiple_of=8)`.

---

## 5. Model Architecture

Both Model A and Model B use **`google/flan-t5-small`** (`T5ForConditionalGeneration`, `model_type: "t5"`):

| Parameter / Setting | Value (Verified from `config.json` & Notebook Outputs) |
|---|---|
| Architecture | `T5ForConditionalGeneration` (Encoder-Decoder Transformer) |
| Total Parameters | **77.0M** (verified in both Model A Cell 29 and Model B `train.log`) |
| `d_model` (hidden size) | 512 |
| `d_ff` (feed-forward size) | 1024 (`feed_forward_proj: "gated-gelu"`, `dense_act_fn: "gelu_new"`) |
| `num_layers` (encoder) / `num_decoder_layers` | 8 / 8 |
| `num_heads` / `d_kv` | 6 / 64 |
| `relative_attention_num_buckets` / `max_distance` | 32 / 128 |
| `dropout_rate` | 0.1 |
| `vocab_size` (model config / T5Tokenizer) | 32,128 (config) / 32,100 (T5 SentencePiece tokenizer) |
| Special Token IDs | `pad_token_id: 0`, `decoder_start_token_id: 0`, `eos_token_id: 1` |
| `tie_word_embeddings` | `true` in `config.json` (transformers warns `shared.weight` and `lm_head.weight` differ in checkpoints and keeps both untied as intended; `generator.py` explicitly warns NOT to pass `tie_word_embeddings=False`) |
| `transformers_version` | 5.24.1 |

### Model Directory Contents
- **Model A (`trained_prompt_optimizer/`):** `model.safetensors` (307,867,048 bytes), `config.json`, `generation_config.json`, `tokenizer.json` (2,424,069 bytes), `tokenizer_config.json`, `training_config.json`, `trainer_state.json`, `training_log.csv`, `eval_summary.csv`, `loss_curve.png`, `ratio_distribution.png`, `sample_runs_10.csv`, `sample_runs_10.json`.
- **Model B (`C:\Users\Pavan Kumar P\train2_work\train2_outputs\final_model\`):** `model.safetensors` (307,867,048 bytes), `config.json`, `generation_config.json`, `tokenizer.json` (2,424,069 bytes), `tokenizer_config.json`, `training_args.bin` (5,457 bytes), plus copied `loss_curve.png`, `training_log.csv`, `training_summary.json`, `metrics.csv`, `sample_predictions.csv`, `sample_runs_10.csv`, `sample_runs_10.json`.

---

## 6. Training and Fine-Tuning

| Setting | Model A (`trained_prompt_optimizer`) | Model B (`train2_outputs/final_model`) |
|---|---|---|
| Base Model | `google/flan-t5-small` | `google/flan-t5-small` |
| Task Input Prefix | `"compress: "` | `MODEL_B_PREFIX` (structured memory prompt) |
| Epochs | 3 | 3 planned; early-stopped at ~2.50 epochs (step 5,580 / 6,702) |
| Batch Size (train / eval) | 4 / 8 | 4 / 4 (on `xpu`) |
| Gradient Accumulation | 4 (effective batch = 16) | 2 (effective batch = 8) |
| Optimizer | AdamW (`Seq2SeqTrainer` default) | `adamw_torch` (`max_grad_norm = 1.0`) |
| Learning Rate & Schedule | `3e-4`, linear decay, `warmup_steps = 50` | `3e-4`, linear decay, `warmup_fraction = 0.05` |
| Weight Decay | 0.01 | 0.01 |
| Loss Function | Cross-entropy on shifted decoder tokens (`label_pad_token_id = -100`) | Cross-entropy on shifted decoder tokens (`label_pad_token_id = -100`) |
| Max Input / Target Tokens | 512 / 512 | 512 / 256 (on `xpu`) |
| Precision | `fp32` (`USE_BF16` off on non-bf16 / `fp16=False`) | `bf16` (`fp16=False`) |
| Device | Intel Arc Graphics (`xpu`), PyTorch `2.15.0+xpu` | Intel Arc Graphics (`xpu`), PyTorch `2.15.0+xpu` |
| Eval / Save Strategy | Every epoch (`save_total_limit = 2`, `load_best_model_at_end = True`) | Every 558 steps (`EVALS_PER_EPOCH = 4`, `save_total_limit = 3`, `EarlyStoppingCallback(patience=3)`) |
| Hyperparameter Tuning | Not run (fixed defaults in notebook) | `train2_tuning.ipynb` exists for `TUNE_LRS × TUNE_WDS` grid search, **but `train2_run.py` used fixed `lr=3e-4, wd=0.01`** (no `tuning_results.csv` present) |
| Intel Arc XPU Workaround | Patched `transformers.masking_utils.padding_mask_function` via `index_select` | Forward pre-hook `arc_mask_fix` converting 2D `attention_mask` to 4D additive float mask |

---

## 7. Training and Evaluation Evidence

### Model A Training & Validation Logs (`checkpoints/checkpoint-222/trainer_state.json`, `training_log.csv`)
- **Total Training Runtime:** `595.1021 s` (~9.9 min), `5.928 samples/s`, `0.373 steps/s`, `616.63 TFLOPs`, `train_loss = 5.7437`.
- **Step-wise Training Loss:** Step 25: `9.9549` -> Step 50: `6.8787` -> Step 75: `5.8658` -> Step 100: `5.3493` -> Step 125: `4.9392` -> Step 150: `4.8672` -> Step 175: `4.5898` -> Step 200: `4.5872`.
- **Epoch-wise Validation Loss:** Epoch 1 (step 74): `1.1554` -> Epoch 2 (step 148): `1.0552` -> Epoch 3 (step 222, best): **`1.0417`**.
- **Held-out Test Loss (Cell 33):** **`0.9955`**.

### Model B Training & Validation Logs (`training_results/m2/training_summary.json`, `training_log.csv`)
- **Total Training Runtime:** `5,654.2838 s` (~94.2 min), `7.895 samples/s`, `0.987 steps/s`, `5,672.33 TFLOPs`, `train_loss = 1.0122`.
- **Validation Loss Progression:**
  - Step 558 (ep 0.25): `0.5368` | Step 1,116 (ep 0.50): `0.4748` | Step 1,674 (ep 0.75): `0.4371` | Step 2,232 (ep 1.00): `0.4013`
  - Step 2,790 (ep 1.25): `0.4359` | Step 3,348 (ep 1.50): `0.4055` | **Step 3,906 (ep 1.75): `0.3916` (best)**
  - Step 4,464 (ep 2.00): `0.4120` | Step 5,022 (ep 2.25): `0.3978` | Step 5,580 (ep 2.50): `0.3964` (early-stopped).
- **Held-out Test Loss (`training_summary.json`):** **`0.3693`**.

---

## 8. Prompt Optimization Pipeline

Implemented across `backend/app/services/prompt_optimizer.py`, `backend/app/models/generator.py`, `backend/app/models/semantic_evaluator.py`, `backend/app/services/rules.py`, `backend/app/services/rule_validator.py`, `backend/app/services/token_counter.py`, `backend/app/services/acceptance_engine.py`, and `backend/app/services/quality.py`:

1. **Input Validation (`prompt_optimizer.py`):** Rejects blank/whitespace prompts (`InvalidPromptError` -> HTTP 422), prompts `> 20,000` chars (HTTP 413), and multi-line prompts (`rules.has_line_structure`, `"\n" in text.strip()`).
2. **Pre-Clean (`rules.pre_clean`):** Normalizes curly quotes and whitespace (`normalize_text`), strips polite/greeting openers (`remove_filler_openings`, e.g., `"Hello"`, `"Please"`, `"Can you"`, `"I want you to"` — guarded against stripping `"not"`), removes duplicate sentences (`remove_duplicate_sentences`), and replaces 8 wordy phrases (`replace_wordy_phrases`, e.g., `"in order to"` -> `"to"`).
3. **Unsupported Character Guard (`PromptCompressor.unsupported_characters`):** Probes T5 SentencePiece round-trip per non-alphanumeric character (`a{ch}b`); skips model generation if characters like `{ } < \ ^ ~ \` ` or astral emoji are deleted by the tokenizer.
4. **Chunking & Beam Search (`PromptCompressor.generate`):**
   - Splits prompts exceeding 512 T5 tokens at sentence boundaries (`_chunks`); refuses if a single sentence exceeds 512 T5 tokens.
   - Decoding parameters (`config.py`, `generator.py`): `num_beams = 4`, `num_candidates = 4` (`num_return_sequences = 4`), `early_stopping = True`, `max_new_tokens = max(8, n_input_tokens)`, `repetition_penalty = 1.2` (Model A) / `1.0` (Model B), `no_repeat_ngram_size = 0`.
5. **Token Counting (`token_counter.py`):** Uses `tiktoken` (`cl100k_base` default; configurable `o200k_base`) with `disallowed_special=()`.
6. **Semantic Similarity (`semantic_evaluator.py`):** Encodes `[original, *candidates]` with `all-MiniLM-L6-v2` (`normalize_embeddings=True`) and computes cosine similarity via dot product (`emb[1:] @ emb[0]`). Default threshold: `0.85`.
7. **9-Check Validation (`rule_validator.py :: validate`):**
   1. `intent_preservation` (semantic score >= threshold & first requirement coverage >= 0.5)
   2. `requirement_preservation` (every instruction sentence >= 0.5 stemmed content-word coverage)
   3. `constraint_preservation` (limits like `"under 250 words"`, conditions `"if/unless/otherwise/except"`, restrictions `"only/always"`)
   4. `technical_term_preservation` (lexicon + identifiers + proper nouns)
   5. `number_preservation` (digits and number words normalized, no missing or invented numbers)
   6. `negative_instruction_preservation` (`strict_negation=True`: `"Do not X"` must not degrade to `", not X"` or `"avoid X"`)
   7. `output_format_preservation` (`FORMAT_GROUPS`: JSON, CSV, table, bullets, numbered list, etc.)
   8. `tone_and_style_preservation` (`STYLE_GROUPS`: simple, detailed, polite, neutral, beginner-friendly, etc.)
   9. `missing_information_detection` (summary of checks 1–8 + non-empty check)
8. **Acceptance & Quality Ranking (`acceptance_engine.py`, `quality.py`):**
   - `decide()` accepts iff `missing_information == []` and `tokens_saved >= 1`.
   - `quality_score()` computes a 0–100 score across `meaning` (0.30), `completeness` (0.25), `instructions` (0.25), `clarity` (0.10), `conciseness` (0.10).
   - `_rank(e)` sorts candidates by `(accepted, quality_score, tokens_saved)`.

---

## 9. Dual-Model Implementation Audit

| Feature | Classification | Verified Source Evidence |
|---|---|---|
| Model A checkpoint integration | **Implemented** | `trained_prompt_optimizer/model.safetensors` loaded in `main.py::_load_models` |
| Model B checkpoint integration | **Implemented** | `~/train2_work/train2_outputs/final_model/model.safetensors` loaded via `generator.py::load_model_b` |
| Separate model weights | **Implemented** | Two independent `AutoModelForSeq2SeqLM` weights (Model A trained on MeetingBank+seeds; Model B on `token_dataset`) |
| Independent initialization | **Implemented** | Separate `PromptCompressor` instances (`repetition_penalty=1.2` + `"compress: "` vs `repetition_penalty=1.0` + `MODEL_B_PREFIX`) |
| Same input to both models | **Implemented** | `prompt_optimizer.py` line 121: `model_input = cleaned.text or original` passed to both |
| Independent optimization & two outputs | **Implemented** | Candidates tagged with `"A"` or `"B"` in `prompt_optimizer.py` line 150; no output chaining |
| Parallel execution | **Implemented** | `ThreadPoolExecutor(max_workers=len(runnable))` in `prompt_optimizer.py` lines 139–140 |
| Quality evaluation & candidate scoring | **Implemented** | `quality.py::quality_score()` computed per candidate |
| Winner selection | **Implemented** | `per_model` best + `winner = max(sorted(per_model), key=lambda n: _rank(per_model[n]))` |
| Final output integration (API & Web UI) | **Implemented** | `OptimizeResponse.winner`, `model_outputs`, rendered in `OptimizationResult.tsx` |
| Chrome Extension dual-model UI | **Not implemented** | `chrome-extension/` does not display `winner` or `model_outputs` |
| Automated dual-model unit/API tests | **Not implemented** | 0 tests in `backend/tests/` reference `compressor_b`, `model_b`, or `winner` |

**Live Verification Note:** Both models load (`model_a_loaded: true`, `model_b_loaded: true`) and execute in parallel. Because Model B was trained for agent working-memory compression (`task:`, `evidence:`, etc.), on general user prompts it emits compact memory labels (e.g., `"evidence: binary search"`), scoring lower (`35.1`–`65.7`) than Model A (`86.4`–`93.9`), so Model A wins on all 10 tested user prompts.

---

## 10. Application Implementation

- **Backend (`backend/`):** FastAPI `0.165.0`, Uvicorn `0.54.0`, Pydantic `2.14.4`, PyTorch `>=2.6`, Transformers `5.24.1`, SentencePiece `0.2.3`, Safetensors `0.8.0`, Sentence-Transformers `6.3.0`, Tiktoken `0.14.0`.
  - `GET /api/health` -> `HealthResponse` (`status`, `model_loaded`, `model_a_loaded`, `model_b_loaded`, `model_dir`, `model_b_dir`, `semantic_model_loaded`, `device`, `semantic_device`, `token_encoding`, `semantic_threshold`, `errors`).
  - `POST /api/optimize` -> `OptimizeResponse` (`original_prompt`, `optimized_prompt`, `original_tokens`, `optimized_tokens`, `tokens_saved`, `reduction_percentage`, `semantic_score`, `accepted`, `reason`, `source`, `validation`, `rejection_reasons`, `best_candidate`, `candidates`, `notes`, `timings_ms`, `winner`, `model_outputs`).
  - CORS allows `http://localhost:5173`, `http://127.0.0.1:5173`, and `chrome-extension://[a-p]{32}`.
- **Frontend (`frontend/`):** React `19.3.1`, TypeScript `7.0.2`, Vite `8.4.0`.
  - `vite.config.ts`: proxies `/api` to `http://127.0.0.1:8000`.
  - `Home.tsx`: polls `/api/health` every 3 s until `status === "ok"`.
  - `PromptInput.tsx`, `OptimizationResult.tsx`, `TokenStatistics.tsx`, `ValidationStatus.tsx`.
- **Chrome Extension (`chrome-extension/`):** Manifest V3 (`v1.2.0`), `background.js` (service worker with `AbortController` cancellation), `chatgpt.js` (2 s debounce auto-mode + manual mode floating panel), `popup.html`/`popup.js`, `content.js`.
- **Launchers:** `start.bat` / `stop.bat` manage ports `8000` and `5173` using `%USERPROFILE%\.venvs\aiml\Scripts\python.exe`.

---

## 11. Performance and Experimental Results

### Implemented vs Proposed Metrics
- **Implemented:** ROUGE-1, ROUGE-2, ROUGE-L (`rouge_score` in Model A notebook); MiniLM cosine similarity (`semantic_evaluator.py`, Model A notebook); tiktoken token reduction % (`token_counter.py`); rule-based retention rates (numbers, constraints, terms, protected facts, negations); F1 word overlap (`evaluate_test.py`); 0–100 `quality_score` (`quality.py`); CPU inference latency (`timings_ms`).
- **Not Implemented:** BLEU and Exact Match are **not** computed anywhere in the codebase.

### Model A Held-Out Test Results (`training_results/m1/eval_summary.csv`, 126 rows)
- Fine-tuned Model A vs Base FLAN-T5 (`compress:`): ROUGE-1 `0.743` vs `0.142`, ROUGE-2 `0.536` vs `0.067`, ROUGE-L `0.719` vs `0.129`, Input-Output Semantic `0.814` vs `0.360`, Ref-Output Semantic `0.894` vs `0.358`, Number Retention `0.950` vs `0.154`, Constraint Retention `0.699` vs `0.071`, Term Retention `0.616` vs `0.144`, Word Reduction `47.4%`, T5 Token Reduction `39.3%`.

### Model A Manual Review (`prompt_review.md`, 12 prompts)
- **5 PASS, 2 FAIL-MINOR, 5 FAIL-MAJOR**, average word reduction `18.4%`.

### Phase 11 Application Evaluation (`training_results/m1/app_eval/summary.md`, 40 prompts + 208 corruptions)
- **Prompts optimized:** 28 / 40 (70.0% — 21 by FLAN-T5, 7 by rule-based cleanup).
- **Mean reduction (accepted):** 14.3% (`9.8%` across all 40 prompts; 182 / 1,856 tokens saved).
- **Faithful compressions accepted:** 40 / 40 (100.0%).
- **Corruptions rejected:** 193 / 208 (92.8%; weakest: `swap_topic_word` 20/31 = 64.5%).
- **Median CPU latency:** 1.852 s total (1.750 s generation).

### Model B Held-Out Test Results (`training_results/m2/metrics.csv`, 490 rows)
- Trained Model B vs Untrained FLAN-T5: `overlap_with_dataset_answer_F1` `0.725` vs `0.153`, `protected_facts_kept` `0.953` vs `0.267`, `numbers_kept` `0.906` vs `0.235`, `negation_still_present` `0.602` vs `0.293`, `size_vs_input` `0.416` vs `0.300`, `repetitive_output` `0.012` vs `0.057`.

### Live 10-Sample Dual-Model Run (`training_results/sample_runs_10.csv`)
- **Accepted:** 9 / 10 (8 Model A, 1 `rule_based_cleanup`, 1 rejected).
- **Tokens saved:** 53 / 339 (**15.6%** overall reduction).
- **Winner:** Model A on 10 / 10 prompts (`86.4`–`93.9` vs Model B `35.1`–`65.7`).

### Automated Test Suites
- **Backend unit/API tests:** `pytest -m "not model"` -> **122 passed** (22 `@pytest.mark.model` tests deselected; full 144-test suite not re-run in this audit).
- **Frontend type-check:** `npm run typecheck` (`tsc --noEmit`) -> **passed**.
- **Extension tests:** 73 tests documented in `README.md` (`extension-tests/`), not executed in this audit.

---

## 12. Technical Theory

- **Prompt Engineering & Token Efficiency:** Structuring LLM inputs to maximize task accuracy while minimizing `tiktoken` BPE token count, latency, and API cost.
- **Prompt Compression:** Removing syntactic filler and redundancy while preserving semantic intent, constraints, negations, and quantities.
- **Tokenization:** Dual-tokenizer design — T5 SentencePiece (`vocab_size=32,100`) for model encoding/decoding, and OpenAI `tiktoken` (`cl100k_base` / `o200k_base`) for target LLM token accounting.
- **Transformer & Encoder-Decoder Architecture:** Multi-head self-attention in the encoder, masked self-attention + cross-attention in the decoder, gated-GELU feed-forward layers, and T5 relative position bias buckets (`32` buckets, max distance `128`).
- **T5 & FLAN-T5:** Text-to-Text Transfer Transformer (`Raffel et al., 2020`) extended with instruction fine-tuning across tasks (`Chung et al., 2022`), enabling prefix-conditioned sequence-to-sequence compression.
- **Transfer Learning & Supervised Fine-Tuning (SFT):** Adapting pretrained `google/flan-t5-small` weights via cross-entropy loss with teacher forcing (`label_pad_token_id = -100`) and AdamW + linear warmup/decay.
- **Model Inference & Decoding:** Deterministic beam search (`num_beams=4`, `early_stopping=True`) returning top-4 distinct candidates.
- **Hybrid Verification:** Combining dense sentence embeddings (`all-MiniLM-L6-v2` cosine similarity) with deterministic rule checks, because embedding similarity alone fails to penalize flipped negations or dropped numbers.

---

## 13. Relevant Research References

### Verified in Project Files
1. **LLMLingua-2 / MeetingBank-LLMCompressed:** Pan, Z., Wu, Q., Jiang, H., Xia, M., Luo, X., Zhang, J., Lin, Q., Rühle, V., Yang, Y., Lin, C.-Y., Zhao, H. V., Qiu, L., & Zhang, D. (2024). *LLMLingua-2: Data Distillation for Efficient and Faithful Task-Agnostic Prompt Compression*. arXiv:2403.12968 (cited in `data/README.md`).
2. **MeetingBank Dataset:** Hu, Y., Ganter, T., Deilamsalehy, H., Dernoncourt, F., Foroosh, H., & Liu, F. (2023). *MeetingBank: A Benchmark Dataset for Meeting Summarization*. ACL 2023 (`https://aclanthology.org/2023.acl-long.906/`, cited in `data/README.md`).

### Standard Literature Requiring Bibliographic Verification Before Final Citation
- **T5:** Raffel et al. (2020), *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer*, JMLR (verify exact volume/pages).
- **FLAN-T5:** Chung et al. (2022/2024), *Scaling Instruction-Finetuned Language Models*, arXiv:2210.11416 (verify publication details).
- **Transformer:** Vaswani et al. (2017), *Attention Is All You Need*, NeurIPS 2017.
- **Sentence-BERT / MiniLM:** Reimers & Gurevych (2019), *Sentence-BERT*, EMNLP 2019; Wang et al. (2020), *MiniLM*, NeurIPS 2020.
- **ROUGE:** Lin (2004), *ROUGE: A Package for Automatic Evaluation of Summaries*, ACL Workshop.

---

## 14. Tables and Mathematical Equations

### Hardware & Software Specifications (Verified on Local Machine)
- **CPU:** Intel(R) Core(TM) Ultra 5 125H (14 cores, 18 logical processors)
- **GPU:** Intel(R) Arc(TM) Graphics (`xpu`)
- **RAM:** 16 GB (per `README.md`; WMI query omitted RAM field)
- **OS:** Microsoft Windows 11 (`10.0.26300.0`)
- **Python / Node:** Python `3.14.2`, PyTorch `2.15.0+xpu`, Transformers `5.24.1`, Node.js `24.12` (per `README.md`)

### Mathematical Equations Used in the System

1. **Token Reduction Percentage** (`backend/app/services/token_counter.py`):
   $$\text{Tokens Saved} = T_{\text{orig}} - T_{\text{opt}}$$
   $$\text{Reduction (\%)} = \begin{cases} \dfrac{T_{\text{orig}} - T_{\text{opt}}}{T_{\text{orig}}} \times 100, & T_{\text{orig}} > 0 \\ 0.0, & T_{\text{orig}} = 0 \end{cases}$$

2. **Cosine Semantic Similarity** (`backend/app/models/semantic_evaluator.py`, unit-normalized embeddings $\hat{u}, \hat{v}$):
   $$\text{sim}(x, y) = \frac{\mathbf{e}(x) \cdot \mathbf{e}(y)}{\|\mathbf{e}(x)\|_2 \, \|\mathbf{e}(y)\|_2} = \hat{\mathbf{e}}(x) \cdot \hat{\mathbf{e}}(y)$$

3. **Candidate Quality Score (0–100)** (`backend/app/services/quality.py`):
   $$Q = 100 \times \left(0.30\,S_{\text{meaning}} + 0.25\,R_{\text{completeness}} + 0.25\,R_{\text{instructions}} + 0.10\,C_{\text{clarity}} + 0.10\,C_{\text{conciseness}}\right)$$
   where $C_{\text{clarity}} = \dfrac{|\text{unique word trigrams}|}{|\text{total word trigrams}|}$ (or $1.0$ if $<3$ words), and $C_{\text{conciseness}} = \min\!\left(1.0, \max\!\left(0.0, \dfrac{\text{Reduction (\%)}}{50.0}\right)\right)$.

4. **Sequence-to-Sequence Cross-Entropy Loss** (standard FLAN-T5 SFT objective):
   $$\mathcal{L}(\theta) = -\sum_{t=1}^{T} \log P_\theta(y_t \mid y_{<t}, x)$$
   (padded target positions masked with `label_pad_token_id = -100`).

---

## 15. Required Figure Placeholders

- `[IMAGE: Transformer Encoder-Decoder Architecture]`
- `[IMAGE: FLAN-T5-Small Model Architecture]`
- `[IMAGE: Dataset Preprocessing & Splitting Workflow (Model A & Model B)]`
- `[IMAGE: MeetingBank Compression Ratio Distribution (training_results/m1/ratio_distribution.png)]`
- `[IMAGE: Model A Training vs Validation Loss Curve (training_results/m1/loss_curve.png)]`
- `[IMAGE: Model B Training vs Validation Loss Curve (training_results/m2/loss_curve.png)]`
- `[IMAGE: Dual-Model Prompt Optimization Pipeline Architecture]`
- `[IMAGE: FastAPI Backend & React/Extension System Architecture]`
- `[IMAGE: React Dashboard Screenshot (Original vs Optimized, Winner, Validation Checks)]`
- `[IMAGE: Chrome Extension Floating Panel on ChatGPT Screenshot]`

---

## 16. Source Code Evidence Index

- **Backend Entry & Routes:** `backend/app/main.py` (`_load_models`, `create_app`), `backend/app/api/routes.py` (`health`, `optimize`), `backend/app/core/config.py` (`Settings`, `from_env`)
- **ML Models:** `backend/app/models/generator.py` (`PromptCompressor`, `load_model_b`, `MODEL_B_PREFIX`, `_patch_xpu_padding_mask`), `backend/app/models/semantic_evaluator.py` (`SemanticEvaluator`)
- **Pipeline & Validation:** `backend/app/services/prompt_optimizer.py` (`PromptOptimizer.optimize`, `_rank`), `backend/app/services/rules.py`, `backend/app/services/rule_validator.py` (`validate`), `backend/app/services/acceptance_engine.py` (`decide`), `backend/app/services/quality.py` (`quality_score`), `backend/app/services/token_counter.py` (`compute_token_stats`)
- **Training & Data:** `Token_Efficient_Prompt_Optimizer_VSCode.executed.ipynb`, `data/export_training_data.py`, `train 2/train2.ipynb`, `train 2/train2_tuning.ipynb`, `C:\Users\Pavan Kumar P\train2_work\train2_run.py`, `C:\Users\Pavan Kumar P\train2_work\evaluate_test.py`
- **Evaluation:** `backend/eval/run_eval.py`, `backend/eval/prompts.json`
- **Frontend & Extension:** `frontend/vite.config.ts`, `frontend/src/services/api.ts`, `frontend/src/pages/Home.tsx`, `frontend/src/components/OptimizationResult.tsx`, `frontend/src/components/PromptInput.tsx`, `frontend/src/components/TokenStatistics.tsx`, `frontend/src/components/ValidationStatus.tsx`, `chrome-extension/manifest.json`, `chrome-extension/background.js`, `chrome-extension/popup.js`, `chrome-extension/content.js`

---

## 17. Missing Information and Verification Checklist

- **Unavailable / Not Implemented:**
  - `homerquan/mn-context-compression-dataset-v1` and `pavan11112233/1234` are **not present** in any training script.
  - **BLEU** and **Exact Match** metrics are **not implemented** anywhere in the codebase.
  - **Human review verdicts** (`backend/eval/results/human_review.csv`) are not yet filled by a human reviewer.
  - **Hyperparameter tuning logs (`tuning_results.csv`)**: `train2_tuning.ipynb` defines a grid search, but Model B (`train2_run.py`) was trained with fixed `lr=3e-4, wd=0.01`.
  - **Automated dual-model tests**: No unit/API tests in `backend/tests/` cover `compressor_b`, `winner`, or `model_outputs`.
  - **Signed-in ChatGPT DOM verification**: Documented in `README.md` as unverified.
- **Not Re-Run During This Audit:**
  - Full `@pytest.mark.model` backend suite (22 tests) and `extension-tests/` (73 Node tests) were not re-executed in this final pass.


---
---

# PART II: CHAPTER-WISE INFORMATION & EVIDENCE EXTRACTION (FOR REPORT FORMATTING)

> The following sections organize the verified project facts, code snippets, datasets, and experimental evidence strictly according to the requested chapter and subsection numbering (`1.1`–`6.2`, `References`, `Appendix A`, `Appendix B`).

---

## Chapter 1: Introduction

### 1.1 Terminology
- **Natural Language Processing (NLP):** Computational processing and transformation of human language; used here for text normalization, sentence segmentation, stem-based keyword matching (`backend/app/services/rules.py`), and neural sequence-to-sequence compression.
- **Large Language Model (LLM):** Transformer-based language models (e.g., GPT-3.5, GPT-4, GPT-4o, Claude, Gemini, Llama) whose input cost and latency scale with token count (`backend/app/services/token_counter.py`).
- **Prompt Optimization:** Rewriting or cleaning user prompts to reduce token count while preserving intent, instructions, constraints, negations, numbers, technical terms, formats, and tone (`backend/app/services/prompt_optimizer.py`).
- **Token Efficiency:** Minimizing target LLM tokens (`tiktoken` `cl100k_base` / `o200k_base`) without degrading downstream task requirements (`tokens_saved >= 1`).
- **Fine-Tuning:** Adapting pretrained `google/flan-t5-small` weights (77.0M parameters) via supervised sequence-to-sequence training on domain-specific compression datasets (`Token_Efficient_Prompt_Optimizer_VSCode.executed.ipynb`, `train2_run.py`).
- **FLAN-T5:** Instruction-tuned encoder-decoder Transformer family (`T5ForConditionalGeneration`); this project uses `google/flan-t5-small` for both Model A and Model B.

### 1.2 Scope and Relevance
- **In Scope:** Local CPU/GPU/XPU inference via FastAPI (`backend/app/main.py`), dual-model FLAN-T5 candidate generation (`trained_prompt_optimizer/` and `~/train2_work/train2_outputs/final_model/`), MiniLM semantic similarity (`all-MiniLM-L6-v2`), 9-check deterministic rule validation, React + TypeScript dashboard (`frontend/`), and Manifest V3 Chrome extension (`chrome-extension/`).
- **Boundaries & Known Limitations (`README.md`, `prompt_optimizer.py`):**
  - English-only rules and models.
  - Multi-line prompts (`"\n"` in stripped text) are returned unchanged because FLAN-T5 flattens line breaks.
  - Prompts containing characters deleted by the T5 SentencePiece tokenizer (`{ } < \ ^ ~ \` ` or astral emoji) skip neural generation and use only rule-based pre-cleaning.
  - Token counts are exact for `tiktoken` encodings (`cl100k_base`, `o200k_base`) and estimates for other LLM providers.

### 1.3 Motivation
- Verbose prompts containing greetings (`"Hello, please..."`), polite openers (`"Can you..."`, `"I want you to..."`), wordy phrases (`"in order to"`, `"due to the fact that"`), and duplicate sentences inflate token usage, API cost, and latency.
- Off-the-shelf base `google/flan-t5-small` removes 91%–93% of tokens by discarding essential content (`eval_summary.csv`: number retention 13%, constraint retention 3%, ROUGE-L 0.12).
- Pure embedding similarity (`all-MiniLM-L6-v2`) cannot detect flipped negations or dropped numbers (e.g., `"using recursion"` vs `"without using recursion"` scored `0.925` cosine similarity in `semantic_evaluator.py`).

### 1.4 Problem Statement
Design and implement a local, API-free prompt optimization system that shortens verbose English prompts using fine-tuned FLAN-T5 models while guaranteeing—via hybrid semantic and deterministic rule validation—that no candidate is accepted unless all constraints, negations, numbers, technical terms, formats, and tone/style requirements remain intact and at least 1 `tiktoken` token is saved.

### 1.5 Objectives
1. Fine-tune `google/flan-t5-small` (Model A) on compressed prompt/transcript pairs to achieve high content retention (`>= 90%` number retention observed: `95.0%`) and meaningful ROUGE-L (`0.719` vs `0.129` base).
2. Integrate a second fine-tuned `google/flan-t5-small` model (Model B) in a parallel dual-model architecture with automated quality scoring (`0–100`) and winner selection.
3. Implement a 9-check deterministic rule validator + `all-MiniLM-L6-v2` semantic gate (`threshold = 0.85`) achieving `100%` acceptance on faithful compressions and `>= 90%` rejection on synthetic corruptions (measured `92.8%` on 208 cases).
4. Deliver a complete local application stack: FastAPI backend (`:8000`), React dashboard (`:5173`), and Chrome Extension (MV3) with `tiktoken` savings reporting.

### 1.6 Summary
Chapter 1 establishes the terminology, scope, motivation, problem statement, and measurable objectives grounded in the implemented `aiml` repository.

---

## Chapter 2: Literature Survey

### 2.1 Literature Survey
- **Existing Methods & Relevant Papers:**
  - **LLMLingua-2 (`Pan et al., 2024`, arXiv:2403.12968 — verified in `data/README.md`):** Data distillation from GPT-4 on `MeetingBank` (`Hu et al., 2023`, ACL 2023) to train extractive/distilled prompt compressors (`microsoft/MeetingBank-LLMCompressed`).
  - **T5 (`Raffel et al., 2020`, JMLR — *requires bibliographic detail verification*):** Unified text-to-text encoder-decoder Transformer using task prefixes and relative position embeddings.
  - **FLAN-T5 (`Chung et al., 2022`, arXiv:2210.11416 — *requires bibliographic detail verification*):** Instruction-tuned T5 improving zero-shot and fine-tuned generalization across NLP tasks.
  - **Sentence-BERT / MiniLM (`Reimers & Gurevych, 2019`; `Wang et al., 2020` — *requires bibliographic detail verification*):** Dense bi-encoder embeddings (`all-MiniLM-L6-v2`) for fast cosine semantic similarity.
- **Model Comparisons (Observed in Project):**
  - Base `google/flan-t5-small` vs Fine-tuned Model A (`eval_summary.csv`): Base removes 91.1%–92.8% tokens destructively (ROUGE-L `0.124`–`0.129`, constraint retention `0.028`–`0.071`); Fine-tuned Model A achieves ROUGE-L `0.719`, number retention `0.950`, constraint retention `0.699`.
  - Untrained `flan-t5-small` vs Fine-tuned Model B (`metrics.csv`): F1 overlap `0.153 -> 0.725`, protected facts `0.267 -> 0.953`, numbers `0.235 -> 0.906`.
- **Limitations & Research Gap:**
  - Neural compression models frequently weaken prohibitions (`"Do not X"` -> `", not X"`) or drop tone/detail words (`prompt_review.md`: 5 PASS, 2 FAIL-MINOR, 5 FAIL-MAJOR on 12 prompts).
  - Semantic similarity alone misses single-token negation/number flips (`semantic_evaluator.py`).
  - **Gap Addressed:** Combining fine-tuned seq2seq generation with deterministic 9-check rule validation and strict fail-safe fallback to the original prompt.

### 2.2 Functional Requirements
- **Inputs:** JSON `{"prompt": "<string>"}` via `POST /api/optimize` (`OptimizeRequest`, max `20,000` chars, non-blank).
- **Outputs:** JSON `OptimizeResponse` containing `optimized_prompt`, `original_tokens`, `optimized_tokens`, `tokens_saved`, `reduction_percentage`, `semantic_score`, `accepted`, `reason`, `source` (`model` | `rule_based_cleanup` | `original`), `validation` (9 checks), `candidates`, `winner` (`A` | `B`), `model_outputs`, `notes`, `timings_ms`.
- **Core Features:** Health readiness endpoint (`GET /api/health`), pre-cleaning, parallel dual-model beam search, chunking >512 T5 tokens, T5 unsupported-character detection, 9-check validation, quality scoring, React UI, and Chrome Extension live ChatGPT panel + popup.

### 2.3 Hardware Requirements (Verified on Actual Machine)
- **Processor:** Intel(R) Core(TM) Ultra 5 125H (14 cores, 18 logical processors).
- **GPU (used for Training):** Intel(R) Arc(TM) Graphics (`xpu`).
- **RAM:** 16 GB (per `README.md`).
- **Operating System:** Microsoft Windows 11 (`10.0.26300.0`).
- **Inference Hardware:** Runs locally on CPU (median `1.85 s` per prompt in Phase 11 eval; `1.32–3.27 s` in 10-sample dual-model run).

### 2.4 Software Requirements (Verified from `backend/requirements.txt`, `requirements.txt`, `frontend/package.json`)
- **Runtime:** Python `3.14.2`, Node.js `24.12`.
- **ML & NLP:** `torch==2.15.0+xpu` (requirements: `torch>=2.6`), `transformers==5.24.1`, `sentencepiece==0.2.3`, `safetensors==0.8.0`, `sentence-transformers==6.3.0`, `tiktoken==0.14.0`, `datasets`, `accelerate>=0.26`, `rouge_score`, `scikit-learn`, `pandas`, `matplotlib`.
- **Backend:** `fastapi==0.165.0`, `uvicorn[standard]==0.54.0`, `pydantic==2.14.4`, `pytest==9.2.0`, `httpx==0.29.0`.
- **Frontend:** `react@^19.3.1`, `react-dom@^19.3.1`, `typescript@^7.0.2`, `vite@^8.4.0`, `@vitejs/plugin-react@^6.3.0`.
- **Training Environment:** Local VS Code Jupyter (`Token_Efficient_Prompt_Optimizer_VSCode.executed.ipynb`) and local Python runner (`train2_run.py`, also Kaggle/Colab-compatible with `IS_KAGGLE` detection).

### 2.5 Summary
Chapter 2 summarizes verified research foundations, functional specifications, and exact hardware/software versions used across training and deployment.

---

## Chapter 3: Design of the System

### 3.1 Theory and Concepts
- **Transformer & T5 Architecture (`config.json`):** `T5ForConditionalGeneration` encoder-decoder with 8 encoder + 8 decoder layers, `d_model=512`, `d_ff=1024` (`gated-gelu`), 6 attention heads (`d_kv=64`), relative attention (`32` buckets, max distance `128`), 77.0M parameters.
- **Tokenization:** T5 SentencePiece (`vocab_size=32,100`) for seq2seq generation; `tiktoken` (`cl100k_base` / `o200k_base`) for target LLM token accounting.
- **Sequence-to-Sequence Learning & Fine-Tuning:** Teacher-forced conditional generation minimizing cross-entropy loss over shifted target tokens with `label_pad_token_id = -100`.
- **Evaluation Metrics:** ROUGE-1/2/L, MiniLM cosine similarity, `tiktoken` reduction %, F1 word overlap, rule-based retention checks, and 0–100 `quality_score`. (BLEU and Exact Match are not implemented.)

### 3.2 Dataset Description
- **Model A Datasets:**
  1. `microsoft/MeetingBank-LLMCompressed` (`data/raw/meetingbank_llmcompressed/data/train-00000-of-00001.parquet`, 131 MB, 5,169 meetings -> 39,126 chunks, CC BY-NC-SA 4.0).
  2. `MANUAL_SEED_PAIRS` (`data/processed/manual_seed_pairs.csv`, 24 AI-written instruction pairs across 7 categories).
  - **Splits (`data/processed/`):** `train.csv` (1,005), `train_upsampled_as_trained.csv` (1,176 with 10× upsampled seed pairs), `validation.csv` (121), `test.csv` (126).
- **Model B Dataset:**
  - `pavan11112233/token_dataset` (`smollm3_v3_sft_train.jsonl`: 151,515 rows; `smollm3_v3_sft_eval.jsonl`: 15,030 rows; columns: `prompt`, `response`, `run_id`, `scenario`, `target_tokens`, `teacher_sources`).
  - **Splits after leak-free grouping & 512/256 token filter (`train.log`):** `train = 17,872`, `validation = 540`, `test = 490`.

### 3.3 Design and Methodology
- **Data Preparation:** Whitespace/quote normalization, deduplication, compression-ratio filtering (`[0.15, 0.90]` for Model A), strict token-length filtering (512/512 for Model A, 512/256 for Model B, no silent truncation), and leak-free document/group splitting verified by assertions.
- **Training Workflow:** AdamW + linear LR schedule (`3e-4`), `weight_decay = 0.01`, `fp32` (Model A) / `bf16` (Model B) on Intel Arc `xpu` with XPU padding-mask workarounds.
- **Validation & Optimization Methodology:** Beam search (`num_beams=4`, `num_candidates=4`) -> MiniLM semantic scoring -> 9 deterministic rule checks -> `tiktoken` savings gate -> `quality_score()` ranking.

### 3.4 System Architecture
- **Frontend:** React + Vite SPA (`:5173`) polling `/api/health` every 3 s and submitting prompts to `/api/optimize`.
- **Chrome Extension:** MV3 service worker (`background.js`) mediating all HTTP calls to `127.0.0.1:8000` with `AbortController` cancellation, paired with `chatgpt.js` floating panel and `popup.js`.
- **Backend & Dual-Model Pipeline:** FastAPI `lifespan` loads Model A, Model B, and MiniLM once into `app.state`. `PromptOptimizer.optimize()` runs Model A and Model B in parallel via `ThreadPoolExecutor`, competes them alongside `rule_based_cleanup`, selects `winner`, and returns `OptimizeResponse`.

### 3.5 Tools and APIs
- **Hugging Face `transformers` & `datasets` & `huggingface_hub`:** Model loading, tokenization, `Seq2SeqTrainer`, dataset download.
- **`sentence-transformers` & `tiktoken`:** Semantic embeddings (`all-MiniLM-L6-v2`) and LLM token counting.
- **FastAPI + Uvicorn + Pydantic:** REST API (`/api/health`, `/api/optimize`, `/docs` OpenAPI).
- **React + Vite + TypeScript:** Dashboard UI and `/api` dev proxy.

### 3.6 Summary
Chapter 3 details the theoretical foundations, verified datasets, preprocessing methodology, dual-model architecture, and API/tool stack.

---

## Chapter 4: Implementation and Testing

### 4.1 Implementation Requirements
- Virtual environment at `%USERPROFILE%\.venvs\aiml`, packages from `backend/requirements.txt` and `requirements.txt`, Node dependencies in `frontend/` and `extension-tests/`.
- Environment configuration via `TEPO_*` variables or `backend/.env` (`backend/.env.example`), including `TEPO_MODEL_DIR`, `TEPO_MODEL_B_DIR`, `TEPO_SEMANTIC_THRESHOLD=0.85`, `TEPO_STRICT_NEGATION=true`, `TEPO_TOKEN_ENCODING=cl100k_base`, `TEPO_DEVICE=cpu`.

### 4.2 Implementation Tool Features
- **VS Code Jupyter & Python Scripts:** Executed notebook (`Token_Efficient_Prompt_Optimizer_VSCode.executed.ipynb`) for Model A; `train2_run.py` (exported from `train 2/train2.ipynb`, with `IS_KAGGLE` / local `xpu` support) for Model B.
- **FastAPI Lifespan & Threading:** Synchronous `POST /api/optimize` runs CPU inference in FastAPI's thread pool; `PromptCompressor._lock` serializes model calls safely.
- **Chrome Extension MV3:** `MutationObserver` + URL monitor + 1 s watchdog keep the floating panel attached across ChatGPT React re-renders.

### 4.3 Code Snippets with Explanation

1. **Dual-Model Parallel Execution (`backend/app/services/prompt_optimizer.py`, lines 121–153):**
```python
model_input = cleaned.text or original      # both models receive this same text
models = {k: m for k, m in (("A", self.compressor), ("B", self.compressor_b)) if m is not None}
# ... unsupported_characters check per model ...
with ThreadPoolExecutor(max_workers=len(runnable)) as pool:
    futures = {name: pool.submit(m.generate, model_input) for name, m in runnable.items()}
```
*Explanation:* Both loaded compressors receive the identical pre-cleaned string and generate 4 beam candidates concurrently.

2. **Quality Score & Winner Selection (`backend/app/services/quality.py`, lines 13–42 & `prompt_optimizer.py`, lines 178–182):**
```python
WEIGHTS = {"meaning": 0.30, "completeness": 0.25, "instructions": 0.25, "clarity": 0.10, "conciseness": 0.10}
# ...
winner = max(sorted(per_model), key=lambda n: _rank(per_model[n]), default=None)
```
*Explanation:* Ranks each model's best candidate by `(accepted, quality_score, tokens_saved)`.

3. **Token Savings Calculation (`backend/app/services/token_counter.py`, lines 63–72):**
```python
original_tokens = count_tokens(original, encoding_name)
optimized_tokens = count_tokens(optimized, encoding_name)
saved = original_tokens - optimized_tokens
pct = round(saved / original_tokens * 100, 2) if original_tokens else 0.0
```

4. **Intel Arc XPU Mask Workaround (`backend/app/models/generator.py`, lines 80–92):**
Replaces `transformers.masking_utils.padding_mask_function` using `index_select` to avoid `UR_RESULT_ERROR_OUT_OF_RESOURCES` on Intel Arc drivers.

5. **FastAPI Optimize Route (`backend/app/api/routes.py`, lines 35–48):**
Validates model readiness (503), max length (413), blank prompt (422), and returns `OptimizeResponse.from_outcome(outcome)`.

### 4.4 Testing
- **Backend Unit & API Tests (`backend/tests/`):** 144 total tests (`122` fast tests with `FakeCompressor`/`FakeEvaluator` + `22` `@pytest.mark.model` tests). Running `pytest -m "not model"` on `2026-11-30` yielded **122 passed in 2.25 s**.
  - *Gap:* Zero automated tests cover `compressor_b`, `winner`, or `model_outputs`.
- **Frontend Type-Check (`frontend/`):** `npm run typecheck` (`tsc --noEmit`) passed with 0 errors.
- **Extension Tests (`extension-tests/`):** 73 tests documented in `README.md` (not re-executed in this audit).
- **Live Dual-Model Verification:** Executed via FastAPI `TestClient` with `Settings.from_env()` on 10 prompts (`training_results/sample_runs_10.csv`): `GET /api/health` returned `model_a_loaded: true`, `model_b_loaded: true`, `status: "ok"`.

### 4.5 Summary
Chapter 4 documents the implementation environment, key code modules, error handling (413/422/503), and verified test evidence.

---

## Chapter 5: Results and Analysis

### 5.1 Results
- **Model A Held-Out Test (`training_results/m1/eval_summary.csv`, 126 rows):** ROUGE-1 `0.743`, ROUGE-2 `0.536`, ROUGE-L `0.719`, semantic (in-out) `0.814`, semantic (ref-out) `0.894`, number retention `0.950`, constraint retention `0.699`, term retention `0.616`, word reduction `47.4%`, token reduction `39.3%`.
- **Model B Held-Out Test (`training_results/m2/metrics.csv`, 490 rows):** `overlap_with_dataset_answer_F1 = 0.725`, `protected_facts_kept = 0.953`, `numbers_kept = 0.906`, `negation_still_present = 0.602`, `size_vs_input = 0.416`, `repetitive_output = 0.012`.
- **Phase 11 Application Eval (`training_results/m1/app_eval/summary.md`, 40 prompts):** 28/40 optimized (70.0%), mean reduction `14.3%` on accepted (`9.8%` overall), 40/40 faithful accepted, 193/208 corruptions rejected (`92.8%`), median CPU latency `1.852 s`.
- **10-Sample Live Dual-Model Run (`training_results/sample_runs_10.csv`):** 9/10 accepted (8 Model A, 1 `rule_based_cleanup`, 1 rejected), `53 / 339` tokens saved (`15.6%`), Model A winner on 10/10 prompts (`86.4–93.9` vs Model B `35.1–65.7`).

### 5.2 Benchmarking and Analysis
- **Model A vs Base FLAN-T5:** Fine-tuning improved ROUGE-L from `0.129` to `0.719` (+0.590) and number retention from `0.154` to `0.950`.
- **Model B vs Untrained FLAN-T5:** Fine-tuning improved F1 overlap from `0.153` to `0.725` and protected-fact retention from `0.267` to `0.953`.
- **Model A vs Model B in Production:** Model A produces fluent compressed user prompts, whereas Model B emits structured memory tags (`task:`, `evidence:`, `refs:`) because of its `pavan11112233/token_dataset` training objective. Consequently, the validator rejects Model B on standard prompts and selects Model A.

### 5.3 Innovative Component
- **Status: Implemented (Code + Live Execution Verified).**
- **Components:**
  1. **Dual-Model Parallel Competition:** Model A (`compress: `) and Model B (`MODEL_B_PREFIX`) run concurrently on the same pre-cleaned prompt via `ThreadPoolExecutor`.
  2. **Hybrid 9-Check + MiniLM Gate:** Prevents semantic-only false positives (negation flips, dropped numbers, lost formats).
  3. **0–100 Quality Scoring & Automated Winner Selection:** `quality_score()` ranks candidates across meaning (30%), completeness (25%), instructions (25%), clarity (10%), and conciseness (10%).

### 5.4 Summary
Chapter 5 presents all measured training, held-out, corruption, and live dual-model benchmark results.

---

## Chapter 6: Conclusion

### 6.1 Conclusion
- **Achievements:** Delivered a complete local, API-free prompt optimization system with two independently fine-tuned `google/flan-t5-small` models, a 9-check + MiniLM safety gate, FastAPI backend, React dashboard, and Chrome extension.
- **Findings:** Pure neural compression frequently drops negations or tone words; pairing FLAN-T5 with deterministic rule checks eliminates silent meaning loss (`100%` faithful acceptance, `92.8%` corruption rejection) while saving `14.3%`–`15.6%` tokens on accepted prompts.
- **Limitations:** Multi-line prompts are skipped; English-only; `swap_topic_word` corruptions pass `35.5%` of the time (`20/31` caught); Model B is specialized for agent memory rather than general user prompts; no automated dual-model unit tests exist yet.

### 6.2 Future Scope
1. Retrain Model B on human-verified instruction-prompt compression pairs (preserving negations and tone) so both models compete symmetrically on user prompts.
2. Add multi-line/code-aware structural compression that preserves formatting tokens outside FLAN-T5.
3. Add automated `pytest` cases for `compressor_b`, `winner`, and `model_outputs`, and surface dual-model scores in the Chrome extension UI.
4. Collect human evaluation verdicts in `backend/eval/results/human_review.csv` and benchmark quantized/ONNX CPU inference for sub-second latency.

---

## References
- **Verified in Repository (`data/README.md`):**
  1. Pan, Z., et al. (2024). *LLMLingua-2: Data Distillation for Efficient and Faithful Task-Agnostic Prompt Compression*. arXiv:2403.12968. Dataset: `microsoft/MeetingBank-LLMCompressed`.
  2. Hu, Y., et al. (2023). *MeetingBank: A Benchmark Dataset for Meeting Summarization*. ACL 2023 (`https://aclanthology.org/2023.acl-long.906/`).
  3. Model B Dataset: `https://huggingface.co/datasets/pavan11112233/token_dataset`.
- **Standard Architecture & Library References (*verify exact publication metadata before final bibliography*):**
  4. Vaswani, A., et al. (2017). *Attention Is All You Need*. NeurIPS 2017.
  5. Raffel, C., et al. (2020). *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer*. JMLR.
  6. Chung, H. W., et al. (2022). *Scaling Instruction-Finetuned Language Models* (FLAN-T5). arXiv:2210.11416.
  7. Reimers, N., & Gurevych, I. (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*. EMNLP 2019.
  8. Lin, C.-Y. (2004). *ROUGE: A Package for Automatic Evaluation of Summaries*. ACL Workshop.
  9. Official Documentation: Hugging Face Transformers (`5.24.1`), PyTorch (`2.15.0`), FastAPI (`0.165.0`), Tiktoken (`0.14.0`), React (`19.3.1`).

---

## Appendix A: Dataset Sample

### A.1 Model A — Manual Seed Pair (`data/processed/train.csv`, `manual_0`)
- **Input:** `"Write a Python function that reverses a linked list. Please make sure that you explain the code line by line. The function should work in place and must not create a new list. Also include the time complexity and the space complexity at the end."`
- **Target:** `"Write an in-place Python function to reverse a linked list without creating a new list. Explain the code line by line and state the time and space complexity at the end."`

### A.2 Model A — MeetingBank Chunk Pair (`data/processed/train.csv`, `mb_1874`)
- **Input:** `"Any protest against Council Bill 1477 must be filed with the Council offices no later than noon on Monday, February 4th, 2019."`
- **Target:** `"Protest against Council Bill 1477 filed Council offices noon Monday, February 4th, 2019."`

### A.3 Model B — Agent Working-Memory Sample (`training_results/m2/sample_predictions.csv`)
- **Prompt Template:** `"Compress this agent working-memory context.\n\nTarget tokens: 400\nProtected fact ledger: copy these exact spans if they are relevant and not private.\n- none\n\nReturn only compressed memory. Use compact labels: task, constraints, latest, decisions, evidence, errors, next, refs, warnings.\nIf protected facts cannot fit, include: warnings: required_facts_exceed_budget target_tokens=400\n\nInput context:\n..."`
- **Reference:** `"task: preserve compression-relevant context\nevidence: and"`
- **Model B Prediction:** `"task: preserve compression-relevant context evidence: quantized model"`

---

## Appendix B: Screenshots

- `[IMAGE: Model A Training vs Validation Loss Curve (training_results/m1/loss_curve.png)]`
- `[IMAGE: MeetingBank Chunk Compression Ratio Distribution (training_results/m1/ratio_distribution.png)]`
- `[IMAGE: Model B Training vs Validation Loss Curve (training_results/m2/loss_curve.png)]`
- `[IMAGE: React Dashboard — Accepted Prompt with Dual-Model Winner & Validation Checks]`
- `[IMAGE: React Dashboard — Rejected Prompt Showing Missing Information Reasons]`
- `[IMAGE: FastAPI Swagger Interactive Docs (/docs) & Health Endpoint (/api/health)]`
- `[IMAGE: Chrome Extension Floating Live Panel on ChatGPT]`
- `[IMAGE: Chrome Extension Toolbar Popup on General Webpage]`
