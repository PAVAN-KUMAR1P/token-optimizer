# Token-Efficient Prompt Optimizer — Model 1 & Model 2 Technical Report

## 1. Executive Summary

The **Token-Efficient Prompt Optimizer (TEPO)** runs a dual-model local inference pipeline built on `google/flan-t5-small` (77.0M parameters) paired with `sentence-transformers/all-MiniLM-L6-v2`, `tiktoken`, and a 9-check deterministic rule validator. Both models are independently trained, saved on disk with full weights, training logs, evaluation metrics, and loss graphs, and wired into the FastAPI backend and React dashboard.

- **Model 1 (Model A — Prompt Compressor)**: Fine-tuned on `microsoft/MeetingBank-LLMCompressed` plus 24 hand-written instruction pairs (1,176 upsampled training rows) with prefix `"compress: "`. Trained for 3 epochs on Intel Arc (`xpu`) in ~595 s (`test_loss = 0.9955`).
- **Model 2 (Model B — Agent Working-Memory Compressor)**: Fine-tuned on `pavan11112233/token_dataset` (17,872 training rows) using a structured working-memory instruction template (`MODEL_B_PREFIX`). Trained in `bf16` on Intel Arc (`xpu`) for 5,580 steps (~2.5 epochs, early stopping; `best_val_loss = 0.3916`, `test_loss = 0.3693`).

---

## 2. Stored Weights, Graphs, and Artifacts

All training results, graphs, logs, and evaluation CSVs are organized under [training_results/](training_results/) (`m1/` and `m2/`), and are also stored alongside each model's weights (`trained_prompt_optimizer/` for Model 1 and `~/train2_work/train2_outputs/final_model/` for Model 2).

### Model 1 (`training_results/m1/` & `trained_prompt_optimizer/`)

| Artifact | Purpose | Location |
|---|---|---|
| Model weights | Fine-tuned `flan-t5-small` weights (307.9 MB) | [model.safetensors](trained_prompt_optimizer/model.safetensors) |
| Model & generation config | Architecture & decoding defaults | [config.json](trained_prompt_optimizer/config.json), [generation_config.json](trained_prompt_optimizer/generation_config.json) |
| Tokenizer | SentencePiece T5 tokenizer (vocab 32,100) | [tokenizer.json](trained_prompt_optimizer/tokenizer.json), [tokenizer_config.json](trained_prompt_optimizer/tokenizer_config.json) |
| Training config & state | Hyperparameters & step-by-step trainer history | [training_config.json](training_results/m1/training_config.json), [trainer_state.json](training_results/m1/trainer_state.json), [training_log.csv](training_results/m1/training_log.csv) |
| Held-out test summary | 126-row test metrics vs base FLAN-T5 | [eval_summary.csv](training_results/m1/eval_summary.csv) |
| App evaluation (Phase 11) | 40-prompt & 208-corruption evaluation files | [app_eval/summary.md](training_results/m1/app_eval/summary.md), [app_eval/](training_results/m1/app_eval/) |
| Loss curve graph | Training vs validation loss (steps 25–222) | [loss_curve.png](training_results/m1/loss_curve.png) |
| Dataset ratio graph | MeetingBank chunk compression ratio histogram | [ratio_distribution.png](training_results/m1/ratio_distribution.png) |
| Intermediate checkpoints | Epoch 2 & Epoch 3 full trainer checkpoints | [checkpoints/checkpoint-148/](checkpoints/checkpoint-148/), [checkpoints/checkpoint-222/](checkpoints/checkpoint-222/) |

### Model 2 (`training_results/m2/` & `%USERPROFILE%\train2_work\train2_outputs\final_model\`)

| Artifact | Purpose | Location |
|---|---|---|
| Model weights | Fine-tuned `flan-t5-small` weights (307.9 MB) | `C:\Users\Pavan Kumar P\train2_work\train2_outputs\final_model\model.safetensors` |
| Model & generation config | Architecture, decoding defaults & training args | `final_model\config.json`, `final_model\generation_config.json`, `final_model\training_args.bin` |
| Tokenizer | SentencePiece T5 tokenizer | `final_model\tokenizer.json`, `final_model\tokenizer_config.json` |
| Training summary & log | Run metadata & 123-row step/eval log | [training_summary.json](training_results/m2/training_summary.json), [training_log.csv](training_results/m2/training_log.csv) |
| Evaluation metrics | Test comparison (490 rows) vs baselines | [metrics.csv](training_results/m2/metrics.csv), [sample_predictions.csv](training_results/m2/sample_predictions.csv) |
| Full test predictions | 490 test prompts, references, trained & baseline outputs | [test_predictions.csv](training_results/m2/test_predictions.csv) |
| Loss curve graph | Training vs validation loss (steps 1–5,580) | [loss_curve.png](training_results/m2/loss_curve.png) |

---

## 3. Model 1 (Model A) — Training & Evaluation Details

### Configuration & Dataset
- **Base model**: `google/flan-t5-small` (77.0M parameters), prefix `"compress: "`, max input/target length `512 / 512`.
- **Dataset**: 986 `microsoft/MeetingBank-LLMCompressed` rows + 19 hand-written instruction pairs upsampled 10x (190 rows) = **1,176 train** / **121 validation** / **126 test** rows (80/10/10 split by source document).
- **Hyperparameters**: 3 epochs, learning rate `3e-4`, batch size `4`, gradient accumulation `4` (effective batch 16), weight decay `0.01`, seed `42`, device `xpu` (Intel Arc Graphics).
- **Training runtime**: `595.10 s` (222 optimizer steps), final `train_loss = 5.7437`, `test_loss = 0.9955`.

### Validation Loss Progression
| Step | Epoch | Validation Loss |
|---:|---:|---:|
| 74 | 1.0 | 1.1554 |
| 148 | 2.0 | 1.0552 |
| 222 | 3.0 | **1.0417** |

### Visual Artifacts (Model 1)

**Training vs Validation Loss (`training_results/m1/loss_curve.png`)**

![Model 1 Training vs Validation Loss](training_results/m1/loss_curve.png)

**MeetingBank Chunk Compression Ratio Distribution (`training_results/m1/ratio_distribution.png`)**

![MeetingBank Compression Ratio Distribution](training_results/m1/ratio_distribution.png)

### Held-Out Test Evaluation (126 Rows: 123 MeetingBank + 3 Manual Seed)
From [training_results/m1/eval_summary.csv](training_results/m1/eval_summary.csv):

| Model Variant | Word Red % | Token Red % | ROUGE-1 | ROUGE-2 | ROUGE-L | Sem (In-Out) | Sem (Ref-Out) | Number Ret. | Constraint Ret. | Term Ret. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base (`compress:`) | 91.2% | 91.1% | 0.142 | 0.067 | 0.129 | 0.360 | 0.358 | 0.154 | 0.071 | 0.144 |
| Base (instruction prompt) | 93.0% | 92.8% | 0.136 | 0.066 | 0.124 | 0.383 | 0.406 | 0.128 | 0.028 | 0.142 |
| **Fine-tuned (Model 1)** | **47.4%** | **39.3%** | **0.743** | **0.536** | **0.719** | **0.814** | **0.894** | **0.950** | **0.699** | **0.616** |

### Application-Level Evaluation (Phase 11 — 40 New Prompts + 208 Corruptions)
From [training_results/m1/app_eval/summary.md](training_results/m1/app_eval/summary.md) (`semantic_threshold = 0.85`, `cl100k_base`, CPU):
- **Optimized prompts accepted**: 28 / 40 (70.0% — 21 from FLAN-T5, 7 from rule-based cleanup)
- **Mean token reduction (accepted prompts)**: 14.3% (9.8% across all 40 prompts: 182 of 1,856 tokens saved)
- **Faithful hand-written compressions accepted**: 40 / 40 (100.0%)
- **Synthetic corruptions rejected**: 193 / 208 (92.8%)
- **Median CPU request latency**: 1.85 s (1.75 s generation)

---

## 4. Model 2 (Model B) — Training & Evaluation Details

### Configuration & Dataset
- **Base model**: `google/flan-t5-small`, precision `bf16` on Intel Arc (`xpu`).
- **Dataset**: `pavan11112233/token_dataset` — **17,872 train** / **540 validation** / **490 test** rows.
- **Task format (`MODEL_B_PREFIX`)**: Structured agent working-memory compression using compact labels (`task`, `constraints`, `latest`, `decisions`, `evidence`, `errors`, `next`, `refs`, `warnings`) and a protected fact ledger.
- **Hyperparameters**: `max_input_len = 512`, `max_target_len = 256`, `learning_rate = 3e-4`, per-device batch `4`, gradient accumulation `2` (effective batch 8), planned steps `6,702` (3 epochs), early stopping patience `3`.
- **Training runtime**: `5,654.28 s` (~94.2 min), stopped at **5,580 steps** (~2.5 epochs). `best_val_loss = 0.3916` (at step 3,906), `test_loss = 0.3693`.

### Validation Loss Progression
| Step | Epoch | Validation Loss |
|---:|---:|---:|
| 558 | 0.25 | 0.5368 |
| 1,116 | 0.50 | 0.4748 |
| 1,674 | 0.75 | 0.4371 |
| 2,232 | 1.00 | 0.4013 |
| 2,790 | 1.25 | 0.4359 |
| 3,348 | 1.50 | 0.4055 |
| **3,906** | **1.75** | **0.3916** *(best)* |
| 4,464 | 2.00 | 0.4120 |
| 5,022 | 2.25 | 0.3978 |
| 5,580 | 2.50 | 0.3964 |

### Visual Artifact (Model 2)

**Training vs Validation Loss (`training_results/m2/loss_curve.png`)**

![Model 2 Training vs Validation Loss](training_results/m2/loss_curve.png)

### Held-Out Test Evaluation (490 Rows)
From [training_results/m2/metrics.csv](training_results/m2/metrics.csv):

| Metric | Trained (Model 2) | Untrained FLAN-T5 | First Part of Input | Dataset Reference |
|---|---:|---:|---:|---:|
| `size_vs_input` | 0.416 | 0.300 | 0.411 | 0.400 |
| `code_names_paths_kept` | 0.344 | 0.392 | 0.413 | 0.327 |
| `words_not_in_input` | 0.141 | 0.078 | 0.022 | 0.133 |
| `repetitive_output` | 0.012 | 0.057 | 0.018 | 0.000 |
| `overlap_with_dataset_answer_F1` | **0.725** | 0.153 | 0.279 | 1.000 |
| `protected_facts_kept` | **0.953** | 0.267 | 0.448 | 1.000 |
| `numbers_kept` | **0.906** | 0.235 | 0.433 | 0.930 |
| `negation_still_present` | **0.602** | 0.293 | 0.503 | 0.558 |

---

## 5. Dual-Model Backend, Frontend & Verification Status

### Architecture Connection
1. **Model Loading** ([backend/app/main.py](backend/app/main.py), [backend/app/core/config.py](backend/app/core/config.py)):
   - `app.state.compressor` loads Model A (`trained_prompt_optimizer/`).
   - `app.state.compressor_b` loads Model B (`~/train2_work/train2_outputs/final_model/` via `load_model_b()`).
   - `app.state.evaluator` loads `sentence-transformers/all-MiniLM-L6-v2`.
2. **Parallel Inference & Ranking** ([backend/app/services/prompt_optimizer.py](backend/app/services/prompt_optimizer.py), [backend/app/services/quality.py](backend/app/services/quality.py)):
   - Both models receive the exact same `model_input` (`rules.pre_clean(original)`) and execute in parallel via `ThreadPoolExecutor`.
   - Every candidate is scored by `tiktoken`, MiniLM cosine similarity, the 9 rule checks, and `quality_score()` (30% meaning, 25% completeness, 25% instructions, 10% clarity, 10% conciseness).
   - The winning model (`winner: "A" | "B"`) and `model_outputs` are returned in `OptimizeResponse` and displayed in [OptimizationResult.tsx](frontend/src/components/OptimizationResult.tsx).

### Live Verification & Test Results
- **Live dual-model FastAPI `TestClient` run** (`Settings.from_env()`):
  - `GET /api/health` -> `200 OK`: `status: "ok"`, `model_a_loaded: true`, `model_b_loaded: true`, `semantic_model_loaded: true`, `errors: []`.
  - `POST /api/optimize` (binary search prompt) -> `200 OK`: Model A scored `86.4`, Model B scored `47.7` (`"evidence: binary search"`), `winner: "A"`.
- **Behavioral note**: Because Model B was trained on `pavan11112233/token_dataset` for structured agent working-memory compression (`MODEL_B_PREFIX`), on general user prompts it outputs compact memory labels (`evidence: ...`) and typically loses to Model A under the prompt-preservation checks.
- **Automated tests**:
  - `pytest -m "not model"` (fake models): **122 passed** (22 `@pytest.mark.model` tests deselected).
  - `frontend` `npm run typecheck` (`tsc --noEmit`): **passed** with 0 errors.
  - **Gap**: Zero automated unit/API tests currently exercise `compressor_b`, `winner`, or `model_outputs`.

---

## 6. 10 Sample Dual-Model Prompt Runs

Full raw outputs are saved in [training_results/sample_runs_10.csv](training_results/sample_runs_10.csv) and [training_results/sample_runs_10.json](training_results/sample_runs_10.json).

- **Accepted**: 9 / 10 (8 via Model 1 / A, 1 via `rule_based_cleanup`, 1 rejected with original kept).
- **Total tokens saved**: 53 / 339 tokens (**15.6%** overall reduction across all 10 prompts).
- **Winner across all 10 runs**: Model A (scores `86.4`–`93.9` vs Model B `35.1`–`65.7`).

### Summary Table

| # | Category | Orig Tok | Final Tok | Saved | Accepted | Source | Winner | Model A Score | Model B Score | Semantic | Time (ms) |
|---:|---|---:|---:|---:|:---:|---|---:|---:|---:|---:|---:|
| 1 | Technical | 26 | 16 | 10 (38.5%) | Yes | `model` | A | 93.6 | 49.1 | 0.8622 | 1321.1 |
| 2 | Programming | 30 | 30 | 0 (0.0%) | No | `original` | A | 86.4 | 47.7 | 0.9801 | 1727.2 |
| 3 | Email / Constraints | 38 | 32 | 6 (15.8%) | Yes | `model` | A | 92.1 | 35.1 | 0.9650 | 1471.1 |
| 4 | Repetitive / Rules | 31 | 25 | 6 (19.4%) | Yes | `model` | A | 92.9 | 65.7 | 0.9678 | 1857.9 |
| 5 | Databases / Format | 28 | 26 | 2 (7.1%) | Yes | `model` | A | 90.8 | 36.0 | 0.9785 | 1322.6 |
| 6 | AI / ML | 38 | 34 | 4 (10.5%) | Yes | `model` | A | 91.3 | 43.7 | 0.9737 | 2092.1 |
| 7 | Data / CSV | 37 | 28 | 9 (24.3%) | Yes | `model` | A | 93.9 | 57.1 | 0.9691 | 1757.4 |
| 8 | Debugging / Constraints | 37 | 36 | 1 (2.7%) | Yes | `rule_based_cleanup` | A | 87.6 | 42.5 | 0.9919 | 3269.9 |
| 9 | Product Copy | 41 | 31 | 10 (24.4%) | Yes | `model` | A | 93.9 | 47.1 | 0.9669 | 3065.6 |
| 10 | Architecture / Comparison | 33 | 28 | 5 (15.2%) | Yes | `model` | A | 91.9 | 36.4 | 0.9620 | 2877.0 |

### Detailed Inputs & Outputs

1. **Technical** (`Accepted`, 26 → 16 tok, −38.5%)
   - **Original**: `Hello, please can you explain how DNS works in simple terms? Keep it under 150 words and include 3 bullet points.`
   - **Model A** (`93.6`, accepted): `Explain DNS simple terms under 150 words, including 3 bullet points.`
   - **Model B** (`49.1`, rejected): `evidence: DNS`
   - **Final**: `Explain DNS simple terms under 150 words, including 3 bullet points.`
2. **Programming** (`Rejected: tone/style missing: detailed.`, 30 → 30 tok, 0.0%)
   - **Original**: `Explain binary search in Python. Give me a detailed step-by-step explanation with an example. Do not use recursion. Keep the explanation beginner-friendly.`
   - **Model A** (`86.4`, rejected): `Explain binary search in Python. Explain step-by-step explanation with an example. Do not use recursion. Keep the beginner-friendly explanation.`
   - **Model B** (`47.7`, rejected): `evidence: binary search`
   - **Final**: Original prompt returned unchanged.
3. **Email / Constraints** (`Accepted`, 38 → 32 tok, −15.8%)
   - **Original**: `I want you to write a polite email to my manager requesting leave on 15 March and 16 March. Keep it brief, add a subject line, and do not mention the reason.`
   - **Model A** (`92.1`, accepted): `Write a polite email to my manager requesting leave on 15 March and 16 March. Keep it brief, add a subject line, no mention the reason.`
   - **Model B** (`35.1`, rejected): `evidence: email - manager`
   - **Final**: `Write a polite email to my manager requesting leave on 15 March and 16 March. Keep it brief, add a subject line, no mention the reason.`
4. **Repetitive / Rules** (`Accepted`, 31 → 25 tok, −19.4%)
   - **Original**: `Please give me useful tips for exam preparation. I want tips that are useful for studying. List exactly 6 tips and keep each tip to one sentence.`
   - **Model A** (`92.9`, accepted): `Give useful tips for exam preparation, want tips useful for studying. List exactly 6 tips, keep each to one sentence.`
   - **Model B** (`65.7`, rejected): `keep: useful tips for exam`
   - **Final**: `Give useful tips for exam preparation, want tips useful for studying. List exactly 6 tips, keep each to one sentence.`
5. **Databases / Format** (`Accepted`, 28 → 26 tok, −7.1%)
   - **Original**: `Compare SQL and NoSQL databases in a table with at least 4 rows. Mention scalability and schema flexibility. Do not include pricing details.`
   - **Model A** (`90.8`, accepted): `Compare SQL NoSQL databases in a table with at least 4 rows, scalability and schema flexibility. Do not include pricing details.`
   - **Model B** (`36.0`, rejected): `evidence: SQL`
   - **Final**: `Compare SQL NoSQL databases in a table with at least 4 rows, scalability and schema flexibility. Do not include pricing details.`
6. **AI / ML** (`Accepted`, 38 → 34 tok, −10.5%)
   - **Original**: `Can you please explain gradient descent to a beginner? Mention the learning rate and what happens if it is too high or too low. Keep it under 200 words and do not use formulas.`
   - **Model A** (`91.3`, accepted): `Explain gradient descent to a beginner. Mention the learning rate and what happens if it is too high or too low. Keep it under 200 words and no formulas.`
   - **Model B** (`43.7`, rejected): `refs: gradient descent`
   - **Final**: `Explain gradient descent to a beginner. Mention the learning rate and what happens if it is too high or too low. Keep it under 200 words and no formulas.`
7. **Data / CSV** (`Accepted`, 37 → 28 tok, −24.3%)
   - **Original**: `Please extract the name, date, and amount from the invoice text below. Return the result as a CSV row with columns name, date, and amount. Do not write any explanation.`
   - **Model A** (`93.9`, accepted): `Extract name, date, amount from invoice text below, return result as CSV row with columns name, date, amount. Write no explanation.`
   - **Model B** (`57.1`, rejected): `task: preserve compression-relevant context evidence: CSV`
   - **Final**: `Extract name, date, amount from invoice text below, return result as CSV row with columns name, date, amount. Write no explanation.`
8. **Debugging / Constraints** (`Accepted via rule_based_cleanup`, 37 → 36 tok, −2.7%)
   - **Original**: `Write a Python function that checks whether a number is prime. Please make sure the code is efficient, add comments, and do not use any external libraries. Include 2 test cases.`
   - **Model A** (`87.6`, rejected — dropped `"efficient"`): `Write a Python function that checks if a number is prime, add comments, and do not use external libraries. Include 2 test cases.`
   - **Model B** (`42.5`, rejected): `task: preserve compression-relevant context evidence: Python - checks`
   - **Final** (`rule_based_cleanup`): `Write a Python function that checks whether a number is prime. Make sure the code is efficient, add comments, and do not use any external libraries. Include 2 test cases.`
9. **Product Copy** (`Accepted`, 41 → 31 tok, −24.4%)
   - **Original**: `I would like you to write a product description for a 750 ml steel water bottle. It must be between 50 and 70 words. Mention that it is leak proof and use a friendly tone.`
   - **Model A** (`93.9`, accepted): `Write a product description for a 750 ml steel water bottle between 50 and 70 words. Mention it is leak proof and use a friendly tone.`
   - **Model B** (`47.1`, rejected): `evidence: product description`
   - **Final**: `Write a product description for a 750 ml steel water bottle between 50 and 70 words. Mention it is leak proof and use a friendly tone.`
10. **Architecture / Comparison** (`Accepted`, 33 → 28 tok, −15.2%)
    - **Original**: `Could you compare REST and GraphQL APIs for a mobile app? Provide 5 bullet points covering caching, over-fetching, and versioning. Keep the tone neutral.`
    - **Model A** (`91.9`, accepted): `Compare REST and GraphQL APIs for mobile app. Provide 5 bullet points covering caching, over-fetching, versioning. Keep tone neutral.`
    - **Model B** (`36.4`, rejected): `task: preserve compression-relevant context evidence: REST`
    - **Final**: `Compare REST and GraphQL APIs for mobile app. Provide 5 bullet points covering caching, over-fetching, versioning. Keep tone neutral.`
