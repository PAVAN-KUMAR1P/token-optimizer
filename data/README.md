# Dataset used in this project (Model A)

This folder holds a copy of the data used to train **Model A** (`trained_prompt_optimizer/`), exported by [export_training_data.py](export_training_data.py). The script re-runs the data-preparation cells of the training notebook with the training run's settings.

> For **Model B** (`train 2/`), the model was trained separately on [`pavan11112233/token_dataset`](https://huggingface.co/datasets/pavan11112233/token_dataset); see [report.md](../report.md) and [FLAN_T5_COMPLETE_PROJECT_KNOWLEDGE.md](../FLAN_T5_COMPLETE_PROJECT_KNOWLEDGE.md) for details.

**Verified exact copy:**
- Every row count matches the outputs recorded in `Token_Efficient_Prompt_Optimizer_VSCode.executed.ipynb`.
- The first training example matches the one the training run printed, character for character.

## Files

| File | Rows | Contents |
|---|---|---|
| `processed/train.csv` | 1,005 | Training split: 986 MeetingBank + 19 hand-written pairs |
| `processed/train_upsampled_as_trained.csv` | 1,176 | Training rows exactly as fed to the trainer, with hand-written pairs repeated 10× and shuffled (seed 42) |
| `processed/validation.csv` | 121 | 119 MeetingBank + 2 hand-written |
| `processed/test.csv` | 126 | 123 MeetingBank + 3 hand-written; the held-out set behind the model results in the main README |
| `processed/manual_seed_pairs.csv` | 24 | All hand-written instruction pairs, with category |
| `processed/{train,validation,test}.jsonl` | | Same rows as model input/target, with the `compress: ` prefix the model was trained on |
| `raw/meetingbank_llmcompressed/` | 5,169 meetings | Original Hugging Face files (131 MB). **Not in git**; recreate with the script. |

CSV columns: `input_text` (original), `target_text` (compressed), `source` (`meetingbank` / `manual_seed`), `origin`, `group_id`. `group_id` is the source meeting or pair; the split was made by group, so no meeting appears in two splits.

## Sources

**1. microsoft/MeetingBank-LLMCompressed**
- From the [LLMLingua-2 paper](https://arxiv.org/abs/2403.12968) (Pan et al., 2024).
- 5,169 city-council meeting transcripts from [MeetingBank](https://aclanthology.org/2023.acl-long.906/), each with a GPT-4-compressed version, chunk by chunk.
- Licence: **CC BY-NC-SA 4.0**. Non-commercial use only; give attribution; share derived data under the same licence. The files in `processed/` are derived from it, so the same licence applies to them.

**2. Hand-written instruction pairs** (24, in the notebook as `MANUAL_SEED_PAIRS`)
- Prompts with compressed versions, in 7 categories: programming, AI/ML, technical, educational, repetitive, output format and constraints.
- Written by an AI assistant and **not human-verified**.

## How the data was prepared

1. **Chunk pairs.** Each meeting's chunk lists became chunk pairs: 39,126 pairs.
2. **Clean.** Whitespace and quotes were normalised, and empty and duplicate pairs removed.
3. **Flag and drop.** Pairs were dropped if they were too short, not shorter than the original, had a compression ratio outside 0.15–0.90, or kept under half of their numbers. **37,332 pairs from 5,163 meetings remained.**
4. **Sample.** 6,000 MeetingBank pairs were sampled at random (seed 42). This number applies to GPU runs; the notebook uses 500 on CPU.
5. **Add hand-written pairs.** The 24 pairs were added, giving 6,024 rows.
6. **Token-length filter.** Rows over 512 FLAN-T5 tokens on either side were dropped, rather than truncated: 4,772 rows, leaving **1,252**. This large loss is a known weakness. Filtering before sampling would keep more data.
7. **Split.** An 80/10/10 split by `group_id` within each source, with checks that no group or input text appears in two splits.
8. **Upsample.** The 19 hand-written training pairs were repeated 10 times, in the training split only, giving **1,176 training rows**.

## Not training data

The application's evaluation prompts are in [backend/eval/prompts.json](../backend/eval/prompts.json): 40 prompts with hand-written references. They were written separately and are not in any split above.

## Recreate

```powershell
& "$env:USERPROFILE\.venvs\aiml\Scripts\python.exe" data\export_training_data.py
```

The first time, this needs internet access to download the dataset; after that it uses the Hugging Face cache. It stops with an error if any count differs from the training run.
