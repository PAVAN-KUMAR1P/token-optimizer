# Token-Efficient Prompt Optimizer

Fine-tunes `google/flan-t5-small` to rewrite a long prompt as a shorter one. The output is generated text.

> **Status: baseline experiment.** The model often weakens or drops requirements, including "do not" instructions. Do not use its output without checking it.

## Results

Measured on 126 held-out examples (123 meeting-transcript chunks and 3 instruction prompts).

| Metric | Base FLAN-T5 (instruction prompt) | Fine-tuned |
|---|---|---|
| Numbers retained | 13% | 95% |
| Constraint words retained (not, only, exactly, ...) | 3% | 70% |
| ROUGE-L against reference | 0.12 | 0.72 |
| Semantic similarity to input | 0.38 | 0.81 |
| T5 tokens removed | 93% | 39% |

The base model removes more tokens because it discards most of the content. These metrics are proxies and do not prove that meaning is preserved. Test loss was 0.9955.

A separate manual review of 12 instruction prompts gave **5 pass, 2 minor failures and 5 major failures**, with 18% of words removed on average. See [prompt_review.md](prompt_review.md).

## Setup

Tested on Windows 11 with Python 3.14, an Intel Core Ultra 5 125H with integrated Arc graphics, and 16 GB RAM.

```powershell
python -m venv "$env:USERPROFILE\.venvs\aiml"
& "$env:USERPROFILE\.venvs\aiml\Scripts\Activate.ps1"

# Intel Arc only: install the XPU build of PyTorch first
pip install torch --index-url https://download.pytorch.org/whl/xpu

pip install -r requirements.txt
```

For an NVIDIA GPU, install the CUDA build of PyTorch from [pytorch.org](https://pytorch.org/get-started/locally/) instead. Keeping the virtual environment outside OneDrive avoids syncing several gigabytes of packages.

## Run the notebook

1. Open `Token_Efficient_Prompt_Optimizer_VSCode.ipynb` in VS Code with the Python and Jupyter extensions.
2. Select the virtual environment above as the kernel.
3. Choose **Run All**.

The first run downloads the dataset and models. On the Arc GPU, training took about 10 minutes and the whole notebook about 20 minutes. A rerun overwrites `trained_prompt_optimizer/` and its zip.

## Use the trained model

Run from the project folder. This runs on the CPU.

```python
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

MODEL_DIR = "trained_prompt_optimizer"
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_DIR).eval()


def compress_prompt(prompt: str) -> str:
    text = "compress: " + " ".join(prompt.split())
    enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    n = enc["input_ids"].shape[1]
    out = model.generate(**enc, max_new_tokens=max(8, n), num_beams=4, early_stopping=True)
    return tokenizer.decode(out[0], skip_special_tokens=True)


print(compress_prompt("Explain binary search in Python. Give me a detailed step-by-step "
                      "explanation with an example. Do not use recursion."))
```

Input beyond 512 tokens is cut off.

## Data and training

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

## Intel Arc changes

The original notebook supported only NVIDIA GPUs and CPU. These changes were made:

- Detects the Arc GPU (`xpu` device).
- Uses a batch size of 4, because 8 ran out of GPU memory.
- Works around a driver fault. Building padding masks failed with `UR_RESULT_ERROR_OUT_OF_RESOURCES`, so on `xpu` the notebook replaces that step in `transformers` with `index_select`. Tested with `transformers` 5.24.1 and PyTorch 2.15.0+xpu; recheck after upgrading.

One fix applies to every device: `d.empty` became `d["empty"]`, because pandas treats `.empty` as a built-in property.

## Files

The trained model, its zip and the checkpoints are too large for GitHub and are **not in the repository**. Run the notebook to create them before using the model.

| Path | Contents |
|---|---|
| `Token_Efficient_Prompt_Optimizer_VSCode.ipynb` | Notebook with the changes above |
| `Token_Efficient_Prompt_Optimizer_VSCode.executed.ipynb` | Completed run with outputs and charts |
| `Token_Efficient_Prompt_Optimizer_VSCode.original.ipynb` | Notebook before any changes |
| `requirements.txt` | Python packages (versions mostly unpinned) |
| `trained_prompt_optimizer/` | Model, tokenizer, training config, evaluation summary |
| `trained_prompt_optimizer.zip` | Copy of the model folder |
| `checkpoints/` | Intermediate training saves (about 1.8 GB), not needed to use the model |
| `prompt_review.md` | Manual review of 12 test prompts |

## Known limitations

- **Long examples are removed after sampling.** The notebook samples 6,000 MeetingBank rows, then drops those over 512 tokens, leaving far fewer for training.
- **Domain mismatch.** Training data is mostly meeting transcripts, not instruction prompts.
- **Repetition.** Some outputs loop on a phrase.
- **Code and JSON.** The T5 tokenizer cannot represent characters such as `{`, `}`, `<` or newlines.
- **Token counts** are T5 tokens, not those of the model you send the prompt to.

## Not built yet

- Validation that rejects a bad compression and falls back to the original prompt
- Token counting for the target model
- FastAPI backend, frontend and Chrome extension

## Next steps

1. Filter out long rows before sampling.
2. Add human-checked instruction pairs that keep "do not" sentences and tone words. Keep the review prompts out of them.
3. Retrain and repeat the review with new test prompts.
