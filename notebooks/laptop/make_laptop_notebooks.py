"""Build laptop versions of the four Kaggle notebooks (notebooks/kaggle/0*.ipynb).

Target machine: laptop with an NVIDIA RTX 4060 (8 GB VRAM). Also works on Intel Arc ("xpu") and
CPU-only; batch sizes are picked from the GPU's memory. Re-run this script whenever the Kaggle notebooks change:

    python notebooks/laptop/make_laptop_notebooks.py

What changes compared with the Kaggle version:
- inputs are read straight from this repo (backend validator, eval prompts, data/processed, Model A)
  and from earlier notebooks' outputs, instead of /kaggle/input
- outputs go to ~/tepo_work (outside OneDrive, so checkpoints are not uploaded)
- device detection includes Intel Arc (xpu) + the padding-mask workaround used for Model A
- bf16 when the GPU supports it, smaller micro-batches with more gradient accumulation
  (same effective batch of 16), gradient checkpointing, smaller generation batches
- SMOKE_TEST also shrinks the evaluation, so it really is a quick check
- notebook 04 gets QUICK = True/False (30 + 30 prompts instead of 200 + 200)
"""
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "notebooks" / "kaggle"
DST = Path(__file__).resolve().parent
NOTEBOOKS = ["01_persona_classifier", "02_compress_model", "03_enhance_model", "04_evaluate_all"]

SETUP = '''ON_KAGGLE = False
# Repo root = the folder that holds backend/app (works when the kernel starts in notebooks/laptop/ or the repo root)
REPO = next((p for p in [Path.cwd(), *Path.cwd().parents] if (p / "backend" / "app").is_dir()), Path.cwd())
# Outputs live outside OneDrive so the big checkpoints are not synced. Change with the TEPO_WORK env var.
WORK = Path(os.environ.get("TEPO_WORK", Path.home() / "tepo_work"))
OUT = WORK / NOTEBOOK                       # everything this notebook produces goes here
for sub in ["model", "figures", "metrics", "samples", "data"]:
    (OUT / sub).mkdir(parents=True, exist_ok=True)

# Where inputs are searched on this laptop: your repo files + the outputs of earlier notebooks (WORK)
_roots = [REPO / "backend" / "app" / "services", REPO / "backend" / "eval", REPO / "data" / "processed",
          REPO / "trained_prompt_optimizer", WORK,
          *[Path(x) for x in os.environ.get("TEPO_INPUT_DIRS", "").split(os.pathsep) if x]]
INPUT_ROOTS = [str(p) for p in _roots if p.is_dir()]
OFFLINE = os.environ.get("TEPO_OFFLINE") == "1"   # True = never download, only use local files
HF_TOKEN = os.environ.get("HF_TOKEN")             # optional

import torch
if torch.cuda.is_available():
    DEVICE, GPU = "cuda", torch.cuda.get_device_name(0)
    GPU_MEM_GB = torch.cuda.get_device_properties(0).total_memory / 1e9
    PRECISION = "bf16" if torch.cuda.get_device_capability(0)[0] >= 8 else "fp32"   # RTX 30/40 -> bf16
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
elif hasattr(torch, "xpu") and torch.xpu.is_available():
    DEVICE, GPU = "xpu", torch.xpu.get_device_name(0)
    GPU_MEM_GB = torch.xpu.get_device_properties(0).total_memory / 1e9
    PRECISION = "bf16" if torch.xpu.is_bf16_supported() else "fp32"
else:
    DEVICE, GPU, GPU_MEM_GB, PRECISION = "cpu", "none", 0.0, "fp32"   # never fp16 for T5

# Micro-batch from GPU memory; gradient accumulation keeps the effective batch at 16.
if DEVICE == "cuda" and GPU_MEM_GB >= 14:
    BATCH_DEV, GRAD_ACC_DEV, GEN_BATCH_DEV = 8, 2, 16
elif DEVICE in ("cuda", "xpu"):
    BATCH_DEV, GRAD_ACC_DEV, GEN_BATCH_DEV = 4, 4, 8     # RTX 4060 laptop (8 GB VRAM), Intel Arc
else:
    BATCH_DEV, GRAD_ACC_DEV, GEN_BATCH_DEV = 2, 8, 2
# ~25% slower, but flan-t5-base fits in 8 GB. Always on for Arc: it shares system RAM, so the reported size is not free VRAM.
GRAD_CKPT_DEV = DEVICE == "xpu" or (DEVICE == "cuda" and GPU_MEM_GB < 12)

# Intel Arc driver fault: the indexing transformers uses to build padding masks fails with
# UR_RESULT_ERROR_OUT_OF_RESOURCES / DEVICE_LOST. index_select gives the same mask (same fix as Model A).
if DEVICE == "xpu":
    try:
        import transformers.masking_utils as _mu
        _orig_pad_fn = getattr(_mu, "_orig_padding_mask_function", _mu.padding_mask_function)
        _mu._orig_padding_mask_function = _orig_pad_fn

        def _xpu_padding_mask_function(padding_mask):
            original = _orig_pad_fn(padding_mask)
            def inner_mask(batch_idx, head_idx, q_idx, kv_idx):
                if getattr(batch_idx, "ndim", 0) == 4 and getattr(kv_idx, "ndim", 0) == 4:
                    rows = padding_mask.index_select(0, batch_idx.flatten())
                    return rows.index_select(1, kv_idx.flatten())[:, None, None, :]
                return original(batch_idx, head_idx, q_idx, kv_idx)
            return inner_mask

        _mu.padding_mask_function = _xpu_padding_mask_function
    except (ImportError, AttributeError) as exc:
        print("Arc padding-mask workaround not applied:", exc)

def empty_cache():
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    elif DEVICE == "xpu":
        torch.xpu.empty_cache()

print(f"Repo:     {REPO}\\nGPU mem:  {GPU_MEM_GB:.1f} GB | precision {PRECISION} | micro-batch {BATCH_DEV} x accum {GRAD_ACC_DEV}")
'''

LAPTOP_NOTE = {
    "cell_type": "markdown", "metadata": {},
    "source": [
        "## 💻 Laptop version\n",
        "Generated from `tepo_kaggle_notebooks/` by `notebooks/laptop/make_laptop_notebooks.py`. "
        "Ignore the Kaggle steps below (Add Data, Save Version, Accelerator).\n",
        "\n",
        "- **Kernel:** a Python with GPU PyTorch: CUDA build for NVIDIA (RTX 4060), XPU build for Intel Arc. "
        "See `notebooks/laptop/README.md`.\n",
        "- **Inputs** are read from this repo (`backend/app/services`, `backend/eval`, `data/processed`, "
        "`trained_prompt_optimizer/`) and from earlier notebooks' outputs in `~/tepo_work/`.\n",
        "- **Outputs** go to `~/tepo_work/<notebook>/` (outside OneDrive).\n",
        "- **Order:** 01 → 02 → 03 → 04. For 02 and 03 run once with `SMOKE_TEST = True` first; "
        "it prints the real time estimate for this laptop.\n",
        "- Long runs: keep the laptop plugged in and stop it from sleeping. After an interruption set `RESUME = True`.\n",
    ],
}


def sub(text, pattern, repl, count=1, flags=re.M):
    new, n = re.subn(pattern, repl, text, flags=flags)
    assert n == count, f"pattern matched {n} times, expected {count}: {pattern[:70]!r}"
    return new


def literal(text, old, new, count=1):
    n = text.count(old)
    assert n == count, f"text found {n} times, expected {count}: {old[:70]!r}"
    return text.replace(old, new)


def convert(name, cells):
    out = []
    for cell in cells:
        if cell["cell_type"] != "code":
            out.append(cell)
            continue
        src = "".join(cell["source"])

        # setup cell: paths, inputs, device
        if src.startswith("NOTEBOOK = "):
            src = sub(src, r"^ON_KAGGLE = .*?^    torch, DEVICE, GPU = None, \"cpu\", \"none\"\n",
                      lambda _: SETUP, flags=re.M | re.S)

        # The validator is copied into WORK/tepo_pkg, and WORK is also an input root. Without a hint the next run
        # finds that copy first (shorter path) and copies it onto itself (SameFileError), or loads a stale validator.
        if "def setup_validator():" in src:
            src = literal(src, 'rp = find_input("rules.py", required=True)',
                          'rp = find_input("rules.py", hint="backend", required=True)')
            src = literal(src, 'vp = find_input("rule_validator.py", required=True)',
                          'vp = find_input("rule_validator.py", hint="backend", required=True)')

        if name in ("02_compress_model", "03_enhance_model"):
            if "EPOCHS, LR, BATCH, GRAD_ACC, LOG_STEPS" in src:
                src = literal(src, "EPOCHS, LR, BATCH, GRAD_ACC, LOG_STEPS = 3, 1e-3, 8, 2, 25",
                              "EPOCHS, LR, LOG_STEPS = 3, 1e-3, 25\n"
                              "# set from GPU memory in the setup cell (8 GB RTX 4060: 4 x 4 = effective batch 16)\n"
                              "BATCH, GRAD_ACC, GEN_BATCH = BATCH_DEV, GRAD_ACC_DEV, GEN_BATCH_DEV\n"
                              "GRAD_CKPT = GRAD_CKPT_DEV   # if you hit CUDA out of memory: BATCH, GRAD_ACC = 2, 8")
                src = sub(src, r"^(KEEP_CHECKPOINTS = False.*)$",
                          lambda m: m.group(1) + "\n"
                          "if SMOKE_TEST:              # laptop: keep the whole smoke run short, not only training\n"
                          "    EVAL_SUBSET, TEST_MAX = 20, 40")
            if "arg_kwargs = dict(" in src:
                src = literal(src, "fp16=False, bf16=False, seed=SEED,",
                              "fp16=False, bf16=(PRECISION == \"bf16\"), seed=SEED, gradient_checkpointing=GRAD_CKPT,")
            if "def generate(model, inputs" in src:
                src = literal(src, "batch_size=16, max_new_tokens=None):", "batch_size=GEN_BATCH, max_new_tokens=None):")
            if 'if DEVICE == "cuda": torch.cuda.empty_cache()' in src:
                src = literal(src, 'if DEVICE == "cuda": torch.cuda.empty_cache()', "empty_cache()")
            if name == "02_compress_model" and 'res[res.source == "gravitee"].head(200)' in src:
                src = literal(src, 'res[res.source == "gravitee"].head(200)',
                              'res[res.source == "gravitee"].head(20 if SMOKE_TEST else 200)')

        if name == "04_evaluate_all":
            if src.startswith("EMBED_MODEL = "):
                src = sub(src, r"^(N_BPO, N_WILDCHAT = 200, 200.*)$",
                          r"\1\nQUICK = False                     # laptop: True = 30 + 30 prompts for a fast check\n"
                          r"if QUICK:\n    N_BPO, N_WILDCHAT = 30, 30\n"
                          r"GEN_BATCH = GEN_BATCH_DEV           # generation batch size (from GPU memory)")
            if "def generate(model, tok, inputs" in src:
                src = literal(src, "max_in, max_out, batch_size=16):", "max_in, max_out, batch_size=GEN_BATCH):")

        cell = dict(cell, source=src.splitlines(keepends=True), outputs=[], execution_count=None)
        out.append(cell)
    return [LAPTOP_NOTE] + out


def main():
    for name in NOTEBOOKS:
        nb = json.loads((SRC / f"{name}.ipynb").read_text(encoding="utf-8"))
        nb["cells"] = convert(name, nb["cells"])
        nb.setdefault("metadata", {})["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        path = DST / f"{name}_laptop.ipynb"
        path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print("wrote", path.relative_to(REPO))


if __name__ == "__main__":
    main()
