"""Export a copy of the exact dataset used to train trained_prompt_optimizer/.

It re-runs the data-preparation cells of Token_Efficient_Prompt_Optimizer_VSCode.ipynb
(cells 6, 8, 14, 18, 20, 21, 23, 25) with the settings of the training run (DEVICE="xpu",
which only selects MAX_MB_EXAMPLES = 6000; nothing runs on a GPU), then checks the row
counts against the outputs recorded in the executed notebook and writes CSV files.

Run from the project root:
    python data/export_training_data.py
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
NOTEBOOK = ROOT / "Token_Efficient_Prompt_Optimizer_VSCode.ipynb"
CELLS = [6, 8, 14, 18, 20, 21, 23, 25]

# Recorded in Token_Efficient_Prompt_Optimizer_VSCode.executed.ipynb (the training run)
EXPECTED = {
    "meetingbank_pairs_after_flags": 37332,
    "combined_after_token_filter": 1252,
    ("train", "meetingbank"): 986, ("train", "manual_seed"): 19,
    ("validation", "meetingbank"): 119, ("validation", "manual_seed"): 2,
    ("test", "meetingbank"): 123, ("test", "manual_seed"): 3,
    "train_after_upsampling": 1176,
}


def run_notebook_cells() -> dict:
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")   # use the cached copy if present
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.chdir(ROOT)                                       # the notebook uses relative paths
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    import torch  # noqa: F401  (cell 6 uses torch)

    ns: dict = {"__name__": "__notebook__", "DEVICE": "xpu", "torch": torch}
    for i in CELLS:
        src = "".join(nb["cells"][i]["source"])
        exec(compile(src, f"<notebook cell {i}>", "exec"), ns)
        if i == 6:
            ns["display"] = lambda *a, **k: None          # silence tables
            ns["plt"].show = lambda *a, **k: None
    return ns


def copy_raw():
    """Keep a local copy of the raw Hugging Face files (gitignored: 131 MB)."""
    from huggingface_hub import snapshot_download

    src = Path(snapshot_download("microsoft/MeetingBank-LLMCompressed", repo_type="dataset"))
    dst = DATA / "raw" / "meetingbank_llmcompressed"
    for f in src.rglob("*"):
        if f.is_file():
            target = dst / f.relative_to(src)
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists() or target.stat().st_size != f.stat().st_size:
                shutil.copy2(f, target)
    return dst


def main():
    ns = run_notebook_cells()
    df_mb_keep, df_all = ns["df_mb_keep"], ns["df_all"]
    df_train, df_val, df_test = ns["df_train"], ns["df_val"], ns["df_test"]
    df_manual = ns["df_manual_keep"]
    splits_before_upsample = ns["splits"]

    # ---- verify against the training run
    got = {
        "meetingbank_pairs_after_flags": len(df_mb_keep),
        "combined_after_token_filter": len(df_all),
        "train_after_upsampling": len(df_train),
    }
    for split, frame in splits_before_upsample.items():
        for source, n in frame.source.value_counts().items():
            got[(split, source)] = int(n)
    mismatches = {k: (got.get(k), v) for k, v in EXPECTED.items() if got.get(k) != v}
    if mismatches:
        print("MISMATCH with the training run (got, expected):", mismatches)
        sys.exit(1)
    print("Row counts match the training run exactly.")

    out = DATA / "processed"
    out.mkdir(parents=True, exist_ok=True)
    cols = ["input_text", "target_text", "source", "origin", "group_id"]
    splits_before_upsample["train"][cols].to_csv(out / "train.csv", index=False)
    df_train[cols].to_csv(out / "train_upsampled_as_trained.csv", index=False)
    df_val[cols].to_csv(out / "validation.csv", index=False)
    df_test[cols].to_csv(out / "test.csv", index=False)
    df_manual[["input_text", "target_text", "category", "group_id", "source", "origin"]].to_csv(
        out / "manual_seed_pairs.csv", index=False)

    # model input exactly as the trainer saw it
    prefix = ns["PREFIX"]
    for name, frame in [("train", df_train), ("validation", df_val), ("test", df_test)]:
        with (out / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for r in frame.itertuples():
                f.write(json.dumps({"input": prefix + r.input_text, "target": r.target_text,
                                    "source": r.source}, ensure_ascii=False) + "\n")

    raw_dir = copy_raw()
    print("Wrote:", *sorted(p.name for p in out.iterdir()), sep="\n  ")
    print("Raw copy:", raw_dir)
    print(json.dumps({str(k): v for k, v in got.items()}, indent=2))


if __name__ == "__main__":
    main()
