"""Copy one finished laptop training run into the repo's trained_models/ folder.

usage: python trained_models/archive_run.py <notebook>   e.g. 02_compress_model

Copies from ~/tepo_work/<notebook>/ : model/, figures/, metrics/, samples/, report.md, README.md,
trainer_state.json, training_config.json; plus the executed notebook and log from ~/tepo_work/runs/.
Checkpoints and the big data CSVs are not copied. An existing archive of the same notebook is kept
as <notebook>_previous_<time>/ instead of being overwritten.
"""
import shutil
import sys
import time
from pathlib import Path

name = sys.argv[1]
work = Path.home() / "tepo_work"
src = work / name
dst_root = Path(__file__).resolve().parent
dst = dst_root / name
if not (src / "report.md").is_file():
    sys.exit(f"{src} has no report.md: the notebook has not finished.")
if dst.exists():
    dst.rename(dst_root / f"{name}_previous_{time.strftime('%Y%m%d_%H%M')}")
dst.mkdir()
for d in ["model", "figures", "metrics", "samples"]:
    if (src / d).is_dir():
        shutil.copytree(src / d, dst / d)
for f in ["report.md", "README.md", "trainer_state.json", "training_config.json"]:
    if (src / f).is_file():
        shutil.copy2(src / f, dst / f)
runs = dst / "run"
runs.mkdir()
for p in (work / "runs").glob(f"{name}*"):
    shutil.copy2(p, runs / p.name)
short = name.split("_")[0]
for p in (work / "runs").glob(f"{short}*.log"):
    shutil.copy2(p, runs / p.name)
size = sum(p.stat().st_size for p in dst.rglob("*") if p.is_file()) / 1e6
print(f"archived {name} -> {dst} ({size:.0f} MB)")
