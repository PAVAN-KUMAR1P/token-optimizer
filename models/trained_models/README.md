# Trained models (Plan 2, laptop training)

One folder per finished training run, copied from `~/tepo_work/` by `archive_run.py`:

```
models/trained_models/<notebook>/
  model/      the trained model (load this in the backend)
  figures/    every graph (data, loss curves, epoch metrics, evaluation)
  metrics/    metrics.json + all tables as CSV
  samples/    sample outputs and worst cases
  report.md   full report with all tables and figures · README.md  model card
  run/        executed notebook (all outputs) + run log
```

| Folder | Model | Status |
|---|---|---|
| `01_persona_classifier/` | MiniLM + logistic regression (role detection). `model/persona_classifier.joblib` is now **v2**; v1 kept as `persona_classifier_v1.joblib` | ✅ v1 trained 8 Dec 2026, 6.7 min |
| `01b_persona_classifier_v2/` | ⭐ **Final role classifier (v2)**, trained on 1,104 hand-labelled real prompts (`data/role_labels/`). Real-prompt accuracy 0.54 vs 0.355 for v1 | ✅ trained 8 Dec 2026 |
| `02_compress_model/` | flan-t5-base, ⚡ Token-efficient + ⚖️ Balanced | ✅ trained 8 Dec 2026, 102 min (994 MB) |
| `03_enhance_model/` | flan-t5-base, 🚀 Performance | ✅ trained 8 Dec 2026, 129 min |
| `04_evaluate_all/` | evaluation with classifier v2 (auto-role accuracy 0.51) | ✅ done 8 Dec 2026, 32.9 min |
| `04_evaluate_all_v1roles/` | same evaluation with classifier v1 (auto-role accuracy 0.40), kept for comparison | ✅ done 8 Dec 2026, 18.5 min |

Archive a finished run (re-running keeps the old copy as `<notebook>_previous_<time>/`):

```powershell
python models/trained_models/archive_run.py 02_compress_model
```

Model weights (`*/model/`) are ignored by git because they are ~1 GB each; figures, metrics and reports are tracked.
Keep a second copy of the `model/` folders (external drive or cloud) — git does not back them up.
