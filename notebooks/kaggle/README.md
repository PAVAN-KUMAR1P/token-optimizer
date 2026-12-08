# TEPO Kaggle notebooks (Plan 2)

Four notebooks, run in order. Details and decisions: [docs/plan2.md](../../docs/plan2.md) · build notes: [docs/implementation.md](../../docs/implementation.md).

| # | Notebook | Trains / does | Kaggle time | Needs (Add Data) |
|---|---|---|---|---|
| 01 | `01_persona_classifier.ipynb` | Role detection (MiniLM + logistic regression) | ~10 min | nothing |
| 02 | `02_compress_model.ipynb` | Compress model: ⚡ Token-efficient + ⚖️ Balanced (flan-t5-base) | ~3–4 h | `tepo-assets`, output of 01 |
| 03 | `03_enhance_model.ipynb` | Enhance model: 🚀 Performance (flan-t5-base) | ~3–4 h | `tepo-assets`, output of 01 |
| 04 | `04_evaluate_all.ipynb` | Whole pipeline, all modes | ~30 min | `tepo-assets`, outputs of 01–03 |

## One-time setup on Kaggle
1. **Upload `tepo-assets/` as a private dataset:** Kaggle → Datasets → New Dataset → drag in this `tepo-assets` folder → name it `tepo-assets`.
   It holds your validator (`rules.py`, `rule_validator.py`), the compression pairs (`data/processed/`) and the 40 eval prompts.
   If you change `backend/app/services/rules.py` or `rule_validator.py`, copy them here again and make a new dataset version.
2. **Optional, for comparison:** upload `trained_prompt_optimizer/` (Model A) as another private dataset.

## Running each notebook
1. Kaggle → Code → New Notebook → File → Import Notebook → pick the `.ipynb`.
2. Settings (right panel): **Accelerator GPU T4**, **Internet On**.
3. **Add Data**: the datasets / notebook outputs listed in the table (for outputs: Add Data → Your Work → Notebook Output).
4. For 02 and 03, first set `SMOKE_TEST = True` and run all (~5 min): it checks everything and prints the real time
   estimate. Then set it back to `False`.
5. Use **Save Version → Save & Run All (Commit)** for the long runs so they continue after you close the tab.
6. Download `<notebook>.zip` from the Output tab, or attach the output to the next notebook.

If a long run times out, set `RESUME = True` and run again; training continues from the last epoch checkpoint.

## What every notebook outputs
In `/kaggle/working/<notebook>/`: `model/`, `figures/*.png`, `metrics/metrics.json` + CSVs, `samples/sample_outputs.csv`,
`samples/worst_cases.csv`, `report.md` (every table and figure), `README.md` (model card) and `<notebook>.zip`.
