"""Build 01b_persona_classifier_v2_laptop.ipynb from the setup cells of 01_persona_classifier_laptop.ipynb.

v2 trains on the hand-labelled real prompts in data/role_labels/ plus, down-weighted, the Dolly/BPO pool
saved by notebook 01, and compares itself with v1 on held-out real prompts.
Output: ~/tepo_work/01b_persona_classifier_v2/model/persona_classifier_v2.joblib. Notebooks 02/03/04 look
for exactly "persona_classifier.joblib", so they keep using v1 until you copy v2 over it.

usage: python make_v2_classifier_notebook.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent
V1 = HERE / "01_persona_classifier_laptop.ipynb"
OUT = HERE / "01b_persona_classifier_v2_laptop.ipynb"


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n")}


v1 = json.loads(V1.read_text(encoding="utf-8"))
setup = [c for c in v1["cells"][3:7]]          # pip, environment, helpers, roles
setup = [dict(c, outputs=[], execution_count=None) if c["cell_type"] == "code" else c for c in setup]
env = "".join(setup[1]["source"]) if isinstance(setup[1]["source"], list) else setup[1]["source"]
setup[1] = code(env.replace('NOTEBOOK = "01_persona_classifier"', 'NOTEBOOK = "01b_persona_classifier_v2"'))

cells = [
    md("""
# 01b · Persona classifier v2 (trained on real, hand-labelled prompts)

v1 learned roles from **mapped task categories** (Dolly category → role), so on real WildChat prompts it
scored only ~0.38. v2 adds **1,104 real prompts labelled by role** (`data/role_labels/`, rules in its README)
and keeps the Dolly/BPO pool from notebook 01 as extra data with a lower weight.

| | |
|---|---|
| Embeddings | same as v1 (`all-MiniLM-L6-v2`), so it is a drop-in replacement |
| Model | logistic regression, balanced classes; C and the pool weight are chosen by 5-fold CV |
| Test set | 25% of the labelled WildChat prompts, never used for training or tuning |
| Output | `persona_classifier_v2.joblib` (same bundle format as v1) |

Run notebook 01 first: this notebook reads its saved pool and its v1 model for the comparison. CPU is enough.
"""),
    md("## 1. Setup"),
    *setup,
    md("## 2. Settings"),
    code("""
EMBED_DEVICE = os.environ.get("TEPO_V2_DEVICE", "cpu")   # tiny model; CPU leaves the GPU to other runs
C_GRID = [0.5, 1, 2, 4, 8]
POOL_WEIGHTS = [0.0, 0.1, 0.2, 0.5, 1.0]   # weight of a Dolly/BPO row relative to a hand-labelled row
THRESHOLDS = [0.0, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]   # below this confidence -> "general"
TEST_SHARE = 0.25
METRICS["settings"] = dict(c_grid=C_GRID, pool_weights=POOL_WEIGHTS, thresholds=THRESHOLDS, test_share=TEST_SHARE)
"""),
    md("## 3. Data"),
    code("""
from sklearn.model_selection import train_test_split, StratifiedKFold
gold = pd.read_csv(REPO / "data" / "role_labels" / "real_prompts_labeled.csv")
v1_dir = WORK / "01_persona_classifier"
pool = pd.read_csv(find_input("classifier_dolly_bpo.csv", hint="01_persona", required=True))
pool = pool[~pool.text.isin(gold.text)].rename(columns={"label": "role"})   # no overlap with the gold rows

wc_gold = gold[gold.source == "wildchat"]
train_wc, test = train_test_split(wc_gold, test_size=TEST_SHARE, stratify=wc_gold.role, random_state=SEED)
train_gold = pd.concat([train_wc, gold[gold.source == "dolly"]], ignore_index=True)
test = test.reset_index(drop=True)

md("## Data report")
counts = pd.DataFrame({"train (hand-labelled)": train_gold.role.value_counts(),
                       "test (WildChat, held out)": test.role.value_counts(),
                       "Dolly/BPO pool (v1 labels)": pool.role.value_counts()}).reindex(ROLES).fillna(0).astype(int)
table(counts, "Rows per role", "rows_per_role", index=True)
METRICS["data"] = {"train_gold": len(train_gold), "test": len(test), "pool": len(pool)}
"""),
    md("## 4. Embeddings"),
    code("""
from sentence_transformers import SentenceTransformer
import joblib
v1_bundle = joblib.load(find_input("persona_classifier.joblib", hint="01_persona", required=True))
EMBED_MODEL = v1_bundle["embed_model"]
embedder = SentenceTransformer(EMBED_MODEL, device=EMBED_DEVICE)
embed = lambda t: embedder.encode(list(t), batch_size=128, normalize_embeddings=True, show_progress_bar=True)
t0 = time.time()
X_gold, X_test, X_pool = embed(train_gold.text), embed(test.text), embed(pool.text)
y_gold, y_test, y_pool = train_gold.role.values, test.role.values, pool.role.values
print(f"embedded in {time.time() - t0:.0f}s")
"""),
    md("## 5. Choose C, pool weight and threshold (5-fold CV on the training rows)"),
    code("""
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

def fit(Xg, yg, C, w):
    if w > 0:
        X, y = np.vstack([Xg, X_pool]), np.concatenate([yg, y_pool])
        sw = np.concatenate([np.ones(len(yg)), np.full(len(y_pool), w)])
    else:
        X, y, sw = Xg, yg, None
    return LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(X, y, sample_weight=sw)

def predict(clf, X, th):
    p = clf.predict_proba(X)
    lab = np.array(clf.classes_)[p.argmax(1)]
    return np.where(p.max(1) < th, "general", lab), p.max(1)

is_wc = (train_gold.source == "wildchat").values
skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
rows = []
t0 = time.time()
for C in C_GRID:
    for w in POOL_WEIGHTS:
        scores = {th: [] for th in THRESHOLDS}
        for tr_i, va_i in skf.split(X_gold, y_gold):
            va_i = va_i[is_wc[va_i]]                      # score on real WildChat rows only
            clf = fit(X_gold[tr_i], y_gold[tr_i], C, w)
            for th in THRESHOLDS:
                p, _ = predict(clf, X_gold[va_i], th)
                scores[th].append((accuracy_score(y_gold[va_i], p), f1_score(y_gold[va_i], p, average="macro")))
        for th, s in scores.items():
            a = np.mean(s, axis=0)
            rows.append({"C": C, "pool_weight": w, "threshold": th, "cv_accuracy": a[0], "cv_macro_f1": a[1]})
cv = pd.DataFrame(rows).sort_values("cv_macro_f1", ascending=False)
best = cv.iloc[0]
BEST_C, BEST_W, BEST_TH = float(best.C), float(best.pool_weight), float(best.threshold)
print(f"CV done in {time.time() - t0:.0f}s -> C={BEST_C}, pool weight={BEST_W}, threshold={BEST_TH}")
md("## Training report")
table(cv.head(15).round(4), "Best 15 settings (5-fold CV, WildChat rows)", "cv_grid")
piv = cv[cv.threshold == BEST_TH].pivot(index="pool_weight", columns="C", values="cv_macro_f1")
plt.figure(figsize=(6, 3.5))
for C in piv.columns:
    plt.plot(piv.index, piv[C], "o-", label=f"C={C}")
plt.xlabel("Dolly/BPO pool weight"); plt.ylabel("CV macro-F1"); plt.title("Effect of the mapped pool"); plt.legend()
savefig("cv_pool_weight", "CV macro-F1 vs pool weight")
METRICS["training"] = {"C": BEST_C, "pool_weight": BEST_W, "threshold": BEST_TH,
                       "cv_accuracy": float(best.cv_accuracy), "cv_macro_f1": float(best.cv_macro_f1)}
"""),
    md("## 6. Final model and v1 vs v2 on the held-out test set"),
    code("""
clf = fit(X_gold, y_gold, BEST_C, BEST_W)
md("## Evaluation report")

def report(pred, name):
    acc, mf1 = accuracy_score(y_test, pred), f1_score(y_test, pred, average="macro", labels=ROLES, zero_division=0)
    METRICS[f"test_{name}"] = {"accuracy": acc, "macro_f1": mf1, "rows": len(y_test)}
    rep = pd.DataFrame(classification_report(y_test, pred, labels=ROLES, output_dict=True, zero_division=0)).T
    table(rep.round(3), f"Per-role scores · {name}", f"per_class_{name}", index=True)
    return acc, mf1

v1_pred, _ = predict(v1_bundle["clf"], X_test, v1_bundle["threshold"])
v2_pred, v2_conf = predict(clf, X_test, BEST_TH)
summary = pd.DataFrame([("v1 (mapped labels)", *report(v1_pred, "v1")), ("v2 (hand labels)", *report(v2_pred, "v2"))],
                       columns=["model", "accuracy", "macro_f1"])
table(summary.round(3), f"Held-out real WildChat prompts ({len(y_test)} rows)", "v1_vs_v2")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
for ax, pred, name in [(axes[0], v1_pred, "v1"), (axes[1], v2_pred, "v2")]:
    cm = confusion_matrix(y_test, pred, labels=ROLES, normalize="true")
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(6), ROLES, rotation=45, ha="right"); ax.set_yticks(range(6), ROLES)
    for i in range(6):
        for j in range(6):
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white" if cm[i, j] > 0.5 else "black")
    ax.set(title=f"{name} · accuracy {accuracy_score(y_test, pred):.2f}", xlabel="predicted", ylabel="true")
savefig("confusion_v1_v2", "Confusion matrices, v1 vs v2")

out = test.assign(v1=v1_pred, v2=v2_pred, v2_conf=v2_conf.round(3))
out.to_csv(OUT / "samples" / "test_predictions.csv", index=False)
table(out[out.v2 != out.role].sort_values("v2_conf", ascending=False).head(15)[["text", "role", "v2", "v2_conf"]],
      "Most confident v2 mistakes", None)
"""),
    md("## 7. Save (retrained on all hand-labelled rows)"),
    code("""
import sklearn
final = fit(np.vstack([X_gold, X_test]), np.concatenate([y_gold, y_test]), BEST_C, BEST_W)
bundle = {"clf": final, "embed_model": EMBED_MODEL, "threshold": BEST_TH, "roles": ROLES, "version": 2,
          "pool_weight": BEST_W, "sklearn_version": sklearn.__version__, "trained": time.strftime("%Y-%m-%d")}
joblib.dump(bundle, OUT / "model" / "persona_classifier_v2.joblib")
v1m, v2m = METRICS["test_v1"], METRICS["test_v2"]
(OUT / "README.md").write_text(f\"\"\"# TEPO persona classifier v2

Same bundle format and embeddings as v1. Trained on 1,104 hand-labelled real prompts
(`data/role_labels/`) plus the Dolly/BPO pool from notebook 01 at weight {BEST_W}. C={BEST_C}, threshold {BEST_TH}.

| Held-out real WildChat prompts ({len(y_test)}) | Accuracy | Macro-F1 |
|---|---|---|
| v1 | {v1m['accuracy']:.3f} | {v1m['macro_f1']:.3f} |
| v2 | {v2m['accuracy']:.3f} | {v2m['macro_f1']:.3f} |

The saved model is refit on all labelled rows (test included), so these scores describe the
held-out model, not the file.

To use it in notebooks 02-04, copy `persona_classifier_v2.joblib` over
`~/tepo_work/01_persona_classifier/model/persona_classifier.joblib` (keep a backup of v1).
\"\"\", encoding="utf-8")
save_metrics()
write_report("01b · Persona classifier v2 report")
print(summary.round(3).to_string(index=False))
"""),
]

nb = {"cells": cells, "metadata": v1["metadata"], "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"v2-{i:02d}"
OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print("Wrote", OUT)
