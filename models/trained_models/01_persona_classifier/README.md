# TEPO persona classifier

Predicts the role of a prompt: developer, student, writer, researcher, business, general.

| | |
|---|---|
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (normalised) |
| Classifier | Logistic regression, C=8.0, balanced class weights |
| Fallback | confidence < 0.35 → `general` |
| Train data | Dolly-15k (CC BY-SA 3.0) mapped to roles + 1295 BPO code prompts (Apache-2.0) |
| Test data | WildChat-2k-TypeTopic (CC BY 4.0), type/topic mapped to roles |

## Results
| Test set | Accuracy | Macro-F1 |
|---|---|---|
| Dolly/BPO held-out | 0.703 | 0.673 |
| WildChat-2k (real prompts) | 0.378 | 0.332 |

## Use
```python
import joblib
from sentence_transformers import SentenceTransformer
b = joblib.load("persona_classifier.joblib")
emb = SentenceTransformer(b["embed_model"])
p = b["clf"].predict_proba(emb.encode(["Write a Python function to merge two lists"], normalize_embeddings=True))[0]
role = b["clf"].classes_[p.argmax()] if p.max() >= b["threshold"] else "general"
```

## Limits
Role labels come from mapping task categories, not from people labelling roles. English only.
