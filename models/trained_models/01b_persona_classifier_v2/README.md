# TEPO persona classifier v2

Same bundle format and embeddings as v1. Trained on 1,104 hand-labelled real prompts
(`data/role_labels/`) plus the Dolly/BPO pool from notebook 01 at weight 0.0. C=8.0, threshold 0.0.

| Held-out real WildChat prompts (200) | Accuracy | Macro-F1 |
|---|---|---|
| v1 | 0.355 | 0.320 |
| v2 | 0.540 | 0.488 |

The saved model is refit on all labelled rows (test included), so these scores describe the
held-out model, not the file.

To use it in notebooks 02-04, copy `persona_classifier_v2.joblib` over
`~/tepo_work/01_persona_classifier/model/persona_classifier.joblib` (keep a backup of v1).
