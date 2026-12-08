# Data

| Folder | What | Used by |
|---|---|---|
| `role_labels/` | 1,104 real prompts hand-labelled with a role, plus the label rules ([README](role_labels/README.md)) | `01b_persona_classifier_v2` (the role classifier in use) |
| `processed/` | MeetingBank-LLMCompressed compression pairs and 24 hand-written instruction pairs (train / validation / test) | `02_compress_model`, as part of its compress training data |
| `raw/` | `bpo_github/` and `meetingbank_llmcompressed/` source files | `02_compress_model`, `03_enhance_model` |

The other datasets (Dolly-15k, BPO, WildChat-2k, gravitee) are downloaded from Hugging Face by the notebooks on first use.

## Licences

- MeetingBank-LLMCompressed: CC BY-NC-SA 4.0 (non-commercial).
- Dolly-15k: CC BY-SA 3.0. BPO: Apache-2.0. WildChat-2k-TypeTopic: CC BY 4.0.
- The 24 instruction pairs and the role labels were written by an AI assistant and are **not human-verified**.
