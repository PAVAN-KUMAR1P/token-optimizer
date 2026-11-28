# Phase 11 evaluation results

Settings: semantic threshold 0.8, requirement coverage 0.5, strict negation True, 4 candidates, repetition penalty 1.2, device cpu, tiktoken `cl100k_base`.

## 1. Real pipeline on 40 new prompts

| Metric | Value |
|---|---|
| Prompts | 40 |
| Accepted (optimized prompt returned) | 29 (72.5%) |
| ...from the FLAN-T5 model | 20 |
| ...from rule-based cleanup only | 9 |
| Rejected (original returned) | 11 |
| Prompts where the model ran | 40 |
| Model's top beam accepted | 17 of 40 |
| Any of the model's beams accepted | 20 of 40 |
| Mean reduction, accepted prompts | 13.5% |
| Total tokens saved, all 40 prompts | 162 of 1856 (8.7%) |
| Mean semantic score, accepted | 0.975 |
| Model generation time, median / max | 2525 / 5138 ms |
| Total request time, median / max | 2647 / 5335 ms |

### By category

| Category | Accepted | Mean reduction (accepted) |
|---|---|---|
| programming | 5/5 | 14.2% |
| educational | 5/5 | 14.0% |
| technical | 4/5 | 13.7% |
| ai_ml | 2/5 | 22.4% |
| long_instructions | 5/5 | 4.2% |
| constraint_heavy | 1/5 | 20.0% |
| format_specific | 3/5 | 10.4% |
| grammatically_incorrect | 4/5 | 19.9% |

### Why prompts were rejected (reasons of the closest candidate)

| Reason | Prompts |
|---|---|
| negative instruction lost or weakened | 5 |
| saves 0 tokens; at least 1 required | 2 |
| limit lost | 2 |
| restriction lost | 2 |
| technical term missing | 2 |
| number added | 1 |
| tone/style missing | 1 |
| semantic similarity 0.573 is below the threshold 0.80 | 1 |
| main task not represented | 1 |
| instruction dropped | 1 |
| number missing | 1 |
| format missing | 1 |

## 2. Faithful hand-written compressions (should be accepted)

Accepted 33 of 40 (82.5%); false rejections: 7.

| Prompt | Semantic | Reason for false rejection |
|---|---|---|
| prog-3 | 0.982 | condition lost: "If someone tries to withdraw more money than the balance" |
| tech-1 | 0.953 | negative instruction lost or weakened: "avoid going into the mathematics of cryptography" |
| tech-4 | 0.971 | negative instruction lost or weakened: "Do not disable password login in the guide" |
| long-1 | 0.962 | negative instruction lost or weakened: "do not include any places that require trekking because my parents are elderly" |
| long-4 | 0.890 | negative instruction lost or weakened: "Do not mention any specific team members by name" |
| con-4 | 0.966 | format missing: sentence |
| gram-5 | 0.974 | saves 0 tokens; at least 1 required |

## 3. Corrupted compressions (should be rejected)

| Corruption | Cases | Rejected | Caught by rules | Mean semantic |
|---|---|---|---|---|
| flip_negation | 19 | 19 (100.0%) | 19 | 0.947 |
| weaken_negation | 15 | 15 (100.0%) | 15 | 0.947 |
| swap_technical_term | 21 | 20 (95.2%) | 20 | 0.823 |
| drop_style | 13 | 13 (100.0%) | 13 | 0.942 |
| drop_last_sentence | 34 | 32 (94.1%) | 32 | 0.929 |
| swap_topic_word | 31 | 17 (54.8%) | 17 | 0.817 |
| drop_format | 15 | 12 (80.0%) | 12 | 0.927 |
| drop_number | 30 | 29 (96.7%) | 29 | 0.937 |
| change_number | 30 | 30 (100.0%) | 30 | 0.937 |
| **all** | 208 | 187 (89.9%) | 187 | |

## 4. Semantic threshold sweep

Rules fixed; only the semantic threshold varies.

| Threshold | Faithful accepted | Corruptions rejected |
|---|---|---|
| 0.60 | 82.5% | 86.1% |
| 0.65 | 82.5% | 86.1% |
| 0.70 | 82.5% | 86.5% |
| 0.75 | 82.5% | 88.5% |
| 0.80 | 82.5% | 89.9% |
| 0.85 | 82.5% | 92.8% |
| 0.90 | 77.5% | 97.1% |
| 0.95 | 47.5% | 98.1% |

## Caveats

- 40 prompts is a small sample; percentages can move by several points with a different set.
- References and prompts were written by an AI assistant, not verified by a human.
- Corruptions are synthetic single defects; real model errors can be subtler.
- Acceptance precision on real model outputs needs a human verdict: fill in human_review.csv.
- Token counts use tiktoken; they are estimates for providers with other tokenizers.
