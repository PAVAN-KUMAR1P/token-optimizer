# Phase 11 evaluation results

Settings: semantic threshold 0.85, requirement coverage 0.5, strict negation True, 4 candidates, repetition penalty 1.2, device cpu, tiktoken `cl100k_base`.

## 1. Real pipeline on 40 new prompts

| Metric | Value |
|---|---|
| Prompts | 40 |
| Accepted (optimized prompt returned) | 28 (70.0%) |
| ...from the FLAN-T5 model | 21 |
| ...from rule-based cleanup only | 7 |
| Rejected (original returned) | 12 |
| Prompts where the model ran | 40 |
| Model's top beam accepted | 17 of 40 |
| Any of the model's beams accepted | 21 of 40 |
| Mean reduction, accepted prompts | 14.3% |
| Total tokens saved, all 40 prompts | 182 of 1856 (9.8%) |
| Mean semantic score, accepted | 0.972 |
| Model generation time, median / max | 1750 / 5244 ms |
| Total request time, median / max | 1852 / 5477 ms |

### By category

| Category | Accepted | Mean reduction (accepted) |
|---|---|---|
| programming | 5/5 | 14.2% |
| educational | 5/5 | 14.0% |
| technical | 4/5 | 16.5% |
| ai_ml | 2/5 | 22.4% |
| long_instructions | 5/5 | 9.1% |
| constraint_heavy | 1/5 | 20.0% |
| format_specific | 3/5 | 10.4% |
| grammatically_incorrect | 3/5 | 17.1% |

### Why prompts were rejected (reasons of the closest candidate)

| Reason | Prompts |
|---|---|
| negative instruction lost or weakened | 6 |
| saves 0 tokens; at least 1 required | 2 |
| limit lost | 2 |
| restriction lost | 2 |
| technical term missing | 2 |
| number added | 1 |
| tone/style missing | 1 |
| semantic similarity 0.573 is below the threshold 0.85 | 1 |
| main task not represented | 1 |
| instruction dropped | 1 |
| number missing | 1 |

## 2. Faithful hand-written compressions (should be accepted)

Accepted 40 of 40 (100.0%); false rejections: 0.

| Prompt | Semantic | Reason for false rejection |
|---|---|---|

## 3. Corrupted compressions (should be rejected)

| Corruption | Cases | Rejected | Caught by rules | Mean semantic |
|---|---|---|---|---|
| flip_negation | 19 | 19 (100.0%) | 19 | 0.947 |
| weaken_negation | 15 | 15 (100.0%) | 15 | 0.947 |
| swap_technical_term | 21 | 20 (95.2%) | 20 | 0.823 |
| drop_style | 13 | 13 (100.0%) | 13 | 0.942 |
| drop_last_sentence | 34 | 34 (100.0%) | 34 | 0.929 |
| swap_topic_word | 31 | 20 (64.5%) | 20 | 0.818 |
| drop_format | 15 | 12 (80.0%) | 12 | 0.927 |
| drop_number | 30 | 30 (100.0%) | 30 | 0.937 |
| change_number | 30 | 30 (100.0%) | 30 | 0.937 |
| **all** | 208 | 193 (92.8%) | 193 | |

## 4. Semantic threshold sweep

Rules fixed; only the semantic threshold varies.

| Threshold | Faithful accepted | Corruptions rejected |
|---|---|---|
| 0.60 | 100.0% | 84.6% |
| 0.65 | 100.0% | 85.1% |
| 0.70 | 100.0% | 85.6% |
| 0.75 | 100.0% | 87.5% |
| 0.80 | 100.0% | 89.4% |
| 0.85 | 100.0% | 92.8% |
| 0.90 | 92.5% | 97.6% |
| 0.95 | 62.5% | 98.6% |

## Caveats

- 40 prompts is a small sample; percentages can move by several points with a different set.
- References and prompts were written by an AI assistant, not verified by a human.
- Corruptions are synthetic single defects; real model errors can be subtler.
- Acceptance precision on real model outputs needs a human verdict: fill in human_review.csv.
- Token counts use tiktoken; they are estimates for providers with other tokenizers.
