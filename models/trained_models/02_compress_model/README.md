# TEPO compress model

Fine-tuned `google/flan-t5-base` that shortens prompts without losing instructions. Serves **⚡ Token-efficient** (`level=strong|medium`)
and **⚖️ Balanced** (`level=light`).

```
compress [level=strong] [role=developer]: <prompt>
```

## Data
7,548 training rows: gravitee Dolly-15k compression pairs (CC-BY-SA 3.0) re-checked with the
TEPO validator, Model A's MeetingBank and seed pairs, constraint-augmented and no-op rows. Roles from classifier.

## Training
Full fine-tune, fp32, Adafactor lr 0.001, batch 4×4, 3 epochs, 1416 steps,
1.70 h on Intel(R) Arc(TM) Graphics. Best epoch 2.0 by validator pass rate + level compliance + ROUGE-L.

## Results (test split)
|                 |   rows |   accepted_rate |   mean_reduction_accepted |   top1_pass_rate |
|:----------------|-------:|----------------:|--------------------------:|-----------------:|
| Balanced        |    278 |           0.885 |                     0.158 |            0.971 |
| Token-efficient |    586 |           0.865 |                     0.318 |            0.86  |

## Limits
English only. Single-block prompts (line breaks are flattened by the T5 tokenizer). Always run the validator before
using an output; the app returns the original prompt when nothing passes.
