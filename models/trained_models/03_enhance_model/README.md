# TEPO enhance model

Fine-tuned `google/flan-t5-base` that rewrites a prompt for a better answer (🚀 Performance mode) and adds guidelines for the
user's role, without dropping any original instruction.

```
enhance [role=developer]: <prompt>
```
Line breaks are encoded as `||`; convert them back to new lines after decoding.

## Data
12,074 training rows from THUDM/BPO (Apache-2.0), cleaned with the TEPO validator; targets =
BPO's improved prompt + role guidelines; cross-role copies and constraint augmentation. Roles from classifier.

## Training
Full fine-tune, fp32, Adafactor lr 0.001, batch 4×4, 3 epochs, 2265 steps,
2.14 h on Intel(R) Arc(TM) Graphics. Best epoch 2.0.

## Results (test split, by role)
|            |   rows |   accepted_rate |   validator_pass |   role_compliance |   mean_tokens_added |
|:-----------|-------:|----------------:|-----------------:|------------------:|--------------------:|
| business   |     15 |           0.733 |            1     |                 1 |              27.8   |
| developer  |     27 |           0.852 |            1     |                 1 |               7.815 |
| general    |     22 |           0.273 |            0.954 |                 1 |              37.227 |
| researcher |     24 |           0.583 |            0.958 |                 1 |              28.708 |
| student    |     16 |           0.438 |            0.938 |                 1 |              22.875 |
| writer     |     36 |           0.417 |            0.972 |                 1 |              31.639 |

## Limits
English only. Guidelines come from a fixed library. Answer quality is not measured here: see notebook 04 (LLM judge).
