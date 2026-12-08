# TEPO pipeline evaluation

Full pipeline (pre-clean → role → mode → model → validator) on 391 prompts
(Phase-11 set, BPO test, WildChat-2k).

|                   |   prompts |   accepted_rate |   mean_token_change_accepted |   mean_reduction_accepted |   mean_reduction_all |   top1_pass_rate |   ms_per_prompt_gpu |
|:------------------|----------:|----------------:|-----------------------------:|--------------------------:|---------------------:|-----------------:|--------------------:|
| Balanced          |       391 |           0.803 |                       -3.519 |                     0.144 |                0.115 |            0.898 |             643.439 |
| Model A (current) |       391 |           0.483 |                       -6.381 |                     0.263 |                0.127 |            0.857 |             285.272 |
| Performance       |       391 |           0.632 |                       21.984 |                    -0.835 |               -0.527 |            0.936 |             942.78  |
| Token-efficient   |       391 |           0.657 |                       -6.984 |                     0.314 |                0.206 |            0.829 |             624.261 |

Targets met: 3 / 6. See `report.md` for every table and figure.
