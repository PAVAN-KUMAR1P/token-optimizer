# TEPO pipeline evaluation

Full pipeline (pre-clean → role → mode → model → validator) on 391 prompts
(Phase-11 set, BPO test, WildChat-2k).

|                   |   prompts |   accepted_rate |   mean_token_change_accepted |   mean_reduction_accepted |   mean_reduction_all |   top1_pass_rate |   ms_per_prompt_gpu |
|:------------------|----------:|----------------:|-----------------------------:|--------------------------:|---------------------:|-----------------:|--------------------:|
| Balanced          |       391 |           0.813 |                       -3.497 |                     0.143 |                0.116 |            0.9   |            1286.06  |
| Model A (current) |       391 |           0.483 |                       -6.381 |                     0.263 |                0.127 |            0.857 |             542.754 |
| Performance       |       391 |           0.621 |                       22.909 |                    -0.851 |               -0.529 |            0.934 |            1890.88  |
| Token-efficient   |       391 |           0.652 |                       -7.016 |                     0.316 |                0.206 |            0.831 |             738.298 |

Targets met: 3 / 6. See `report.md` for every table and figure.
