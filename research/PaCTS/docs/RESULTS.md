# PaCTS evaluation protocols

The tables below summarize historical runs. Each run uses the checkpoint with the lowest validation loss. MASE and CRPS are normalized by the seasonal-naive score for each configuration, then aggregated by geometric mean. The tables report means across seeds. Lower is better.

## Univariate GIFT-Eval

All seven recipes use the strict training split and fixed-context left padding at evaluation. Chronos-2 uses the requested horizon, rounded up to whole output patches. TimesFM-2.5 uses flip invariance. PatchTST-FM r1 uses official normalization and a minimum 128-step forecast mask within its 8192-step model window.

| Backbone | Context | Seeds | MASE | CRPS |
| --- | ---: | ---: | ---: | ---: |
| Chronos-2 | 4096 | 5 | 0.6972 | 0.4796 |
| Chronos-2 | 8192 | 3 | 0.6952 | 0.4775 |
| TimesFM-2.5 | 4096 | 4 | 0.7066 | 0.5069 |
| TimesFM-2.5 | 8192 | 3 | 0.7002 | 0.5006 |
| TimesFM-2.5 | 16384 | 3 | 0.6985 | 0.4985 |
| PatchTST-FM r1 | 4096 | 3 | 0.7008 | 0.4844 |
| PatchTST-FM r1 | 8064 | 4 | 0.6922 | 0.4764 |

The effective batch size is 48. The 100-epoch scheduler setting is distinct from the stopping limit. The recorded Chronos-2 and TimesFM-2.5 recipes stop at 12 epochs. Both r1 recipes specify 25, an exception to the 12-epoch description in the revised manuscript. The release preserves these recorded commands.

## Multivariate inference on Chronos-2

Table 4 uses prompts trained only on single variates from GIFT-Eval. At test time the model groups variates and shares information across items from the same window index. Evaluation keeps the original targets and uses no extra covariates. The values below use the default minimum forecast span of 128 and score the first H predictions.

| Benchmark | Context | Seeds | MASE | CRPS |
| --- | ---: | ---: | ---: | ---: |
| GIFT-Eval | 4096 | 5 | 0.694441 | 0.477648 |
| GIFT-Eval | 8192 | 3 | 0.690078 | 0.473200 |
| TIME | 4096 | 5 | 0.654999 | 0.553213 |
| TIME | 8192 | 3 | 0.658303 | 0.554011 |

Table 4 of the revised manuscript reports 0.695 MASE for GIFT-Eval at 4096. The archived mean rounds to 0.694. This discrepancy remains unresolved. The other seven PaCTS entries match after rounding.

The multivariate means were recomputed from archived per-seed summaries across 97 GIFT-Eval and 98 TIME configurations. [Validation](VALIDATION.md) describes the checks performed on this code.
