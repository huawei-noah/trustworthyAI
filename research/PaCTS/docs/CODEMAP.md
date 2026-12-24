# Code map

Start with [run.py](../run.py). It dispatches training, GIFT-Eval, TIME evaluation and TIME aggregation. Shell wrappers in [scripts](../scripts/) call the same entry point.

| Location | Responsibility |
| --- | --- |
| [configs/defaults.json](../configs/defaults.json) | Shared settings and the per-backbone and per-context defaults |
| [pacts/prompt.py](../pacts/prompt.py) | Statistics, adaptive segments, low-rank conditioning and segment attention |
| [pacts/data.py](../pacts/data.py) | Training windows, sampling and exclusion of benchmark test windows |
| [pacts/checkpoint.py](../pacts/checkpoint.py) | Restore the prompt configuration and check compatibility |
| [pacts/backbones/](../pacts/backbones/) | Each backbone has an adapter, a trainer and a GIFT-Eval predictor and evaluator |
| [pacts/benchmarks/](../pacts/benchmarks/) | Shared scoring, task completeness checks and TIME integration |
| [benchmark/](../benchmark/) | Benchmark task manifests |
| [tests/](../tests/) | Offline CPU tests |

## Backbone-specific code

- [Chronos-2](../pacts/backbones/chronos2/) loads the backbone from the Chronos package. Its predictor handles both independent variates and window-major cross-learning.
- [TimesFM-2.5](../pacts/backbones/timesfm25/) loads the backbone from TimesFM. The adapter handles prompt generation and forecasting. [attention.py](../pacts/backbones/timesfm25/attention.py) implements the position and masking logic for prepended tokens.
- [PatchTST-FM r1](../pacts/backbones/patchtst_r1/) uses the local model definition in `models/` to load the official snapshot. The adapter handles the fixed model window and forecast mask.
