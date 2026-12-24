# PaCTS

Code for **Instance-Adaptive Prompts as Context for Time-Series Foundation Models** (ICLR 2027).

[Apache-2.0](LICENSE) · [Evaluation protocols](docs/RESULTS.md) · [Validation](docs/VALIDATION.md) · [Code map](docs/CODEMAP.md)

Zehao Xiao, Shifeng Xie, Lei Zan, Jianfeng Zhang, Lujia Pan, Ievgen Redko, Malik Tiomoko, and Keli Zhang.

PaCTS generates instance-adaptive prompts from the visible time-series history while keeping the forecasting backbone frozen. We support **Chronos-2**, **TimesFM-2.5**, and **PatchTST-FM r1**.

![PaCTS architecture](assets/architecture.png)

## Quick start

From the repository root, enter `research/PaCTS/`. All commands below run from this directory. Use Python 3.12 and install PyTorch for your CUDA environment first.

```bash
cd research/PaCTS
python -m pip install -r requirements.txt
python run.py train chronos2_4096 --dry-run
```

The preview prints the training command without loading weights or data. For TimesFM-2.5 or the full CPU test suite, install `requirements-timesfm.txt` as well.

### 1. Prepare data and backbones

Follow [GIFT-Eval](https://github.com/SalesforceAIResearch/gift-eval) to obtain the datasets and evaluation code. Point `GIFT_EVAL` to the directory containing the individual datasets. Training needs only this data path and the chosen backbone. The two other paths below are used for GIFT-Eval scoring.

```bash
export GIFT_EVAL=/path/to/gift-eval-data
export GIFT_EVAL_REPO=/path/to/gift-eval
export GIFT_DATASET_PROPERTIES=/path/to/dataset_properties.json
```

No weights or trained prompts are distributed. Chronos-2 and TimesFM-2.5 load the official pretrained models through their Python packages. For PatchTST-FM r1, download the [official snapshot](https://huggingface.co/ibm-research/patchtst-fm-r1) and set `R1_CHECKPOINT` to its directory containing `config.json` and `model.safetensors`.

### 2. Train and evaluate

```bash
python run.py train chronos2_4096
python run.py evaluate chronos2_4096
```

Training freezes the backbone and learns prompts from individual variates. The evaluator automatically loads the prompt with the lowest validation loss from `runs/chronos2_4096_seed0/checkpoint_best.pt`. The output CSV is `runs/chronos2_4096_seed0_prompt_f0.csv`. Use the same configuration and seed for training and evaluation. Use `--ckpt` to select a different local prompt file.

| Backbone | Configuration names | Backbone source |
| --- | --- | --- |
| Chronos-2 | `chronos2_4096`, `chronos2_8192` | [Amazon Chronos](https://github.com/amazon-science/chronos-forecasting) |
| TimesFM-2.5 | `timesfm25_4096`, `timesfm25_8192`, `timesfm25_16384` | [Google TimesFM](https://github.com/google-research/timesfm) |
| PatchTST-FM r1 | `patchtst_r1_4096`, `patchtst_r1_8064` | [Local architecture](pacts/backbones/patchtst_r1/models/) and official weights |

### 3. Evaluate on TIME

Use the same GIFT-Eval prompt. Follow the [TIME benchmark](https://github.com/zqiao11/TIME) setup and obtain the matching seasonal-naive normalization statistics from [TIME-Output](https://huggingface.co/datasets/Real-TSF/TIME-Output).

```bash
export TIME_REPO=/path/to/TIME
export TIME_DATASET=/path/to/TIME-data
python run.py evaluate-time chronos2_4096
python run.py summarize-time \
  --results runs/chronos2_4096_seed0_prompt_f0_time \
  --seasonal-naive /path/to/TIME-Output/results/seasonal_naive
```

TIME writes predictions, window metrics and a completion manifest. Use an empty results directory for each run. Report aggregate scores only after all 97 GIFT-Eval or 98 TIME configurations have completed.

## Multivariate inference

Chronos-2 reuses the univariate prompt directly. No additional training is required.

```bash
python run.py evaluate chronos2_4096 --multivariate
python run.py evaluate-time chronos2_4096 --multivariate
```

The univariate path requests enough patches to cover the task horizon H. Multivariate inference uses a minimum span of 128, groups up to 100 items at the same window index for cross-learning and restores the original order. Both score only H steps. Multivariate output names include `_mv_f128`. See [results and protocol notes](docs/RESULTS.md).

## Defaults and optional tuning

Each backbone and context has one [paper recipe](configs/defaults.json). The shared defaults use 10 prompt tokens, rank 4, a hidden width of 32 and up to 16 segments. The effective batch size is 48. GPU and seed default to 0.

Run `python run.py --help` for training options. For example, to change the learning rate while keeping the default run intact, use a separate output directory.

```bash
python run.py train chronos2_4096 --lr 0.0005 --output-dir runs/trial
python run.py evaluate chronos2_4096 --output-dir runs/trial
```

With training overrides and no explicit output directory, training writes to `runs/custom`. Pass `--output-dir runs/custom` at evaluation. The evaluator restores the prompt dimensions from the saved training configuration.

## Tests and license

Run `python -m unittest discover -s tests -v` for offline CPU checks. See [validation](docs/VALIDATION.md) for coverage and limitations.

PaCTS is released under [Apache-2.0](LICENSE). See [third-party notices](docs/THIRD_PARTY.md) for included code and external assets.
