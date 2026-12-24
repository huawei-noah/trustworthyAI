# Release validation

## Re-run locally

Use Python 3.12 with PyTorch installed. The full test suite needs all three backbone libraries.

```bash
python -m pip install -r requirements-timesfm.txt
OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 python -m unittest discover -s tests -v
bash scripts/chronos2/train_4096.sh --dry-run
```

## Checks performed on 2026-12-24

- Twelve CPU tests passed with Python 3.12.5 and PyTorch 2.13.0. Tests cover strict splits, gradients, frozen weights, window grouping, score completeness and prompt reloads. Each trainer performed a synthetic optimizer step and a validation pass using a tiny random backbone. Each evaluation adapter then loaded the saved prompt, including overridden dimensions.
- The seven default recipes retained the training values of the December 17 snapshot. For each recipe, a comparison on tiny models with context shortened to 128 produced identical predictions, losses and trainable gradients. This comparison checks the refactor at small scale.
- All 32 generated command cases passed argument parsing. They cover default and customized training, both evaluation benchmarks and Chronos-2 multivariate inference.
- Synthetic data passed the external TIME dataset, windowing and saving code for all three univariate paths and Chronos-2 multivariate inference. The GIFT-Eval checks used a synthetic dataset interface with GluonTS scoring for the same four paths.

No pretrained-weight, CUDA training or full-benchmark run was performed for this package. The [reported scores](RESULTS.md) come from archived experiments.
