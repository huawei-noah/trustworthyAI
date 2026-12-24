# Third-party components

- `pacts/backbones/patchtst_r1/models/` contains the minimal PatchTST-FM architecture used by the original experiments. The underlying model files retain the TSFM contributors' copyright notice and originate from [IBM Granite TSFM](https://github.com/ibm-granite/granite-tsfm), distributed under [Apache-2.0](https://github.com/ibm-granite/granite-tsfm/blob/main/LICENSE). The local `PatchTSTFM.py` adapter maps the trainer configuration to that model. Pretraining code and weights are excluded.
- Chronos-2 uses [Amazon Chronos](https://github.com/amazon-science/chronos-forecasting). The prompt adapter follows the backbone's preprocessing, forecast output, and loss interfaces.
- TimesFM-2.5 uses [Google TimesFM](https://github.com/google-research/timesfm). The attention adapter preserves its attention computation while assigning prompt positions and masks.
- Evaluation uses [GIFT-Eval](https://github.com/SalesforceAIResearch/gift-eval) and GluonTS. The seasonal-naive reference values and the 97-configuration manifest preserve the experimental evaluation scope.

- TIME evaluation uses the external [TIME benchmark](https://github.com/zqiao11/TIME) dataset and saver APIs. `benchmark/time_datasets.yaml` is the task configuration from the experiment checkout; `time_all98.json` records its evaluation scope. TIME code is Apache-2.0; datasets and reference results have separate upstream terms.

The authors release PaCTS under [Apache-2.0](../LICENSE). The bundled third-party components retain their original notices. Obtain weights and datasets under their respective upstream terms.
