"""Check forecast span at the model boundary and horizon-only return values."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pacts.backbones.chronos2 import evaluate as evaluate_chronos2
from pacts.backbones.chronos2.evaluate import PromptedChronos2Predictor
from pacts.benchmarks.evaluate_time import predict_task


class RecordingModel:
    device = torch.device("cpu")
    chronos_config = SimpleNamespace(output_patch_size=16)
    base = SimpleNamespace(quantiles=torch.arange(1, 10) / 10)

    def __call__(self, context, num_output_patches, **kwargs):
        self.span = num_output_patches * 16
        values = self.span + torch.arange(self.span, dtype=torch.float32)
        return {"quantile_preds": values.expand(context.shape[0], 9, -1)}


class ChronosSpanTests(unittest.TestCase):
    def test_all_paths_preserve_horizon(self):
        rows = [
            {
                "target": np.arange(32, dtype=np.float32),
                "start": pd.Period("2020-01-01", freq="D"),
            }
        ]
        for horizon in [4, 128, 192]:
            for minimum in [None, 0, 256]:
                with self.subTest(horizon=horizon, minimum=minimum):
                    options = {} if minimum is None else {"min_forecast_span": minimum}
                    span = max(horizon, 0 if minimum is None else minimum)
                    model = RecordingModel()
                    forecasts = PromptedChronos2Predictor(
                        model, horizon, 32, **options
                    ).predict(rows)
                    padded_span = (span + 15) // 16 * 16
                    self.assertEqual(model.span, padded_span)
                    np.testing.assert_array_equal(
                        forecasts[0].quantile(0.5), padded_span + np.arange(horizon)
                    )

    def test_negative_span_rejected(self):
        with self.assertRaises(ValueError):
            PromptedChronos2Predictor(RecordingModel(), 4, 32, min_forecast_span=-1)

    def test_multivariate_order_and_groups(self):
        calls = []

        class Model(RecordingModel):
            def __call__(self, context, num_output_patches, group_ids, **kwargs):
                calls.append((context.clone(), group_ids.clone(), num_output_patches))
                return {
                    "quantile_preds": context[:, -1:, None].expand(
                        -1, 9, num_output_patches * 16
                    )
                }

        rows = [
            dict(
                item_id=str(i // 2),
                start=pd.Period("2021-01-01", freq="D"),
                target=np.full((2, 8), i) + np.arange(2)[:, None] * 10,
            )
            for i in range(4)
        ]
        args = SimpleNamespace(
            backbone="chronos2",
            multivariate=True,
            min_forecast_span=128,
            context_length=32,
            batch_size=64,
        )
        result = predict_task(evaluate_chronos2, Model(), rows, 3, args, 2)
        self.assertEqual(result.shape, (4, 9, 2, 3))
        np.testing.assert_equal(
            result[:, 0, :, 0], [[0, 10], [1, 11], [2, 12], [3, 13]]
        )
        self.assertEqual(len(calls), 2)
        for k, (ctx, groups, patches) in enumerate(calls):
            self.assertEqual(ctx.shape, (4, 32))
            self.assertEqual(ctx[:, -1].tolist(), [k, k + 10, k + 2, k + 12])
            self.assertEqual(groups.tolist(), [0] * 4)
            self.assertEqual(patches, 8)
        with self.assertRaises(ValueError):
            predict_task(evaluate_chronos2, Model(), rows, 3, args, 1)
        rows[1]["item_id"] = None
        with self.assertRaises(ValueError):
            predict_task(evaluate_chronos2, Model(), rows, 3, args, 2)


if __name__ == "__main__":
    unittest.main()
