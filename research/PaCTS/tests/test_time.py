"""TIME aggregation and layout checks."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pacts.benchmarks.evaluate_time import regroup, split_variates
from pacts.benchmarks.summarize_time import summarize

ROOT = Path(__file__).resolve().parents[1]


class TimeTests(unittest.TestCase):
    def test_time_variate_order(self):
        inputs = [
            {"target": np.arange(24).reshape(2, 12)},
            {"target": np.arange(24, 48).reshape(2, 12)},
        ]
        rows, counts = split_variates(inputs)

        predictions = np.stack(
            [np.full((9, 3), row["target"][-1], dtype=float) for row in rows]
        )
        result = regroup(predictions, counts, 3)
        self.assertEqual(result.shape, (2, 9, 2, 3))
        np.testing.assert_equal(result[:, 0, :, 0], [[11, 23], [35, 47]])
        with self.assertRaises(ValueError):
            regroup(predictions[:-1], counts, 3)
        predictions[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            regroup(predictions, counts, 3)

    def test_time_full_scope_and_normalization(self):
        expected = json.loads((ROOT / "benchmark/time_all98.json").read_text())
        self.assertEqual(len(expected), 98)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ours = root / "ours"
            sn = root / "sn"
            ours.mkdir()
            status = {
                "status": "complete",
                "scope": "all",
                "planned": expected,
                "completed": expected,
            }
            (ours / "evaluation.json").write_text(json.dumps(status))
            for key in expected:
                for path, value in [(ours, 2.0), (sn, 4.0)]:
                    d = path / key
                    d.mkdir(parents=True)
                    np.savez(d / "metrics.npz", MASE=[value, value], CRPS=[value / 10])
            self.assertAlmostEqual(summarize(ours, sn)["MASE"], 0.5)
            self.assertAlmostEqual(summarize(ours, sn)["CRPS"], 0.5)
            (sn / expected[-1] / "metrics.npz").unlink()
            with self.assertRaises(FileNotFoundError):
                summarize(ours, sn)
            status["completed"] = expected[:-1]
            (ours / "evaluation.json").write_text(json.dumps(status))
            with self.assertRaises(ValueError):
                summarize(ours, sn)


if __name__ == "__main__":
    unittest.main()
