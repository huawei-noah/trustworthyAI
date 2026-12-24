"""A partial evaluation must never be reported as a successful complete run."""

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pacts.benchmarks.eval_integrity import EXPECTED_ALL97, EvalPlan


class IntegrityTests(unittest.TestCase):
    def test_excluded_checkpoint_is_rejected(self):
        from pacts.checkpoint import validate_release_config

        validate_release_config({"deep_prompt": False, "seg_mode": "adaptive_horizon"})
        for bad in [
            {"deep_prompt": True},
            {"long_ctx_len": 8192},
            {"seg_mode": "fixed_len"},
        ]:
            with self.assertRaises(ValueError):
                validate_release_config(bad)

    def test_incomplete_and_duplicate_plans_are_rejected(self):
        keys = sorted(EXPECTED_ALL97)
        with self.assertRaises(AssertionError):
            EvalPlan(keys[:-1], "all", "unused.csv")
        with self.assertRaises(AssertionError):
            EvalPlan(keys + [keys[0]], "all", "unused.csv")

    def test_partial_run_fails_and_complete_run_passes(self):
        keys = sorted(EXPECTED_ALL97)
        with (
            tempfile.TemporaryDirectory() as tmp,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            plan = EvalPlan(keys, "all", Path(tmp) / "scores.csv")
            for key in keys[:-1]:
                plan.done(key, 1.0, 1.0)
            self.assertFalse(plan.finalize())
            self.assertNotEqual(plan.exit_code, 0)
            plan.done(keys[-1], 1.0, 1.0)
            self.assertTrue(plan.finalize())
            self.assertEqual(plan.exit_code, 0)


if __name__ == "__main__":
    unittest.main()
