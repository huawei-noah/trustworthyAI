"""Check that actual sampled training/validation targets exclude GIFT test windows."""

import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import datasets as hfds
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pacts import data as gd

CTX, PRED, MIN_FUTURE, VAL_MIN_FUTURE, NINST = 4096, 96, 8, 2, 8
SYNTH = [
    ("SZ_TAXI/15T", "15T", [2976] * 4),
    ("bizitobs_l2c/H", "H", [2664] * 3),
    ("car_parts_with_missing", "M", [51] * 5),
    ("m4_yearly", "A", [19, 21, 22, 35, 284]),
    ("m4_quarterly", "Q", [24, 30, 47, 96]),
    ("electricity/H", "H", [35064] * 2),
]


def make_root():
    root = Path(tempfile.mkdtemp(prefix="gift_synth_"))
    for task, freq, lens in SYNTH:
        rng = np.random.default_rng(0)
        rows = {"item_id": [], "start": [], "freq": [], "target": []}
        for k, T in enumerate(lens):
            rows["item_id"].append(f"{task}#{k}")
            rows["start"].append(pd.Timestamp("2020-01-01"))
            rows["freq"].append(freq)
            rows["target"].append(
                (rng.standard_normal(T).cumsum() + 100).astype(np.float32).tolist()
            )
        feats = hfds.Features(
            {
                "item_id": hfds.Value("string"),
                "start": hfds.Value("timestamp[s]"),
                "freq": hfds.Value("string"),
                "target": hfds.Sequence(hfds.Value("float32")),
            }
        )
        d = hfds.Dataset.from_dict(rows, features=feats)
        (root / task).parent.mkdir(parents=True, exist_ok=True)
        d.save_to_disk(str(root / task))
    return root


def instances(ds, collate, i):
    """对第 i 条,直接跑 collate 的 splitter,返回 [(future_start_idx, n_valid_future)]。"""
    entry = ds[i]
    T0 = entry["start"]
    out = []
    for ins in collate.splitter([entry], is_train=True):
        fs = (ins["forecast_start"] - T0).n // T0.freq.n
        fut = np.asarray(ins["future_target"], dtype=np.float32).reshape(-1)
        tpl = int(ins.get("_train_pred_len", 0) or 0)
        n_valid = int(np.isfinite(fut).sum())
        if 0 < tpl < n_valid:
            n_valid = tpl
        out.append((int(fs), n_valid))
    return out


def run(root, strict):
    gd.STRICT_TEST_CUT = bool(strict)
    os.environ["GIFT_EVAL"] = str(root)
    specs = [gd.TaskSpec(name=t, storage_env_var="GIFT_EVAL") for (t, _, _) in SYNTH]
    short = [t for (t, _, _) in SYNTH if t != "SZ_TAXI/15T" and t != "electricity/H"]
    tr = gd.GiftEvalPretrainSeriesDataset(
        specs,
        split="train",
        context_length=CTX,
        prediction_length=PRED,
        storage_env_var="GIFT_EVAL",
        horizon_mask_tasks=short,
    )
    va = gd.GiftEvalPretrainSeriesDataset(
        specs,
        split="val",
        context_length=CTX,
        prediction_length=PRED,
        storage_env_var="GIFT_EVAL",
        horizon_mask_tasks=short,
    )
    c_tr = gd.make_instance_collate_fn(
        CTX, PRED, NINST, min_future=MIN_FUTURE, val_boundary=False
    )
    c_va = gd.make_instance_collate_fn(
        CTX,
        PRED,
        NINST,
        min_future=VAL_MIN_FUTURE,
        val_boundary=True,
        train_end_ratio=gd.GiftEvalPretrainSeriesDataset.TRAIN_END_RATIO,
    )
    report = {}
    for i, (tid, row, _d) in enumerate(tr.index):
        task = tr._names[tid]
        T = dict(((t, lens) for (t, _, lens) in SYNTH))[task][row]
        test_start = T - gd.GIFTEVAL_TEST_LEN[task]
        worst_tr = worst_va = 0
        n_tr = n_va = 0
        for _rep in range(5):
            for fs, nv in instances(tr, c_tr, i):
                n_tr += 1
                worst_tr = max(worst_tr, fs + nv - test_start)
        for fs, nv in instances(va, c_va, i):
            n_va += 1
            worst_va = max(worst_va, fs + nv - test_start)
        r = report.setdefault(
            task, {"n_tr": 0, "n_va": 0, "ov_tr": 0, "ov_va": 0, "Ts": []}
        )
        r["n_tr"] += n_tr
        r["n_va"] += n_va
        r["ov_tr"] = max(r["ov_tr"], worst_tr)
        r["ov_va"] = max(r["ov_va"], worst_va)
        r["Ts"].append(T)
    return report


class SplitTests(unittest.TestCase):
    def test_sampled_targets_exclude_test(self):
        root = make_root()
        old = os.environ.get("GIFT_EVAL")
        try:
            report = run(root, True)
            for task, r in report.items():
                self.assertEqual(r["ov_tr"], 0, task)
                self.assertEqual(r["ov_va"], 0, task)
                self.assertGreater(r["n_tr"], 0, task)
        finally:
            shutil.rmtree(root)
            if old is None:
                os.environ.pop("GIFT_EVAL", None)
            else:
                os.environ["GIFT_EVAL"] = old


if __name__ == "__main__":
    unittest.main()
