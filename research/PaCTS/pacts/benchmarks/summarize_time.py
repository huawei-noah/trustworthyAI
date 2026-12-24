"""Aggregate a complete TIME run against matching seasonal-naive results."""

import argparse
import json
from pathlib import Path

import numpy as np


def summarize(result_dir, seasonal_naive):
    status = json.loads((result_dir / "evaluation.json").read_text())
    expected = json.loads(
        (Path(__file__).resolve().parents[2] / "benchmark/time_all98.json").read_text()
    )
    if (
        status["status"] != "complete"
        or status["scope"] != "all"
        or sorted(status["planned"]) != expected
        or sorted(status["completed"]) != expected
    ):
        raise ValueError("Only a complete ALL98 run can produce an overall score")
    ratios = {"MASE": [], "CRPS": []}
    for key in expected:
        with (
            np.load(result_dir / key / "metrics.npz") as ours,
            np.load(seasonal_naive / key / "metrics.npz") as reference,
        ):
            for metric in ratios:
                x, y = (
                    float(np.nanmean(ours[metric])),
                    float(np.nanmean(reference[metric])),
                )
                if not np.isfinite([x, y]).all() or x < 0 or y <= 0:
                    raise ValueError(f"Invalid {metric} for {key}: {x}, {y}")
                ratios[metric].append(x / y)
    return {
        m: 0.0 if 0 in r else float(np.exp(np.mean(np.log(r))))
        for m, r in ratios.items()
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--seasonal-naive", type=Path, required=True)
    args = p.parse_args(argv)
    print(json.dumps(summarize(args.results, args.seasonal_naive), indent=2))


if __name__ == "__main__":
    main()
