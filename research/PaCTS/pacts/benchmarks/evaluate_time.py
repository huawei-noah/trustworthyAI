"""TIME evaluation with PaCTS and optional Chronos-2 multivariate inference."""

import argparse
import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
QUANTILES = [i / 10 for i in range(1, 10)]


def split_variates(inputs):
    rows, counts = [], []
    for entry in inputs:
        target = np.asarray(entry["target"], dtype=np.float32)
        target = target[None, :] if target.ndim == 1 else target
        if target.ndim != 2:
            raise ValueError(f"Invalid target shape: {target.shape}")
        counts.append(len(target))
        rows.extend({**entry, "target": row} for row in target)
    if not rows:
        raise ValueError("Empty TIME test split")
    return rows, counts


def regroup(predictions, counts, horizon):
    predictions = np.asarray(predictions)
    if predictions.shape != (sum(counts), 9, horizon):
        raise ValueError(f"Forecast shape mismatch: {predictions.shape}")
    if not np.isfinite(predictions).all():
        raise ValueError("Nonfinite TIME forecasts")
    if len(set(counts)) != 1:
        raise ValueError("TIME saver requires a consistent variate count per task")
    return predictions.reshape(len(counts), counts[0], 9, horizon).transpose(0, 2, 1, 3)


def predict_task(module, model, inputs, horizon, args, windows):
    cls = getattr(
        module,
        {
            "chronos2": "PromptedChronos2Predictor",
            "timesfm25": "TimesFM25GiftPredictor",
            "patchtst_r1": "PatchTSTFMGiftPredictor",
        }[args.backbone],
    )
    options = {}
    if args.backbone == "chronos2":
        options.update(
            min_forecast_span=args.min_forecast_span,
            multivariate=args.multivariate,
            cross_learning=args.multivariate,
            window_major=args.multivariate,
            expected_windows=windows,
        )
    predictor = cls(
        model=model,
        prediction_length=horizon,
        context_length=args.context_length,
        batch_size=100 if args.multivariate else args.batch_size,
        **options,
    )
    predictor.pad_to_ctx = True
    if args.multivariate:
        rows = inputs
        counts = [np.atleast_2d(e["target"]).shape[0] for e in inputs]
    else:
        rows, counts = split_variates(inputs)
    forecasts = predictor.predict(rows)
    # GIFT stores a multivariate quantile as (horizon, variates).
    # TIME expects (item, quantile, variate, horizon).
    predictions = np.asarray([[f.quantile(q) for q in QUANTILES] for f in forecasts])
    if args.multivariate and predictions.ndim == 4:
        predictions = predictions.transpose(0, 3, 1, 2).reshape(-1, 9, horizon)
    return regroup(predictions, counts, horizon)


def main():
    p = argparse.ArgumentParser(allow_abbrev=False, description=__doc__)
    p.add_argument(
        "--backbone", choices=["chronos2", "timesfm25", "patchtst_r1"], required=True
    )
    p.add_argument("--multivariate", action="store_true")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--model_id")
    p.add_argument("--time_repo", required=True)
    p.add_argument("--time_data", required=True)
    p.add_argument("--context_length", type=int, required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--datasets", default="all")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--pretrain_ckpt")
    args = p.parse_args()
    if args.multivariate and args.backbone != "chronos2":
        p.error("Multivariate inference requires Chronos-2")
    args.min_forecast_span = 128 if args.multivariate else 0
    if args.multivariate:
        args.batch_size = 100
    if args.backbone == "patchtst_r1" and not args.pretrain_ckpt:
        p.error("PatchTST-FM requires --pretrain_ckpt")
    sys.path.insert(0, str(Path(args.time_repo).resolve() / "src"))
    import torch
    from gluonts.time_feature import get_seasonality
    from timebench.evaluation.data import (
        Dataset,
        get_dataset_settings,
        load_dataset_config,
    )
    from timebench.evaluation.saver import save_window_predictions
    from timebench.evaluation.utils import get_available_terms

    config = load_dataset_config(ROOT / "benchmark/time_datasets.yaml")
    all_names = list(config["datasets"])
    names = all_names if args.datasets == "all" else args.datasets.split()
    if not names or len(set(names)) != len(names) or set(names) - set(all_names):
        p.error("Unknown or duplicate TIME dataset names")
    plan = [
        f"{name}/{term}" for name in names for term in get_available_terms(name, config)
    ]
    expected = json.loads((ROOT / "benchmark/time_all98.json").read_text())
    if args.datasets == "all" and sorted(plan) != expected:
        raise RuntimeError("TIME ALL98 plan mismatch")
    out = Path(args.output_dir)
    if out.exists() and any(out.iterdir()):
        p.error("Use an empty output directory to avoid mixing runs")
    out.mkdir(parents=True, exist_ok=True)
    status = {
        "status": "running",
        "scope": args.datasets,
        "planned": plan,
        "completed": [],
        "arguments": vars(args),
    }
    status_path = out / "evaluation.json"
    status_path.write_text(json.dumps(status, indent=2))
    a = SimpleNamespace(**vars(args))
    a.model_id = (
        args.model_id
        or {
            "chronos2": "amazon/chronos-2",
            "timesfm25": "google/timesfm-2.5-200m-pytorch",
            "patchtst_r1": "",
        }[args.backbone]
    )
    module = importlib.import_module(f"pacts.backbones.{args.backbone}.evaluate")
    model, _, _ = module.build_model(a, torch.device(args.device))
    for key in plan:
        name, term = key.rsplit("/", 1)
        settings = get_dataset_settings(name, term, config)
        horizon = settings["prediction_length"]
        ds = Dataset(
            name=name,
            term=term,
            to_univariate=False,
            storage_path=args.time_data,
            **settings,
        )
        result = predict_task(
            module, model, list(ds.test_data.input), horizon, args, ds.windows
        )
        save_window_predictions(
            dataset=ds,
            fc_quantiles=result,
            ds_config=key,
            output_base_dir=str(out),
            seasonality=get_seasonality(ds.freq),
            model_hyperparams={
                **vars(args),
                "per_variate_rows": not args.multivariate,
                "cross_learning": args.multivariate,
                "window_major": args.multivariate,
                "flip_invariance": args.backbone == "timesfm25",
            },
            quantile_levels=QUANTILES,
        )
        status["completed"].append(key)
        status_path.write_text(json.dumps(status, indent=2))
    if status["completed"] != plan:
        raise RuntimeError("Incomplete TIME run")
    status["status"] = "complete"
    status_path.write_text(json.dumps(status, indent=2))
    print(f"TIME complete: {len(plan)} tasks -> {out}")


if __name__ == "__main__":
    main()
