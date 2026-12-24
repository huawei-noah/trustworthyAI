"""Evaluate PaCTS on TimesFM-2.5 with the nine GIFT quantiles."""

import argparse
import csv
import json
import logging
import sys
from pathlib import Path

from pacts.benchmarks.eval_integrity import EvalPlan

logging.getLogger("gluonts.model.forecast").addFilter(
    type(
        "F",
        (logging.Filter,),
        {
            "filter": lambda self, r: (
                "mean prediction is not stored" not in r.getMessage()
            )
        },
    )()
)
import numpy as np
import torch
from gluonts.ev.metrics import (
    MAE,
    MAPE,
    MASE,
    MSE,
    MSIS,
    ND,
    NRMSE,
    RMSE,
    SMAPE,
    MeanWeightedSumQuantileLoss,
)
from gluonts.itertools import batcher
from gluonts.model import evaluate_model
from gluonts.model.forecast import QuantileForecast
from gluonts.time_feature import get_seasonality

from pacts.backbones.timesfm25.adapter import (
    PromptedTimesFM25,
    TimesFM25PromptCFG,
    load_timesfm25_backbone,
)

GIFT_EVAL_Q = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


class TimesFM25GiftPredictor:
    """forecast flag 的应用位置:normalize 在模型内部;flip / is_positive 在这里,
    对**原始尺度**输出做 —— 与官方在归一空间做代数等价(见 wrapper docstring)。"""

    def __init__(
        self,
        model,
        prediction_length,
        context_length,
        batch_size=64,
        quantile_levels=GIFT_EVAL_Q,
        flip_invariance=True,
        infer_is_positive=True,
    ):
        self.model = model
        self.prediction_length = prediction_length
        self.context_length = context_length
        self.batch_size = batch_size
        self.pad_to_ctx = False
        self.quantile_levels = quantile_levels
        self.flip_invariance = flip_invariance
        self.infer_is_positive = infer_is_positive

    def _run(self, ctx, mask):
        """-> [B, H, 10](index 0 = mean,1..9 = 分位),原始尺度"""
        out = self.model(
            context=ctx, context_mask=mask, prediction_length=self.prediction_length
        )
        return torch.cat(
            [out["mean_preds"].unsqueeze(-1), out["quantile_preds"].permute(0, 2, 1)],
            dim=-1,
        )

    @torch.no_grad()
    def predict(self, test_data_input):
        device = self.model.device
        bs = self.batch_size
        if not isinstance(test_data_input, (list, tuple)):
            test_data_input = list(test_data_input)
        n_expected = len(test_data_input)
        q_str = list(map(str, self.quantile_levels))
        while True:
            try:
                all_forecasts = []
                for batch in batcher(test_data_input, batch_size=bs):
                    targets = []
                    for entry in batch:
                        t = np.asarray(entry["target"], dtype=np.float32)
                        if t.ndim > 1:
                            t = t.reshape(-1)
                        if len(t) > self.context_length:
                            t = t[-self.context_length :]
                        targets.append(t)
                    max_len = max((len(t) for t in targets))
                    if getattr(self, "pad_to_ctx", False):
                        max_len = max(max_len, int(self.context_length))
                    B = len(targets)
                    context = np.full((B, max_len), np.nan, dtype=np.float32)
                    for i, t in enumerate(targets):
                        context[i, -len(t) :] = t
                    ctx = torch.tensor(context, device=device)
                    mask = torch.isfinite(ctx).float()
                    is_positive = None
                    if self.infer_is_positive:
                        vals = torch.where(
                            mask > 0,
                            torch.nan_to_num(ctx, nan=0.0),
                            torch.full_like(ctx, 1000000000.0),
                        )
                        is_positive = torch.all(vals >= 0, dim=-1, keepdim=True)
                    full = self._run(ctx, mask)
                    if self.flip_invariance:
                        flip = self._run(-ctx, mask)
                        flip = torch.cat(
                            [flip[..., :1], torch.flip(flip[..., 1:], dims=(-1,))],
                            dim=-1,
                        )
                        full = (full - flip) / 2
                    if is_positive is not None:
                        full = torch.where(
                            is_positive[..., None], torch.clamp(full, min=0.0), full
                        )
                    qp = full[..., 1:].float().cpu().numpy()
                    qp = np.transpose(qp, (0, 2, 1))
                    for i, entry in enumerate(batch):
                        all_forecasts.append(
                            QuantileForecast(
                                item_id=entry.get("item_id", None),
                                forecast_arrays=qp[i],
                                start_date=entry["start"] + len(entry["target"]),
                                forecast_keys=q_str,
                            )
                        )
                break
            except torch.cuda.OutOfMemoryError:
                if bs <= 1:
                    raise
                print(f"[OOM] batch_size {bs} -> {bs // 2}")
                bs = max(1, bs // 2)
                torch.cuda.empty_cache()
        if len(all_forecasts) != n_expected:
            raise RuntimeError(
                f"forecast 条数不符:得到 {len(all_forecasts)},期望 {n_expected}(疑 OOM 重试后输入被耗尽或 batch 丢失)"
            )
        return all_forecasts


def build_model(args, device):
    base, _ = load_timesfm25_backbone(args.model_id, device, torch_dtype=torch.float32)
    from pacts.checkpoint import load_prompt

    ckpt, cfg = load_prompt(
        args.ckpt, "timesfm25", args.context_length, TimesFM25PromptCFG
    )
    model = PromptedTimesFM25(base, cfg).to(device)
    model.freeze_base()
    missing, unexpected = model.load_state_dict(ckpt["model_state_dict"], strict=False)
    real_missing = [k for k in missing if not k.startswith("base.")]
    if real_missing:
        raise RuntimeError(f"Prompt checkpoint missing keys: {real_missing}")
    if unexpected:
        raise RuntimeError(
            f"Prompt checkpoint has keys the model did not build (trained params would be dropped): {unexpected}. 评测端 cfg 没从 ckpt 复原对应旋钮 —— 先修 build_model,别硬评。"
        )
    print(f"Loaded: epoch={ckpt.get('epoch')}, val_loss={ckpt.get('val_loss', 'N/A')}")
    model.eval()
    return (model, cfg, "tfm25_prompted")


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--model_id", type=str, default="google/timesfm-2.5-200m-pytorch")
    p.add_argument("--gift_eval_repo", type=str, required=True)
    p.add_argument("--dataset_properties", type=str, required=True)
    p.add_argument(
        "--context_length",
        type=int,
        default=4096,
        help="history 上限(32 的倍数;模型上限 16384)",
    )
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--datasets", type=str, default="all")
    p.add_argument("--out_csv", type=str, default="tfm25_prompted")
    args = p.parse_args()
    device = torch.device(
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else args.device
        if args.device != "auto"
        else "cpu"
    )
    sys.path.append(args.gift_eval_repo)
    from src.gift_eval.data import Dataset

    dataset_properties_map = json.load(open(args.dataset_properties))
    model, cfg, model_name = build_model(args, device)
    print(
        f"[flags] normalize_inputs={cfg.normalize_inputs} flip_invariance={True} infer_is_positive={True}"
    )
    with torch.no_grad():
        dummy = torch.randn(2, 512, device=device)
        out = model(context=dummy, prediction_length=8)
        assert out["quantile_preds"].shape == (
            2,
            9,
            8,
        ), f"smoke shape {out['quantile_preds'].shape}"
        out_long = model(context=dummy, prediction_length=200)
        assert out_long["quantile_preds"].shape == (
            2,
            9,
            200,
        ), f"smoke(long) shape {out_long['quantile_preds'].shape}"
    print("[smoke] dummy predict OK(含 H>128 滑窗路径)")
    electricity_datasets = "electricity/15T electricity/H electricity/D electricity/W"
    m4_datasets = "m4_yearly m4_quarterly m4_monthly m4_weekly m4_daily m4_hourly"
    solar_data = "solar/10T solar/H solar/D solar/W"
    kdd_data = "kdd_cup_2018_with_missing/H kdd_cup_2018_with_missing/D"
    other_data = "bitbrains_fast_storage/5T bitbrains_fast_storage/H bitbrains_rnd/5T bitbrains_rnd/H bizitobs_application bizitobs_l2c/5T bizitobs_l2c/H bizitobs_service car_parts_with_missing covid_deaths ett1/15T ett1/D ett1/H ett1/W ett2/15T ett2/D ett2/H ett2/W hierarchical_sales/D hierarchical_sales/W hospital jena_weather/10T jena_weather/D jena_weather/H LOOP_SEATTLE/5T LOOP_SEATTLE/D LOOP_SEATTLE/H M_DENSE/D M_DENSE/H restaurant saugeenday/D saugeenday/M saugeenday/W SZ_TAXI/15T SZ_TAXI/H temperature_rain_with_missing us_births/D us_births/M us_births/W"
    long_ctx_data = "LOOP_SEATTLE/5T LOOP_SEATTLE/H bitbrains_rnd/5T bizitobs_l2c/5T bizitobs_application solar/10T solar/H SZ_TAXI/15T us_births/D saugeenday/D M_DENSE/H jena_weather/H jena_weather/10T ett2/15T bizitobs_service ett2/H ett1/15T ett1/H electricity/H electricity/15T kdd_cup_2018_with_missing/H bitbrains_fast_storage/5T"
    short_ctx_data = "electricity/D electricity/W m4_monthly m4_quarterly m4_yearly m4_daily m4_hourly m4_weekly solar/D solar/W kdd_cup_2018_with_missing/D bitbrains_fast_storage/H bitbrains_rnd/H bizitobs_l2c/H car_parts_with_missing covid_deaths ett1/D ett1/W ett2/D ett2/W hierarchical_sales/D hierarchical_sales/W hospital LOOP_SEATTLE/D jena_weather/D M_DENSE/D restaurant saugeenday/M saugeenday/W SZ_TAXI/H temperature_rain_with_missing us_births/M us_births/W"
    med_long_datasets = "electricity/15T electricity/H solar/10T solar/H kdd_cup_2018_with_missing/H LOOP_SEATTLE/5T LOOP_SEATTLE/H SZ_TAXI/15T M_DENSE/H ett1/15T ett1/H ett2/15T ett2/H jena_weather/10T jena_weather/H bitbrains_fast_storage/5T bitbrains_rnd/5T bizitobs_application bizitobs_service bizitobs_l2c/5T bizitobs_l2c/H"
    no_long_medium = [
        "bitbrains_fast_storage/H",
        "bitbrains_rnd/H",
        "car_parts_with_missing",
        "covid_deaths",
        "ett1/D",
        "ett1/W",
        "ett2/D",
        "ett2/W",
        "hierarchical_sales/D",
        "hierarchical_sales/W",
        "hospital",
        "jena_weather/D",
        "LOOP_SEATTLE/D",
        "M_DENSE/D",
        "restaurant",
        "saugeenday/D",
        "saugeenday/M",
        "saugeenday/W",
        "SZ_TAXI/H",
        "temperature_rain_with_missing",
        "us_births/D",
        "us_births/M",
        "us_births/W",
        "solar/D",
        "solar/W",
        "electricity/D",
        "electricity/W",
        "kdd_cup_2018_with_missing/D",
        "m4_weekly",
        "m4_monthly",
        "m4_daily",
        "m4_yearly",
        "m4_quarterly",
        "m4_hourly",
    ]
    pretty_names = {
        "saugeenday": "saugeen",
        "temperature_rain_with_missing": "temperature_rain",
        "kdd_cup_2018_with_missing": "kdd_cup_2018",
        "car_parts_with_missing": "car_parts",
    }
    ds_map = {
        "all": list(
            set(
                electricity_datasets.split()
                + m4_datasets.split()
                + solar_data.split()
                + kdd_data.split()
                + other_data.split()
            )
        ),
        "long": list(set(long_ctx_data.split())),
        "short": list(set(short_ctx_data.split())),
    }
    all_datasets = ds_map.get(args.datasets, args.datasets.split())
    metrics = [
        MSE(forecast_type="mean"),
        MSE(forecast_type=0.5),
        MAE(),
        MASE(),
        MAPE(),
        SMAPE(),
        MSIS(),
        RMSE(),
        NRMSE(),
        ND(),
        MeanWeightedSumQuantileLoss(quantile_levels=list(GIFT_EVAL_Q)),
    ]
    out_csv = Path("results/", f"{args.out_csv}.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        csv.writer(f).writerow(
            [
                "dataset_config",
                "model",
                "context_length",
                "MSE[mean]",
                "MSE[0.5]",
                "MAE[0.5]",
                "MASE[0.5]",
                "MAPE[0.5]",
                "sMAPE[0.5]",
                "MSIS",
                "RMSE[mean]",
                "NRMSE[mean]",
                "ND[0.5]",
                "mean_weighted_sum_quantile_loss",
                "domain",
                "num_variates",
            ]
        )
    planned = []
    for ds_name in sorted(all_datasets):
        for term in ["short", "medium", "long"]:
            if term in ["long", "medium"] and ds_name in no_long_medium:
                continue
            if (
                term in ["medium", "long"]
                and ds_name not in med_long_datasets.split()
                and (args.datasets not in ["long", "short"])
            ):
                continue
            if "/" in ds_name:
                ds_key = ds_name.split("/")[0].lower()
                ds_freq = ds_name.split("/")[1]
            else:
                ds_key = ds_name.lower()
                ds_freq = dataset_properties_map[pretty_names.get(ds_key, ds_key)][
                    "frequency"
                ]
            ds_key_pretty = pretty_names.get(ds_key, ds_key)
            planned.append(
                (ds_name, term, ds_key_pretty, f"{ds_key_pretty}/{ds_freq}/{term}")
            )
    plan = EvalPlan([c for *_, c in planned], scope=args.datasets, out_csv=out_csv)
    for ds_name, term, ds_key_pretty, ds_config in planned:
        try:
            td = Dataset(name=ds_name, term=term, to_univariate=False).target_dim
            dataset = Dataset(name=ds_name, term=term, to_univariate=td != 1)
        except Exception as e:
            print(f"  [SKIP] {ds_name}/{term}: {e}")
            plan.failed(ds_config, "SKIP", e)
            continue
        predictor = TimesFM25GiftPredictor(
            model=model,
            prediction_length=dataset.prediction_length,
            context_length=args.context_length,
            batch_size=args.batch_size,
            quantile_levels=GIFT_EVAL_Q,
            flip_invariance=True,
            infer_is_positive=True,
        )
        predictor.pad_to_ctx = True
        try:
            res = evaluate_model(
                predictor,
                test_data=dataset.test_data,
                metrics=metrics,
                batch_size=args.batch_size,
                axis=None,
                mask_invalid_label=True,
                allow_nan_forecast=False,
                seasonality=get_seasonality(dataset.freq),
            )
        except Exception as e:
            print(f"  [ERROR] {ds_config}: {e}")
            import traceback

            traceback.print_exc()
            plan.failed(ds_config, "ERROR", e)
            continue
        with open(out_csv, "a", newline="") as f:
            csv.writer(f).writerow(
                [
                    ds_config,
                    model_name,
                    args.context_length,
                    res["MSE[mean]"][0],
                    res["MSE[0.5]"][0],
                    res["MAE[0.5]"][0],
                    res["MASE[0.5]"][0],
                    res["MAPE[0.5]"][0],
                    res["sMAPE[0.5]"][0],
                    res["MSIS"][0],
                    res["RMSE[mean]"][0],
                    res["NRMSE[mean]"][0],
                    res["ND[0.5]"][0],
                    res["mean_weighted_sum_quantile_loss"][0],
                    dataset_properties_map[ds_key_pretty]["domain"],
                    dataset_properties_map[ds_key_pretty]["num_variates"],
                ]
            )
        plan.done(
            ds_config, res["MASE[0.5]"][0], res["mean_weighted_sum_quantile_loss"][0]
        )
        print(
            f"  [OK] {ds_config}: MASE={res['MASE[0.5]'][0]:.4f} CRPS={res['mean_weighted_sum_quantile_loss'][0]:.4f}"
        )
    if device.type == "cuda":
        print(
            f"\n[mem] peak max_allocated={torch.cuda.max_memory_allocated() / 2**30:.1f} GiB (ctx {args.context_length}, batch_size {args.batch_size})"
        )
    headline_ok = plan.finalize()
    if headline_ok:
        try:
            from pacts.benchmarks.metrics import _read_metrics

            m, c, n = _read_metrics(str(out_csv))
            if m is not None:
                print(
                    f"\n[SN-agg] geo-mean MASE={m:.4f} CRPS={(c if c else float('nan')):.4f} over {n} configs ({model_name}, ctx {args.context_length})"
                )
        except Exception as e:
            print(f"[SN-agg] skipped: {e}")
    print(f"\nDone. Results: {out_csv}")
    sys.exit(plan.exit_code)


if __name__ == "__main__":
    main()
