import argparse
import csv
import json
import math
import sys
from pathlib import Path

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
from gluonts.model import evaluate_model
from gluonts.model.forecast import QuantileForecast
from gluonts.time_feature import get_seasonality

from pacts.benchmarks.eval_integrity import EvalPlan

GIFT_EVAL_Q = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


class PromptedChronos2Predictor:
    def __init__(
        self,
        model,
        prediction_length,
        context_length,
        batch_size=256,
        quantile_levels=GIFT_EVAL_Q,
        n_stats=10,
        multivariate=False,
        cross_learning=False,
        window_major=False,
        pad_to_ctx=False,
        min_forecast_span=0,
        expected_windows=None,
    ):
        if min_forecast_span < 0:
            raise ValueError("min_forecast_span must be nonnegative")
        self.min_forecast_span = min_forecast_span
        self.expected_windows = expected_windows
        self.model = model
        self.pad_to_ctx = bool(pad_to_ctx)
        self.prediction_length = prediction_length
        self.context_length = context_length
        self.batch_size = batch_size
        self.quantile_levels = quantile_levels
        self.output_patch_size = model.chronos_config.output_patch_size
        self.model_quantiles = model.base.quantiles.cpu().numpy()
        self.n_stats = n_stats
        if cross_learning and not (window_major and multivariate):
            raise ValueError(
                "Cross-learning requires window-major multivariate evaluation"
            )
        self.multivariate = multivariate
        self.cross_learning = bool(cross_learning)
        self.window_major = bool(window_major)

    def _qidx(self):
        return [
            int(np.argmin(np.abs(self.model_quantiles - q)))
            for q in self.quantile_levels
        ]

    def _visible_ctx(self, t):
        t = np.asarray(t, dtype=np.float64).ravel()
        if len(t) > self.context_length:
            t = t[-self.context_length :]
        return t

    def _entry_rows(self, entry):
        t = np.asarray(entry["target"], dtype=np.float32)
        if self.multivariate:
            t = np.atleast_2d(t)
        else:
            t = t.reshape(1, -1)
        return t

    @torch.no_grad()
    def predict(self, test_data_input):
        device = self.model.device
        q_indices = self._qidx()
        bs = self.batch_size
        if not isinstance(test_data_input, (list, tuple)):
            test_data_input = list(test_data_input)
        n_expected = len(test_data_input)

        def _index_batches(bs_):
            idx = list(range(n_expected))
            if not self.window_major:
                return [idx[i : i + bs_] for i in range(0, n_expected, bs_)]
            ids = [e.get("item_id", None) for e in test_data_input]
            n_w = 0
            for x in ids:
                if x is None or x != ids[0]:
                    break
                n_w += 1
            ok = (
                n_w > 0
                and n_expected % n_w == 0
                and all(
                    (
                        ids[i] is not None and ids[i] == ids[i - i % n_w]
                        for i in range(n_expected)
                    )
                )
            )
            if self.expected_windows is not None and n_w != self.expected_windows:
                raise ValueError("Window count differs from the benchmark split")
            if not ok or len(set(ids[::n_w])) != n_expected // n_w:
                raise ValueError("Cannot verify item-major windows for cross-learning")
            groups = [idx[k::n_w] for k in range(n_w)]
            out = []
            for g in groups:
                out.extend((g[i : i + bs_] for i in range(0, len(g), bs_)))
            self._n_windows_seen = n_w
            return out

        while True:
            try:
                all_forecasts = []
                for idx_batch in _index_batches(bs):
                    batch = [test_data_input[i] for i in idx_batch]
                    keep = max(self.context_length, 0)
                    longs, gids, n_targets = ([], [], [])
                    for e_i, entry in enumerate(batch):
                        rows = self._entry_rows(entry)
                        if rows.shape[-1] > keep:
                            rows = rows[:, -keep:]
                        for r in rows:
                            longs.append(r)
                            gids.append(e_i)
                        n_targets.append(len(rows))
                    targets = [
                        t[-self.context_length :] if len(t) > self.context_length else t
                        for t in longs
                    ]
                    max_len = max((len(t) for t in targets))
                    if self.pad_to_ctx:
                        max_len = max(max_len, int(self.context_length))
                    R = len(targets)
                    context = np.full((R, max_len), np.nan, dtype=np.float32)
                    for i, t in enumerate(targets):
                        context[i, -len(t) :] = t
                    context_t = torch.tensor(context, device=device)
                    context_mask = torch.isnan(context_t).logical_not().float()
                    num_output_patches = math.ceil(
                        max(self.prediction_length, self.min_forecast_span)
                        / self.output_patch_size
                    )
                    tids = None
                    group_ids = torch.tensor(gids, dtype=torch.long, device=device)
                    if self.cross_learning:
                        group_ids = torch.zeros_like(group_ids)
                    out = self.model(
                        context=context_t,
                        context_mask=context_mask,
                        num_output_patches=num_output_patches,
                        task_ids=tids,
                        group_ids=group_ids,
                    )
                    qp = out["quantile_preds"].float().cpu().numpy()
                    qp = qp[:, q_indices, : self.prediction_length]
                    r0 = 0
                    for e_i, entry in enumerate(batch):
                        V = n_targets[e_i]
                        seg = qp[r0 : r0 + V]
                        r0 += V
                        if self.multivariate and np.ndim(entry["target"]) > 1:
                            arr = np.transpose(seg, (1, 2, 0))
                        else:
                            arr = seg[0]
                        all_forecasts.append(
                            (
                                idx_batch[e_i],
                                QuantileForecast(
                                    item_id=entry.get("item_id", None),
                                    forecast_arrays=arr,
                                    start_date=entry["start"]
                                    + np.shape(entry["target"])[-1],
                                    forecast_keys=list(map(str, self.quantile_levels)),
                                ),
                            )
                        )
                all_forecasts = [
                    f for _, f in sorted(all_forecasts, key=lambda t: t[0])
                ]
                break
            except torch.cuda.OutOfMemoryError:
                if self.cross_learning or bs <= 1:
                    raise
                print(f"[OOM] batch_size {bs} -> {bs // 2}")
                bs = max(1, bs // 2)
                torch.cuda.empty_cache()
        if len(all_forecasts) != n_expected:
            raise RuntimeError(
                f"forecast 条数不符:得到 {len(all_forecasts)},期望 {n_expected}"
            )
        return all_forecasts


def build_model(args, device):
    from chronos import BaseChronosPipeline

    from pacts.backbones.chronos2.adapter import (
        Chronos2PromptCFG,
        PromptedChronos2Module,
    )

    pipeline = BaseChronosPipeline.from_pretrained(
        args.model_id, device_map=str(device), torch_dtype=torch.float32
    )
    base_model = pipeline.model
    from pacts.checkpoint import load_prompt

    ckpt, cfg = load_prompt(
        args.ckpt, "chronos2", args.context_length, Chronos2PromptCFG
    )
    model = PromptedChronos2Module(base_model, cfg).to(device)
    model.freeze_base()
    missing, unexpected = model.load_state_dict(ckpt["model_state_dict"], strict=False)
    missing_prompt = [k for k in missing if not k.startswith("base.")]
    if missing_prompt:
        raise RuntimeError(f"Missing prompt checkpoint tensors: {missing_prompt}")
    print(f"Loaded: epoch={ckpt.get('epoch')}, val_loss={ckpt.get('val_loss', 'N/A')}")
    if unexpected:
        raise RuntimeError(
            f"Prompt checkpoint has keys the model did not build (trained params would be dropped): {unexpected}. 评测端 cfg 没从 ckpt 复原对应旋钮 —— 先修 build_model,别硬评。"
        )
    model.eval()
    return (model, cfg, "chronos2_pacts")


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--model_id", type=str, default="amazon/chronos-2")
    p.add_argument("--gift_eval_repo", type=str, required=True)
    p.add_argument("--dataset_properties", type=str, required=True)
    p.add_argument("--context_length", type=int, default=4096)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--datasets", type=str, default="all")
    p.add_argument("--out_csv", type=str, default="chronos2_pacts")
    p.add_argument("--multivariate", action="store_true")
    args = p.parse_args()
    args.min_forecast_span = 128 if args.multivariate else 0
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
    if args.multivariate:
        model_name += "_xl_wm"
    model_name += f"_f{args.min_forecast_span}"
    print(f"[PaCTS] {model_name} context={args.context_length}")
    with torch.no_grad():
        dummy = torch.randn(2, 512, device=device)
        out = model(
            context=dummy, context_mask=torch.ones_like(dummy), num_output_patches=1
        )
        assert out["quantile_preds"].dim() == 3, (
            f"smoke shape {out['quantile_preds'].shape}"
        )
    print("[smoke] dummy predict OK")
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
    plan = EvalPlan(
        [c for *_, c in planned],
        scope=args.datasets,
        out_csv=out_csv,
        run_label=args.out_csv,
    )
    for ds_name, term, ds_key_pretty, ds_config in planned:
        try:
            td = Dataset(name=ds_name, term=term, to_univariate=False).target_dim
            dataset = Dataset(
                name=ds_name, term=term, to_univariate=td != 1 and not args.multivariate
            )
        except Exception as e:
            print(f"  [SKIP] {ds_name}/{term}: {e}")
            plan.failed(ds_config, "SKIP", e)
            continue
        ds_bs = 100 if args.multivariate else args.batch_size
        predictor = PromptedChronos2Predictor(
            model=model,
            prediction_length=dataset.prediction_length,
            context_length=args.context_length,
            batch_size=ds_bs,
            quantile_levels=GIFT_EVAL_Q,
            n_stats=cfg.n_stats,
            multivariate=args.multivariate,
            cross_learning=args.multivariate,
            window_major=args.multivariate,
            pad_to_ctx=True,
            min_forecast_span=args.min_forecast_span,
            expected_windows=getattr(dataset, "windows", None),
        )
        try:
            res = evaluate_model(
                predictor,
                test_data=dataset.test_data,
                metrics=metrics,
                batch_size=ds_bs,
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
