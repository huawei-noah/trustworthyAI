import json
import math
import random
from pathlib import Path

import numpy as np
import torch

from pacts.backbones.chronos2.adapter import Chronos2PromptCFG, PromptedChronos2Module
from pacts.data import TaskSpec, make_pretrain_loader_dataset
from pacts.defaults import training_args


def batch_to_chronos2(batch, device):
    context = batch["past_target"].squeeze(-1).to(device)
    obs = batch["past_observed_target"].squeeze(-1).float().to(device)
    context_mask = obs * (~batch["past_is_pad"].to(device)).float()
    future = batch["future_target"].squeeze(-1).to(device)
    future_obs = batch["future_observed_target"].squeeze(-1).float().to(device)
    context = torch.where(
        context_mask > 0, context, torch.tensor(float("nan"), device=device)
    )
    future = torch.nan_to_num(future, nan=0.0)
    return context, context_mask, future, future_obs


def main():
    args = training_args("chronos2")
    device = torch.device(
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else args.device
        if args.device != "auto"
        else "cpu"
    )
    torch_dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[
        args.torch_dtype
    ]
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    out_dir = Path(args.output_dir) / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    task_specs = [
        TaskSpec(
            name=n,
            series_fraction=None,
            max_series=args.max_series_per_task,
            storage_env_var="GIFT_EVAL",
        )
        for n in args.datasets
    ]
    print("Building data loaders...")
    train_ds, train_loader = make_pretrain_loader_dataset(
        tasks=task_specs,
        context_length=args.context_length,
        prediction_length=args.prediction_length,
        split="train",
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        temperature_alpha=args.temperature_alpha,
        epoch_size=args.epoch_size,
        use_sampler=True,
        allow_padding=True,
        num_instances_per_series=args.num_instances_per_series,
        val_fraction=args.val_fraction,
        seed=args.seed,
        storage_env_var=args.storage_env_var,
        min_future=args.min_future,
        horizon_mask_tasks=args.horizon_mask_tasks,
    )
    _, val_loader = make_pretrain_loader_dataset(
        tasks=task_specs,
        context_length=args.context_length,
        prediction_length=args.prediction_length,
        split="val",
        batch_size=args.val_batch_size or args.batch_size,
        num_workers=args.num_workers,
        temperature_alpha=args.temperature_alpha,
        epoch_size=None,
        use_sampler=False,
        allow_padding=True,
        num_instances_per_series=4,
        val_fraction=args.val_fraction,
        seed=args.seed,
        storage_env_var=args.storage_env_var,
        min_future=(
            args.val_min_future if args.val_min_future is not None else args.min_future
        ),
        horizon_mask_tasks=args.horizon_mask_tasks,
    )
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    print(f"Loading Chronos-2 from {args.model_id}...")
    from chronos import BaseChronosPipeline

    pipeline = BaseChronosPipeline.from_pretrained(
        args.model_id, device_map=str(device), torch_dtype=torch_dtype
    )
    base_model = pipeline.model
    cfg = Chronos2PromptCFG(
        prompt_len=args.prompt_len,
        prompt_init_mode=args.prompt_init_mode,
        prompt_gate_init=args.prompt_gate_init,
        context_aware=args.context_aware,
        n_stats=args.n_stats,
        ctx_rank=args.ctx_rank,
        ctx_hidden=args.ctx_hidden,
        ctx_mlp_layers=args.ctx_mlp_layers,
        ctx_gate_init=args.ctx_gate_init,
        segmented=args.segmented,
        max_segments=args.max_segments,
        seg_attn_dim=args.seg_attn_dim,
        seg_attn_heads=args.seg_attn_heads,
        query_from_base=True,
        seg_mode=args.seg_mode,
        min_seg_len=args.min_seg_len,
        seg_relative_pos=True,
        prediction_length=args.prediction_length,
        season_period=args.season_period,
        context_length=args.context_length,
        masked_mean_loss=args.masked_mean_loss,
    )
    model = PromptedChronos2Module(base_model, cfg).to(device)
    model.freeze_base()
    model.initialize_anchor_from_data(train_loader, device, num_batches=10)
    output_patch_size = model.chronos_config.output_patch_size
    num_output_patches = math.ceil(args.prediction_length / output_patch_size)
    summary = model.param_summary()
    print(
        f"\n{'============================================================'}\nChronos-2 Prompt Tuning (segmented):"
    )
    print(
        f"  segmented={cfg.segmented}, S={cfg.max_segments}, q_from_base={cfg.query_from_base}"
    )
    for k, v in summary.items():
        print(f"  {k}: {v:,}" if isinstance(v, int) else f"  {k}: {v}")
    print(f"{'============================================================'}\n")
    prompt_params = model.trainable_parameters()
    optimizer = torch.optim.AdamW(
        prompt_params, lr=args.lr, weight_decay=args.weight_decay
    )
    _tmax = args.epochs
    _eta_min = args.lr * 0.01
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=_tmax, eta_min=_eta_min
    )
    _stop = args.stop_epoch if getattr(args, "stop_epoch", None) else args.epochs
    _lr_end = (
        _eta_min
        + (args.lr - _eta_min) * (1 + math.cos(math.pi * min(_stop, _tmax) / _tmax)) / 2
    )
    print(
        f"[lr-plan] AdamW lr={args.lr:g}  cosine T_max={_tmax}  eta_min={_eta_min:g}  → 训练在 epoch {_stop} 停止时 lr≈{_lr_end:.3g} ({('真退火' if _tmax <= _stop * 1.5 else '⚠️ 准常数 lr(T_max 远大于 stop)')})"
    )
    config_dict = {**vars(args), **vars(cfg), "backbone": "chronos2"}
    config_dict["num_output_patches"] = num_output_patches
    config_dict["output_patch_size"] = output_patch_size
    with open(out_dir / "config.json", "w") as f:
        json.dump(config_dict, f, indent=2, default=str)
    best = float("inf")
    patience = gstep = 0

    def _save(path, ep, vl):
        torch.save(
            {
                "model_state_dict": {
                    k: v.cpu()
                    for k, v in model.state_dict().items()
                    if any((pp.data_ptr() == v.data_ptr() for pp in prompt_params))
                    or "anchor" in k
                },
                "epoch": ep,
                "val_loss": vl,
                "config": config_dict,
            },
            path,
        )

    for epoch in range(1, args.epochs + 1):
        model.base.eval()
        tot, nb, wtot = (0.0, 0, 0.0)
        optimizer.zero_grad()
        for batch in train_loader:
            if not batch:
                continue
            ctx, cmask, ft, fo = batch_to_chronos2(batch, device)
            out = model(
                context=ctx,
                context_mask=cmask,
                num_output_patches=num_output_patches,
                future_target=ft,
                future_target_mask=fo,
            )
            loss = out["loss"]
            if loss is None:
                continue
            loss = loss / args.grad_accum_steps
            loss.backward()
            tot += loss.item() * args.grad_accum_steps
            wtot += 1.0
            nb += 1
            if nb % args.grad_accum_steps == 0:
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(prompt_params, args.grad_clip)
                optimizer.step()
                optimizer.zero_grad()
            gstep += 1
        avg_train = tot / max(wtot, 1e-08)
        vl, vb = (0.0, 0)
        with torch.no_grad():
            for batch in val_loader:
                if not batch:
                    continue
                ctx, cmask, ft, fo = batch_to_chronos2(batch, device)
                out = model(
                    context=ctx,
                    context_mask=cmask,
                    num_output_patches=num_output_patches,
                    future_target=ft,
                    future_target_mask=fo,
                )
                if out["loss"] is not None:
                    vw = 1.0
                    vl += out["loss"].item() * vw
                    vb += vw
        val_empty = vb == 0
        avg_val = vl / vb if vb > 0 else float("nan")
        info = out.get("info", {})
        gate_str = f"pg={info.get('prompt_gate', 0):.4f}"
        if cfg.context_aware:
            gate_str += f" cg={info.get('ctx_gate', 0):.4f}"
        lr_now = scheduler.get_last_lr()[0]
        print(
            f"[Epoch {epoch:3d}/{args.epochs}] train={avg_train:.5f} val={avg_val:.5f} lr={lr_now:.6f} {gate_str}"
        )
        if val_empty:
            print(
                "  [WARN] validation produced 0 batches this epoch (series too short for min_past/min_future?); skipping best/patience update"
            )
        scheduler.step()
        is_best = not val_empty and avg_val < best
        if val_empty:
            if epoch >= args.stop_epoch:
                break
            continue
        if is_best:
            best = avg_val
            patience = 0
            _save(out_dir / "checkpoint_best.pt", epoch, avg_val)
            print(f"  → Saved best (val={avg_val:.5f})")
        else:
            patience += 1
            if patience >= args.patience:
                print(f"  Early stopping at epoch {epoch}")
                break
        if epoch >= args.stop_epoch:
            break
    if not math.isfinite(best):
        raise RuntimeError("Training finished without a finite validation checkpoint")
    print(f"Best validation loss: {best:.5f}")


if __name__ == "__main__":
    main()
