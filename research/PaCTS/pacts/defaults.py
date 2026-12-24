"""One training recipe per backbone and paper context."""

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECIPES = json.loads((ROOT / "configs/defaults.json").read_text())
CONFIGS = sorted(
    f"{backbone}_{length}"
    for backbone, model in RECIPES["models"].items()
    for length in model["contexts"]
)


TUNABLE = {
    "lr": float,
    "weight_decay": float,
    "batch_size": int,
    "grad_accum_steps": int,
    "stop_epoch": int,
    "prompt_len": int,
    "ctx_rank": int,
    "ctx_hidden": int,
    "max_segments": int,
    "min_seg_len": int,
    "prompt_gate_init": float,
    "ctx_gate_init": float,
    "temperature_alpha": float,
}


def add_training_options(parser):
    group = parser.add_argument_group("Optional training overrides")
    for name, kind in TUNABLE.items():
        group.add_argument(
            "--" + name.replace("_", "-"), type=kind, default=argparse.SUPPRESS
        )


def training_args(backbone):
    model = RECIPES["models"][backbone]
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument(
        "--context_length",
        type=int,
        required=True,
        choices=[int(c) for c in model["contexts"]],
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output_dir", default="runs")
    parser.add_argument("--device", default="cuda")
    if backbone == "patchtst_r1":
        parser.add_argument("--pretrain_ckpt", required=True)
    add_training_options(parser)
    args = parser.parse_args()
    settings = {
        **RECIPES["common"],
        **model["defaults"],
        **model["contexts"][str(args.context_length)],
    }
    args.run_name = f"{backbone}_{args.context_length}_seed{args.seed}"
    values = {**settings, **vars(args)}
    for key in TUNABLE:
        if not math.isfinite(values[key]):
            parser.error(f"{key} must be finite")
        if key.endswith("_init"):
            continue
        if values[key] < 0 or (
            values[key] == 0 and key not in {"weight_decay", "temperature_alpha"}
        ):
            parser.error(f"Invalid value for {key}")
    if values["stop_epoch"] > values["epochs"]:
        parser.error("stop_epoch exceeds the scheduler length")
    return argparse.Namespace(**values)
