"""Run a recorded PaCTS recipe or evaluate its validation-selected checkpoint."""

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

from pacts.defaults import CONFIGS, TUNABLE, add_training_options

ROOT = Path(__file__).resolve().parent


def command(args):
    backbone, context = args.config.rsplit("_", 1)
    run_name = f"{args.config}_seed{args.seed}"
    overrides = {k: vars(args)[k] for k in TUNABLE if k in vars(args)}
    if overrides and args.action != "train":
        raise ValueError("Hyperparameter overrides apply only to training")
    if args.multivariate and (args.action == "train" or backbone != "chronos2"):
        raise ValueError("--multivariate applies only to Chronos-2 evaluation")
    if args.action == "train" and (args.ckpt or args.datasets != "all"):
        raise ValueError("--ckpt and --datasets apply only to evaluation")
    span = 128 if args.multivariate else 0
    label = run_name + "_prompt"
    if args.multivariate:
        label += "_mv"
    if backbone == "chronos2":
        label += f"_f{span}"
    out = Path(args.output_dir).expanduser().resolve()
    if overrides and args.output_dir == "runs":
        out = out / "custom"
    env = dict(os.environ, GEP_STRICT_TEST_CUT="1")
    env["CUDA_VISIBLE_DEVICES"] = args.gpu
    env["PYTHONUNBUFFERED"] = "1"
    if args.action == "train":
        cmd = [
            sys.executable,
            "-m",
            f"pacts.backbones.{backbone}.train",
            "--context_length",
            context,
            "--seed",
            str(args.seed),
            "--output_dir",
            str(out),
            "--device",
            "cuda",
        ]
        for key, value in overrides.items():
            cmd.extend(["--" + key.replace("_", "-"), str(value)])
    elif args.action == "evaluate-time":
        if not args.time_repo or not args.time_data:
            raise ValueError("TIME requires --time-repo and --time-data")
        cmd = [
            sys.executable,
            "-m",
            "pacts.benchmarks.evaluate_time",
            "--backbone",
            backbone,
            "--context_length",
            context,
            "--device",
            "cuda",
            "--time_repo",
            str(Path(args.time_repo).resolve()),
            "--time_data",
            str(Path(args.time_data).resolve()),
            "--datasets",
            args.datasets,
            "--output_dir",
            str(out / (label + "_time")),
        ]
    else:
        if not args.gift_eval_repo or not args.dataset_properties:
            raise ValueError(
                "Evaluation requires --gift-eval-repo and --dataset-properties"
            )
        cmd = [
            sys.executable,
            "-m",
            f"pacts.backbones.{backbone}.evaluate",
            "--context_length",
            context,
            "--device",
            "cuda",
            "--gift_eval_repo",
            str(Path(args.gift_eval_repo).resolve()),
            "--dataset_properties",
            str(Path(args.dataset_properties).resolve()),
            "--datasets",
            args.datasets,
            "--out_csv",
            str(out / label),
        ]
    if args.action != "train":
        ckpt = (
            Path(args.ckpt).resolve()
            if args.ckpt
            else out / run_name / "checkpoint_best.pt"
        )
        cmd += ["--ckpt", str(ckpt)]
        if args.multivariate:
            cmd += ["--multivariate"]
    if backbone == "patchtst_r1":
        if not args.r1_checkpoint:
            raise ValueError(
                "r1 requires --r1-checkpoint pointing to its official HF snapshot"
            )
        cmd += [
            "--pretrain_ckpt",
            str(Path(args.r1_checkpoint).resolve()),
        ]
    return (cmd, env)


def main():
    if sys.argv[1:2] == ["summarize-time"]:
        from pacts.benchmarks.summarize_time import main as summarize

        summarize(sys.argv[2:])
        return
    p = argparse.ArgumentParser(
        allow_abbrev=False,
        description=__doc__,
        epilog="Aggregate TIME scores with python run.py summarize-time --help",
    )
    p.add_argument("action", choices=["train", "evaluate", "evaluate-time"])
    p.add_argument("config", choices=CONFIGS)
    p.add_argument("--gpu", default="0", help="One explicit CUDA device, e.g. 0")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output-dir", default="runs")
    p.add_argument("--r1-checkpoint", default=os.environ.get("R1_CHECKPOINT"))
    p.add_argument("--time-repo", default=os.environ.get("TIME_REPO"))
    p.add_argument("--time-data", default=os.environ.get("TIME_DATASET"))
    p.add_argument("--gift-eval-repo", default=os.environ.get("GIFT_EVAL_REPO"))
    p.add_argument(
        "--dataset-properties", default=os.environ.get("GIFT_DATASET_PROPERTIES")
    )
    p.add_argument("--datasets", default="all")
    p.add_argument(
        "--multivariate", action="store_true", help="Chronos-2 inference only"
    )
    p.add_argument("--ckpt")
    p.add_argument("--dry-run", action="store_true")
    add_training_options(p)
    args = p.parse_args()
    if not args.gpu.isdigit():
        p.error("--gpu must identify exactly one CUDA device")
    try:
        cmd, env = command(args)
    except ValueError as error:
        p.error(str(error))
    print(
        "CUDA_VISIBLE_DEVICES="
        + args.gpu
        + " GEP_STRICT_TEST_CUT=1 "
        + shlex.join(cmd),
        flush=True,
    )
    if not args.dry_run:
        if args.action != "evaluate-time" and not os.environ.get("GIFT_EVAL"):
            p.error("Set GIFT_EVAL to the downloaded GIFT-Eval data root")
        raise SystemExit(subprocess.call(cmd, cwd=ROOT, env=env))


if __name__ == "__main__":
    main()
