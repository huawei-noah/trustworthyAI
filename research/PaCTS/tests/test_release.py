"""CPU tests use tiny random backbones; no network, weights, or GPU required."""

import copy
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pacts.backbones.chronos2.adapter import Chronos2PromptCFG, PromptedChronos2Module
from pacts.backbones.patchtst_r1.adapter import (
    PatchTSTFMPromptCFG,
    PromptedPatchTSTFM,
)
from pacts.backbones.timesfm25.adapter import PromptedTimesFM25, TimesFM25PromptCFG


def tiny_chronos():
    from chronos.chronos2.config import Chronos2CoreConfig
    from chronos.chronos2.model import Chronos2Model

    return Chronos2Model(
        Chronos2CoreConfig(
            d_model=32,
            d_kv=8,
            d_ff=64,
            num_layers=2,
            num_heads=4,
            dropout_rate=0.0,
            chronos_config=dict(
                context_length=128,
                input_patch_size=16,
                input_patch_stride=16,
                output_patch_size=16,
                quantiles=[i / 10 for i in range(1, 10)],
                use_reg_token=True,
            ),
        )
    )


def tiny_r1():
    from pacts.backbones.patchtst_r1.models.PatchTSTFM import (
        PatchTSTFM,
        PatchTSTFMConfig,
    )

    return PatchTSTFM(
        PatchTSTFMConfig(
            context_length=256,
            patch_size=16,
            num_layers=2,
            d_model=32,
            head_dim=8,
            num_quantiles=9,
            dropout=0.0,
        )
    )


def tiny_timesfm():
    from dataclasses import replace

    from timesfm.timesfm_2p5.timesfm_2p5_torch import (
        TimesFM_2p5_200M_torch_module as Base,
    )

    c = Base.config
    small = replace(
        c,
        tokenizer=replace(c.tokenizer, hidden_dims=32, output_dims=32),
        stacked_transformers=replace(
            c.stacked_transformers,
            num_layers=2,
            transformer=replace(
                c.stacked_transformers.transformer,
                model_dims=32,
                hidden_dims=64,
                num_heads=4,
            ),
        ),
        output_projection_point=replace(
            c.output_projection_point, input_dims=32, hidden_dims=32
        ),
        output_projection_quantiles=replace(
            c.output_projection_quantiles, input_dims=32, hidden_dims=32
        ),
    )

    class Tiny(Base):
        config = small

    return Tiny()


def models():
    common = dict(
        prompt_len=10,
        context_aware=True,
        segmented=True,
        context_length=128,
        prediction_length=16,
        ctx_rank=4,
        ctx_hidden=32,
        seg_mode="adaptive_horizon",
        max_segments=4,
        min_seg_len=16,
        season_period=16,
    )
    yield (
        "chronos2",
        PromptedChronos2Module(
            tiny_chronos(), Chronos2PromptCFG(**common, masked_mean_loss=True)
        ),
    )
    yield (
        "patchtst_r1",
        PromptedPatchTSTFM(
            tiny_r1(),
            PatchTSTFMPromptCFG(
                **common, norm_mode="revin_official", min_forecast_span=128
            ),
        ),
    )
    yield (
        "timesfm25",
        PromptedTimesFM25(
            tiny_timesfm(), TimesFM25PromptCFG(**common, point_loss_weight=0.0)
        ),
    )


class ReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_forward_backward_and_state(self):
        torch.manual_seed(9)
        for name, m in models():
            with self.subTest(backbone=name):
                m.freeze_base()
                m.eval()
                x = torch.randn(3, 128)
                x[0, :96] = float("nan")
                x[1, :32] = float("nan")
                x[2, :] = 2.0
                mask = torch.isfinite(x).float()
                target = torch.randn(3, 16)
                target_mask = torch.ones_like(target)
                target_mask[0, 8:] = 0
                out = m(
                    context=x,
                    context_mask=mask,
                    future_target=target,
                    future_target_mask=target_mask,
                )
                self.assertTrue(torch.isfinite(out["quantile_preds"]).all())
                self.assertTrue(torch.isfinite(out["loss"]))
                out["loss"].backward()
                trainable = [p for p in m.parameters() if p.requires_grad]
                self.assertTrue(trainable)
                self.assertTrue(
                    all(
                        p.grad is not None and torch.isfinite(p.grad).all()
                        for p in trainable
                    )
                )
                self.assertTrue(
                    all(p.grad is None for p in m.parameters() if not p.requires_grad)
                )
                state = m.state_dict()
                clone = copy.deepcopy(m)
                clone.load_state_dict(state)
                after = clone(context=x, context_mask=mask)["quantile_preds"]
                torch.testing.assert_close(
                    after, out["quantile_preds"].detach(), rtol=0, atol=0
                )

    def test_recipes_and_commands(self):
        from argparse import Namespace
        from unittest.mock import patch

        import run
        from pacts.defaults import CONFIGS, training_args

        self.assertEqual(len(CONFIGS), 7)
        for config in CONFIGS:
            backbone, length = config.rsplit("_", 1)
            for action in ("train", "evaluate", "evaluate-time"):
                for mv in (False, True):
                    ns = Namespace(
                        config=config,
                        action=action,
                        multivariate=mv,
                        time_repo="/tmp/time",
                        time_data="/tmp/data",
                        seed=2,
                        output_dir="/tmp/runs",
                        gpu="0",
                        r1_checkpoint="/tmp/r1",
                        gift_eval_repo="/tmp/gift",
                        dataset_properties="/tmp/properties.json",
                        datasets="all",
                        ckpt=None,
                    )
                    if mv and (backbone != "chronos2" or action == "train"):
                        with self.assertRaises(ValueError):
                            run.command(ns)
                        continue
                    cmd, env = run.command(ns)
                    self.assertTrue(
                        (ROOT / (cmd[2].replace(".", "/") + ".py")).is_file()
                    )
                    self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "0")
                    self.assertEqual(cmd[cmd.index("--context_length") + 1], length)
                    if action == "train":
                        with patch.object(sys, "argv", cmd[2:]):
                            args = training_args(backbone)
                        self.assertEqual(args.run_name, config + "_seed2")
                        self.assertEqual(len(args.datasets), 48)
                        self.assertEqual(args.batch_size * args.grad_accum_steps, 48)
                        self.assertEqual(args.epochs, 100)
                        self.assertEqual(
                            args.stop_epoch, 25 if backbone == "patchtst_r1" else 12
                        )
                        self.assertEqual(
                            (args.prompt_len, args.ctx_rank, args.ctx_hidden),
                            (10, 4, 32),
                        )
                    else:
                        self.assertTrue(
                            cmd[cmd.index("--ckpt") + 1].endswith(
                                config + "_seed2/checkpoint_best.pt"
                            )
                        )
                        self.assertEqual("--multivariate" in cmd, mv)

    def test_train_and_reload(self):
        """One optimizer step and validation with synthetic batches and tiny backbones."""
        import contextlib
        import importlib
        import io
        import tempfile
        from types import SimpleNamespace
        from unittest.mock import patch

        from pacts.defaults import RECIPES

        torch.manual_seed(9)
        batch = dict(
            past_target=torch.randn(2, 128, 1),
            past_observed_target=torch.ones(2, 128, 1),
            past_is_pad=torch.zeros(2, 128, dtype=torch.bool),
            future_target=torch.randn(2, 96, 1),
            future_observed_target=torch.ones(2, 96, 1),
        )
        for name, factory in [
            ("chronos2", tiny_chronos),
            ("timesfm25", tiny_timesfm),
            ("patchtst_r1", tiny_r1),
        ]:
            with self.subTest(backbone=name), contextlib.ExitStack() as stack:
                train = importlib.import_module(f"pacts.backbones.{name}.train")
                evaluate = importlib.import_module(f"pacts.backbones.{name}.evaluate")
                base = factory()
                if name == "chronos2":
                    stack.enter_context(
                        patch(
                            "chronos.BaseChronosPipeline.from_pretrained",
                            return_value=SimpleNamespace(model=base),
                        )
                    )
                else:
                    loader, result = (
                        ("load_timesfm25_backbone", (base, None))
                        if name == "timesfm25"
                        else ("load_patchtstfm_backbone", (base, base.config, 0))
                    )
                    for mod in (train, evaluate):
                        stack.enter_context(
                            patch.object(mod, loader, return_value=result)
                        )
                contexts = RECIPES["models"][name]["contexts"]
                stack.enter_context(
                    patch.dict(contexts, {"128": {**contexts["4096"], "stop_epoch": 1}})
                )
                stack.enter_context(
                    patch.object(
                        train,
                        "make_pretrain_loader_dataset",
                        return_value=(None, [batch, batch]),
                    )
                )
                root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
                argv = [
                    "train",
                    "--context_length",
                    "128",
                    "--output_dir",
                    str(root),
                    "--device",
                    "cpu",
                    "--prompt-len",
                    "6",
                    "--ctx-rank",
                    "3",
                    "--max-segments",
                    "8",
                ]
                if name == "patchtst_r1":
                    argv += ["--pretrain_ckpt", "tiny"]
                stack.enter_context(patch.object(sys, "argv", argv))
                stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
                train.main()
                path = root / (name + "_128_seed0") / "checkpoint_best.pt"
                self.assertEqual(list(root.rglob("*.pt")), [path])
                args = SimpleNamespace(
                    ckpt=path,
                    model_id="tiny",
                    context_length=128,
                    pretrain_ckpt="tiny",
                )
                model, cfg, _ = evaluate.build_model(args, torch.device("cpu"))
                self.assertEqual(
                    (cfg.prompt_len, cfg.ctx_rank, cfg.max_segments), (6, 3, 8)
                )
                self.assertEqual(
                    len(model.trainable_parameters()),
                    len([p for p in model.parameters() if p.requires_grad]),
                )
                saved = torch.load(path, weights_only=True)["model_state_dict"]
                self.assertIn("prompt_anchor", saved)
                self.assertFalse(
                    any(k.startswith(("base.", "backbone.")) for k in saved)
                )
                for key, tensor in saved.items():
                    torch.testing.assert_close(
                        model.state_dict()[key], tensor, rtol=0, atol=0
                    )


if __name__ == "__main__":
    unittest.main()
