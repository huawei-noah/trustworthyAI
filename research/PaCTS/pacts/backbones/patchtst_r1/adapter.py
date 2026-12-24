"""Official r1 adapter with RevIN, forecast masking and data-position-preserving prompts."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn

from pacts.prompt import (
    ContextPromptGenerator,
    SegmentedStatsExtractor,
    SegmentRefiner,
    StatsExtractor,
)


def _clean_state_dict(state):
    cleaned = {}
    for k, v in state.items():
        while k.startswith("module.") or k.startswith("_orig_mod."):
            if k.startswith("module."):
                k = k[len("module.") :]
            if k.startswith("_orig_mod."):
                k = k[len("_orig_mod.") :]
        cleaned[k] = v
    return cleaned


_HF_CFG_MAP = {
    "context_length": "context_length",
    "d_patch": "patch_size",
    "n_layer": "num_layers",
    "d_model": "d_model",
    "num_quantile": "num_quantiles",
    "pretrain_mask_ratio": "mask_ratio",
    "pretrain_mask_cont": "cpm_blocks",
}


def _is_hf_snapshot(path: Path) -> bool:
    return (
        path.is_dir()
        and (path / "config.json").exists()
        and (path / "model.safetensors").exists()
    )


def _load_official_r1(path: Path, PatchTSTFM, PatchTSTFMConfig):
    import json

    try:
        from safetensors.torch import load_file
    except ImportError as e:
        raise ImportError(
            "safetensors is required to load an HF snapshot (pip install safetensors in this venv)"
        ) from e
    hf = json.load(open(path / "config.json"))
    kw = {v: hf[k] for k, v in _HF_CFG_MAP.items() if k in hf}
    if "n_head" in hf:
        kw["head_dim"] = int(hf["d_model"]) // int(hf["n_head"])
    cfg = PatchTSTFMConfig(**kw)
    model = PatchTSTFM(cfg)
    state = load_file(str(path / "model.safetensors"))
    w = state.get("backbone.blocks.0.mlp.layers.0.weight")
    if w is not None and w.shape[0] != int(cfg.mlp_ratio * cfg.d_model):
        raise RuntimeError(
            f"mlp hidden {w.shape[0]} != mlp_ratio*d_model {cfg.mlp_ratio}*{cfg.d_model}; fix mlp_ratio"
        )
    missing, unexpected = model.load_state_dict(_clean_state_dict(state), strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"HF snapshot key mismatch.\n  Missing: {missing}\n  Unexpected: {unexpected}"
        )
    n_t = len(state)
    del state
    print(
        f"[r1] loaded official PatchTST-FM from {path} ({n_t} tensors, L={cfg.num_layers} d={cfg.d_model} p={cfg.patch_size} K={cfg.num_quantiles} T={cfg.context_length})"
    )
    return (model, cfg, -1)


def load_patchtstfm_backbone(ckpt: str, device):
    from pacts.backbones.patchtst_r1.models.PatchTSTFM import (
        PatchTSTFM,
        PatchTSTFMConfig,
    )

    path = Path(ckpt).expanduser().resolve()
    if not _is_hf_snapshot(path):
        raise FileNotFoundError(
            "Expected the official r1 snapshot with config.json and model.safetensors"
        )
    model, cfg, step = _load_official_r1(path, PatchTSTFM, PatchTSTFMConfig)
    model.to(device).eval()
    return (model, cfg, step)


@dataclass
class PatchTSTFMPromptCFG:
    prompt_len: int = 10
    prompt_init_mode: str = "anchor_delta"
    prompt_gate_init: float = -3.0
    context_aware: bool = True
    n_stats: int = 10
    ctx_rank: int = 4
    ctx_hidden: int = 32
    ctx_mlp_layers: int = 2
    ctx_gate_init: float = -3.0
    segmented: bool = True
    max_segments: int = 16
    seg_attn_dim: int = 64
    seg_attn_heads: int = 4
    query_from_base: bool = True
    seg_mode: str = "adaptive_horizon"
    min_seg_len: int = 48
    seg_relative_pos: bool = True
    prediction_length: int = 96
    season_period: int = 48
    context_length: int = 4096
    norm_mode: str = "revin_official"
    min_forecast_span: int = 128
    trim_pad_patches: bool = True


class PromptedPatchTSTFM(nn.Module):
    def __init__(self, backbone, cfg: PatchTSTFMPromptCFG):
        super().__init__()
        self.backbone = backbone
        from pacts.checkpoint import validate_release_config

        validate_release_config(vars(cfg))
        self.cfg = cfg
        self.model_cfg = backbone.config
        d = self.model_cfg.d_model
        Tm = self.model_cfg.context_length
        if cfg.context_length + cfg.prediction_length > Tm:
            raise ValueError(
                f"context_length({cfg.context_length}) + prediction_length({cfg.prediction_length}) must fit the model window {Tm} ([pad|history|future] layout)"
            )
        K = self.model_cfg.num_quantiles
        if K == 99:
            levels = [i / 100.0 for i in range(1, 100)]
        else:
            levels = [i / (K + 1) for i in range(1, K + 1)]
        self.register_buffer(
            "quantile_levels_t", torch.tensor(levels, dtype=torch.float32)
        )
        self.register_buffer("prompt_anchor", torch.zeros(cfg.prompt_len, d))
        self.prompt_delta = nn.Parameter(torch.zeros(cfg.prompt_len, d))
        nn.init.normal_(self.prompt_delta, std=0.02)
        self.prompt_gate = nn.Parameter(torch.tensor(cfg.prompt_gate_init))
        self.ctx_gate = nn.Parameter(torch.tensor(cfg.ctx_gate_init))
        self.stats_extractor = StatsExtractor(n_stats=cfg.n_stats)
        self.ctx_generator = ContextPromptGenerator(
            feat_dim=cfg.n_stats,
            prompt_len=cfg.prompt_len,
            d_model=d,
            rank=cfg.ctx_rank,
            hidden_dim=cfg.ctx_hidden,
            n_layers=cfg.ctx_mlp_layers,
        )
        self.seg_extractor = SegmentedStatsExtractor(
            n_stats=cfg.n_stats,
            max_segments=cfg.max_segments,
            seg_mode=cfg.seg_mode,
            min_seg_len=cfg.min_seg_len,
            prediction_length=cfg.prediction_length,
            season_period=cfg.season_period,
            context_length=cfg.context_length,
        )
        self.seg_refiner = SegmentRefiner(
            n_stats=cfg.n_stats,
            d_model=d,
            prompt_len=cfg.prompt_len,
            n_segments=cfg.max_segments,
            d_attn=cfg.seg_attn_dim,
            n_heads=cfg.seg_attn_heads,
            query_from_base=cfg.query_from_base,
            relative_pos=cfg.seg_relative_pos,
        )

    @property
    def device(self):
        return next(self.backbone.parameters()).device

    @property
    def num_quantiles(self):
        return self.model_cfg.num_quantiles

    @property
    def quantile_levels(self):
        return [float(q) for q in self.quantile_levels_t.tolist()]

    def freeze_base(self):
        for p in self.backbone.parameters():
            p.requires_grad_(False)

    def get_prompt_embedding(self):
        return self.prompt_anchor + torch.sigmoid(self.prompt_gate) * self.prompt_delta

    def _build_window(
        self, context, context_mask, past_is_pad, future_target, future_observed, H
    ):
        device = context.device
        B, Tc = context.shape
        Tm = self.model_cfg.context_length
        Hs = max(H, int(self.cfg.min_forecast_span or 0))
        cap = Tm - Hs
        if Tc > cap:
            context = context[:, -cap:]
            context_mask = context_mask[:, -cap:]
            if past_is_pad is not None:
                past_is_pad = past_is_pad[:, -cap:]
            Tc = cap
        left = Tm - Tc - Hs
        x = torch.zeros(B, Tm, device=device, dtype=torch.float32)
        observed = torch.zeros(B, Tm, dtype=torch.bool, device=device)
        padding = torch.zeros(B, Tm, dtype=torch.bool, device=device)
        pred = torch.zeros(B, Tm, dtype=torch.bool, device=device)
        padding[:, :left] = True
        hist_sl = slice(left, left + Tc)
        fut_sl = slice(Tm - Hs, Tm)
        tgt_sl = slice(Tm - Hs, Tm - Hs + H)
        ctx_finite = torch.isfinite(context)
        obs_hist = ctx_finite & (context_mask > 0)
        if past_is_pad is not None:
            pad_hist = past_is_pad.bool()
            obs_hist = obs_hist & ~pad_hist
            padding[:, hist_sl] = pad_hist
        x[:, hist_sl] = torch.nan_to_num(context.float(), nan=0.0)
        observed[:, hist_sl] = obs_hist
        pred[:, fut_sl] = True
        if future_target is not None:
            fut_finite = torch.isfinite(future_target)
            obs_fut = fut_finite
            if future_observed is not None:
                obs_fut = obs_fut & (future_observed > 0)
            x[:, tgt_sl] = torch.nan_to_num(future_target.float(), nan=0.0)
            observed[:, tgt_sl] = obs_fut
        return (x, observed, padding, pred, hist_sl, tgt_sl)

    def _normalize(self, x, observed, pred, padding):
        missing_mask = ~observed & ~padding & ~pred
        union_mask = pred | missing_mask | padding
        patch_pad = padding.reshape(
            x.shape[0], self.model_cfg.num_patches, self.model_cfg.patch_size
        ).all(dim=-1)
        with torch.autocast(device_type="cuda", enabled=False):
            xf = x.float()
            unmask = (~union_mask).float()
            count = unmask.sum(dim=1, keepdim=True).clamp(min=1)
            r_mean = (xf * unmask).sum(dim=1, keepdim=True) / count
            r_std = (
                (((xf - r_mean) * unmask) ** 2).sum(dim=1, keepdim=True) / count
            ).sqrt()
            r_std = torch.where(r_std > 1e-05, r_std, torch.ones_like(r_std))
            xn = torch.asinh((xf - r_mean) / r_std)
            xn = torch.where(union_mask, torch.zeros_like(xn), xn)
        return (xn, r_mean, r_std, union_mask, patch_pad)

    def forward(
        self,
        context,
        context_mask=None,
        past_is_pad=None,
        future_target=None,
        future_target_mask=None,
        prediction_length=None,
    ):
        cfg = self.cfg
        B = context.shape[0]
        M = cfg.prompt_len
        H = (
            int(prediction_length)
            if prediction_length is not None
            else cfg.prediction_length
        )
        Tm = self.model_cfg.context_length
        L = self.model_cfg.patch_size
        N = self.model_cfg.num_patches
        K = self.model_cfg.num_quantiles
        Hs = max(H, int(cfg.min_forecast_span or 0))
        if not 1 <= Hs <= Tm - L:
            raise ValueError(
                f"forecast span={Hs} (H={H}) out of range for model window {Tm}"
            )
        if context_mask is None:
            context_mask = torch.isfinite(context).float()
        x, observed, padding, pred, hist_sl, tgt_sl = self._build_window(
            context, context_mask, past_is_pad, future_target, future_target_mask, H
        )
        x_norm, mean, std, union_mask, patch_pad = self._normalize(
            x, observed, pred, padding
        )
        prompt = self.get_prompt_embedding().unsqueeze(0).expand(B, M, -1)
        info = {}
        info["prompt_gate"] = torch.sigmoid(self.prompt_gate).item()
        hist_vals = x_norm[:, hist_sl]
        hist_mask = (~union_mask[:, hist_sl]).float()
        global_stats = self.stats_extractor(hist_vals, hist_mask)
        base_prompt = self.ctx_generator(global_stats)
        seg_matrix, seg_valid = self.seg_extractor(hist_vals, hist_mask)
        ctx_prompt = base_prompt + self.seg_refiner(seg_matrix, seg_valid, base_prompt)
        prompt = prompt + torch.sigmoid(self.ctx_gate) * ctx_prompt
        info["ctx_gate"] = torch.sigmoid(self.ctx_gate).item()
        bb = self.backbone.backbone
        P = hist_sl.start // L if getattr(cfg, "trim_pad_patches", False) else 0
        if P > 0:
            assert bool(patch_pad[:, :P].all()), (
                "trim_pad_patches:被裁的 patch 不全是 pad"
            )
            assert bb.pos_embed.type == "add"
        Nk = N - P
        value_patch = x_norm.reshape(B, N, L)[:, P:]
        mask_patch = union_mask.reshape(B, N, L).to(x_norm.dtype)[:, P:]
        h = bb.in_layer(torch.cat([value_patch, 1.0 - mask_patch], dim=-1))
        if P > 0:
            h = h + bb.pos_embed.embedding(
                torch.arange(P, N, device=h.device)
            ).unsqueeze(0).to(h.dtype)
        else:
            h = bb.pos_embed(h)
        h = torch.cat([prompt.to(h.dtype), h], dim=1)
        key_ok = ~patch_pad[:, P:].bool()
        prompt_ok = torch.ones(B, M, dtype=torch.bool, device=h.device)
        key_ok = torch.cat([prompt_ok, key_ok], dim=1)
        attn_mask = key_ok[:, None, None, :]
        for block in bb.blocks:
            h = block(h, attn_mask)
        h = h[:, M:]
        h = bb.out_layer(h)
        q_raw = h.reshape(B, Nk, K + 1, L).permute(0, 2, 1, 3)
        q = q_raw[:, 0, :, :].unsqueeze(1) + torch.cumsum(
            nn.functional.softplus(q_raw[:, 1:, :, :]) / K, dim=1
        )
        q_hat = q.permute(0, 2, 3, 1).reshape(B, Nk * L, K)
        q_f = q_hat[:, tgt_sl.start - P * L : tgt_sl.stop - P * L, :]
        loss = None
        if future_target is not None:
            qf32 = q_f.float()
            target_f = torch.asinh((x[:, tgt_sl] - mean) / std)
            lm = (pred & observed)[:, tgt_sl].float()
            t = target_f.unsqueeze(-1)
            quantiles = self.quantile_levels_t.view(1, 1, -1)
            ql = 2 * torch.abs((t - qf32) * ((t <= qf32).float() - quantiles))
            ql = ql * lm.unsqueeze(-1)
            per = ql.sum(dim=1) / lm.sum(dim=1, keepdim=True).clamp(min=1.0)
            loss = per.sum(dim=-1).mean() / math.sqrt(K)
        q_out = torch.sinh(q_f.float()) * std.unsqueeze(-1) + mean.unsqueeze(-1)
        q_out = q_out.permute(0, 2, 1)
        return {"quantile_preds": q_out, "loss": loss, "info": info}

    @torch.no_grad()
    def initialize_anchor_from_data(self, dataloader, device, num_batches=10):
        bb = self.backbone.backbone
        L, N = (self.model_cfg.patch_size, self.model_cfg.num_patches)
        self.backbone.eval()
        embeds, count = ([], 0)
        for batch in dataloader:
            if not batch:
                continue
            past = batch["past_target"].squeeze(-1).to(device)
            obs = batch["past_observed_target"].squeeze(-1).float().to(device)
            pad = batch["past_is_pad"].to(device)
            cmask = obs * (~pad).float()
            ctx = torch.where(
                cmask > 0,
                past,
                torch.tensor(float("inf") - float("inf"), device=device),
            )
            x, observed, padding, pred, _, _ = self._build_window(
                ctx, cmask, pad, None, None, self.cfg.prediction_length
            )
            x_norm, _, _, union_mask, _ = self._normalize(x, observed, pred, padding)
            B = x_norm.shape[0]
            value_patch = x_norm.reshape(B, N, L)
            mask_patch = union_mask.reshape(B, N, L).to(x_norm.dtype)
            tok = bb.in_layer(torch.cat([value_patch, 1.0 - mask_patch], dim=-1))
            pv = (~union_mask).reshape(B, N, L).any(-1).to(tok.dtype)
            avg = (tok * pv.unsqueeze(-1)).sum(dim=(0, 1)) / pv.sum().clamp(min=1)
            embeds.append(avg)
            count += 1
            if count >= num_batches:
                break
        if embeds:
            anchor = torch.stack(embeds).mean(0)
            self.prompt_anchor.copy_(
                anchor.unsqueeze(0).expand(self.cfg.prompt_len, -1)
            )
            print(f"[init] Anchor from {count} batches, norm={anchor.norm():.4f}")

    def trainable_parameters(self):
        params = []
        params.extend([self.prompt_delta, self.prompt_gate])
        params.extend(list(self.ctx_generator.parameters()))
        params.extend(list(self.seg_refiner.parameters()))
        params.append(self.ctx_gate)
        return [p for p in params if p.requires_grad]

    def param_summary(self) -> dict:
        s = {}
        s["phase1_prompt"] = self.prompt_delta.numel() + 1
        s["ctx_generator(base)"] = sum(
            (p.numel() for p in self.ctx_generator.parameters())
        )
        s["seg_refiner"] = sum((p.numel() for p in self.seg_refiner.parameters()))
        s["mode"] = (
            f"segmented(S={self.cfg.max_segments}, seg_mode={self.cfg.seg_mode}, rel_pos={self.cfg.seg_relative_pos}, q_from_base={self.cfg.query_from_base})"
        )
        s["ctx_gate"] = 1
        s["backbone_frozen"] = sum((p.numel() for p in self.backbone.parameters()))
        s["total_trainable"] = sum((p.numel() for p in self.trainable_parameters()))
        return s

    def prompt_state_dict(self):
        return {
            k: v.cpu()
            for k, v in self.state_dict().items()
            if not k.startswith("backbone.")
        }
