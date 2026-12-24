"""Frozen TimesFM-2.5 adapter; shared PaCTS generator and mask-aware pinball loss."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from pacts.prompt import (
    ContextPromptGenerator,
    SegmentedStatsExtractor,
    SegmentRefiner,
    StatsExtractor,
)

from .attention import prompted_layer_forward


@dataclass
class TimesFM25PromptCFG:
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
    normalize_inputs: bool = True
    target_clip: float = 20.0
    point_loss_weight: float = 0.0


class PromptedTimesFM25(nn.Module):
    def __init__(self, base_module, cfg: TimesFM25PromptCFG):
        super().__init__()
        self.base = base_module
        from pacts.checkpoint import validate_release_config

        validate_release_config(vars(cfg))
        self.cfg = cfg
        self.p = self.base.p
        self.o = self.base.o
        self.x = self.base.x
        self.md = self.base.md
        self.q = self.base.q
        self.aridx = self.base.aridx
        self.max_context = self.base.config.context_limit
        d = self.md
        M = cfg.prompt_len
        if cfg.context_length % self.p != 0:
            raise ValueError(
                f"context_length({cfg.context_length}) 必须是 patch({self.p}) 的整数倍"
            )
        if cfg.context_length > self.max_context:
            raise ValueError(
                f"context_length({cfg.context_length}) > 模型上限 {self.max_context}"
            )
        self.register_buffer(
            "quantile_levels_t",
            torch.tensor([i / 10.0 for i in range(1, 10)], dtype=torch.float32),
        )
        self.register_buffer("prompt_anchor", torch.zeros(M, d))
        self.prompt_delta = nn.Parameter(torch.zeros(M, d))
        nn.init.normal_(self.prompt_delta, std=0.02)
        self.prompt_gate = nn.Parameter(torch.tensor(cfg.prompt_gate_init))
        self.ctx_gate = nn.Parameter(torch.tensor(cfg.ctx_gate_init))
        self.stats_extractor = StatsExtractor(n_stats=cfg.n_stats)
        self.ctx_generator = ContextPromptGenerator(
            feat_dim=cfg.n_stats,
            prompt_len=M,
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
            prompt_len=M,
            n_segments=cfg.max_segments,
            d_attn=cfg.seg_attn_dim,
            n_heads=cfg.seg_attn_heads,
            query_from_base=cfg.query_from_base,
            relative_pos=cfg.seg_relative_pos,
        )

    @property
    def device(self):
        return next(self.base.parameters()).device

    @property
    def dtype(self):
        return next(self.base.parameters()).dtype

    @property
    def num_quantiles(self):
        return 9

    @property
    def quantile_levels(self):
        return [float(v) for v in self.quantile_levels_t.tolist()]

    def freeze_base(self):
        for p in self.base.parameters():
            p.requires_grad_(False)

    def get_prompt_embedding(self) -> torch.Tensor:
        return self.prompt_anchor + torch.sigmoid(self.prompt_gate) * self.prompt_delta

    def _prepare(self, context, context_mask=None, past_is_pad=None):
        B, T = context.shape
        device = context.device
        finite = torch.isfinite(context)
        valid = finite.float()
        if context_mask is not None:
            valid = valid * (context_mask > 0).float()
        if past_is_pad is not None:
            valid = valid * (~past_is_pad.bool()).float()
        ts = torch.nan_to_num(context.float(), nan=0.0) * valid
        T_eff = min(T, self.max_context)
        if T < T_eff:
            T_eff = T
        ts = ts[:, -T_eff:]
        valid = valid[:, -T_eff:]
        C = (T_eff + self.p - 1) // self.p * self.p
        C = min(C, self.max_context)
        if C > T_eff:
            pad = C - T_eff
            ts = torch.cat(
                [torch.zeros(B, pad, device=device, dtype=ts.dtype), ts], dim=1
            )
            valid = torch.cat(
                [torch.zeros(B, pad, device=device, dtype=valid.dtype), valid], dim=1
            )
        elif C < T_eff:
            ts = ts[:, -C:]
            valid = valid[:, -C:]
        return (ts, valid)

    @staticmethod
    def _running_stats(patched_inputs, patched_masks):
        from timesfm.torch.util import update_running_stats

        B, N = (patched_inputs.shape[0], patched_inputs.shape[1])
        device = patched_inputs.device
        n = torch.zeros(B, device=device)
        mu = torch.zeros(B, device=device)
        sigma = torch.zeros(B, device=device)
        patch_mu, patch_sigma = ([], [])
        for i in range(N):
            (n, mu, sigma), _ = update_running_stats(
                n, mu, sigma, patched_inputs[:, i], patched_masks[:, i]
            )
            patch_mu.append(mu)
            patch_sigma.append(sigma)
        return (torch.stack(patch_mu, dim=1), torch.stack(patch_sigma, dim=1))

    def _run_stack(self, normed, pmask, prompt):
        base = self.base
        tok_in = torch.cat([normed, pmask.to(normed.dtype)], dim=-1).to(self.dtype)
        h = base.tokenizer(tok_in)
        M = prompt.shape[1]
        per_patch_mask = pmask[..., -1]
        h = torch.cat([prompt.to(h.dtype), h], dim=1)
        num_masked = per_patch_mask.to(torch.int32).sum(dim=-1)
        from .attention import (
            make_prompted_attn_mask,
            make_prompted_position,
        )

        N_ = h.shape[1] - M
        _pos = make_prompted_position(
            M, N_, num_masked, device=h.device, dtype=torch.float32
        )
        _am = make_prompted_attn_mask(M, N_, num_masked, device=h.device)
        for layer in base.stacked_xf:
            h = prompted_layer_forward(
                layer, h, M, num_masked, position=_pos, attn_mask=_am
            )
        h = h[:, M:, :]
        return base.output_projection_point(h)

    def _single_pass(self, ctx_n, valid_n, prompt):
        from timesfm.torch.util import revin

        B = ctx_n.shape[0]
        patched = ctx_n.reshape(B, -1, self.p)
        pmask = (valid_n <= 0).reshape(B, -1, self.p)
        cmu, csigma = self._running_stats(patched, pmask)
        normed = revin(patched, cmu, csigma, reverse=False)
        normed = torch.where(pmask, torch.zeros_like(normed), normed)
        output_ts = self._run_stack(normed, pmask, prompt)
        last_norm = output_ts[:, -1, :].reshape(B, self.o, self.q).float()
        mu_p, sigma_p = (cmu[:, -1], csigma[:, -1])
        out = revin(last_norm, mu_p, sigma_p, reverse=True)
        return (last_norm, out, mu_p, sigma_p)

    def _build_prompt(self, ts, valid):
        cfg = self.cfg
        B, M = (ts.shape[0], cfg.prompt_len)
        info = {}
        prompt = self.get_prompt_embedding().unsqueeze(0).expand(B, M, -1)
        info["prompt_gate"] = torch.sigmoid(self.prompt_gate).item()
        with torch.no_grad():
            n = valid.sum(-1, keepdim=True).clamp(min=1)
            mu = (ts * valid).sum(-1, keepdim=True) / n
            var = ((ts - mu) ** 2 * valid).sum(-1, keepdim=True) / n.clamp(min=2)
            znorm = (ts - mu) / var.sqrt().clamp(min=1e-06) * valid
            znorm = torch.nan_to_num(znorm, nan=0.0)
        global_stats = self.stats_extractor(znorm, valid)
        base_prompt = self.ctx_generator(global_stats)
        seg_matrix, seg_valid = self.seg_extractor(znorm, valid)
        ctx_prompt = base_prompt + self.seg_refiner(seg_matrix, seg_valid, base_prompt)
        prompt = prompt + torch.sigmoid(self.ctx_gate) * ctx_prompt
        info["ctx_gate"] = torch.sigmoid(self.ctx_gate).item()
        return (prompt, info)

    def forward(
        self,
        context,
        context_mask=None,
        past_is_pad=None,
        future_target=None,
        future_target_mask=None,
        prediction_length=None,
    ):
        from timesfm.torch.util import revin

        cfg = self.cfg
        H = (
            int(prediction_length)
            if prediction_length is not None
            else cfg.prediction_length
        )
        if H < 1:
            raise ValueError(f"prediction_length={H} 非法")
        if future_target is not None and H > self.o:
            raise ValueError(
                f"训练/带 loss 的 forward 只支持 H <= {self.o}(单次 prefill);更长 horizon 走推理路径(future_target=None)"
            )
        ts, valid = self._prepare(context, context_mask, past_is_pad)
        mu_g = ts.mean(dim=-1, keepdim=True)
        sigma_g = ts.std(dim=-1, keepdim=True)
        ctx_n = revin(ts, mu_g, sigma_g, reverse=False)
        prompt, info = self._build_prompt(ts, valid)
        cur_ctx, cur_valid = (ctx_n, valid)
        remaining, chunks = (H, [])
        first_last_norm = first_mu_p = first_sigma_p = None
        while remaining > 0:
            last_norm, out, mu_p, sigma_p = self._single_pass(
                cur_ctx, cur_valid, prompt
            )
            if first_last_norm is None:
                first_last_norm, first_mu_p, first_sigma_p = (last_norm, mu_p, sigma_p)
            take = min(self.o, remaining)
            chunks.append(out[:, :take, :])
            remaining -= take
            if remaining <= 0:
                break
            feed = out[:, :, self.aridx]
            cur_ctx = torch.cat([cur_ctx, feed.to(cur_ctx.dtype)], dim=1)
            cur_valid = torch.cat(
                [cur_valid, torch.ones_like(feed, dtype=cur_valid.dtype)], dim=1
            )
            if cur_ctx.shape[1] > self.max_context:
                keep = self.max_context // self.p * self.p
                cur_ctx, cur_valid = (cur_ctx[:, -keep:], cur_valid[:, -keep:])
        full = torch.cat(chunks, dim=1)
        loss = None
        if future_target is not None:
            ft = torch.nan_to_num(future_target[:, :H].float(), nan=0.0)
            ft = revin(ft, mu_g, sigma_g, reverse=False)
            t = revin(ft, first_mu_p, first_sigma_p, reverse=False)
            t = torch.nan_to_num(
                t, nan=0.0, posinf=cfg.target_clip, neginf=-cfg.target_clip
            )
            t = t.clamp(-cfg.target_clip, cfg.target_clip)
            fmask = torch.ones_like(t)
            if future_target_mask is not None:
                fmask = (future_target_mask[:, :H] > 0).float()
            fmask = fmask * torch.isfinite(future_target[:, :H]).float()
            pred_mean = first_last_norm[:, :H, 0]
            pred_q = first_last_norm[:, :H, 1:]
            nvalid = fmask.sum(dim=1).clamp(min=1.0)
            mse = ((pred_mean - t) ** 2 * fmask).sum(dim=1) / nvalid
            err = t.unsqueeze(-1) - pred_q
            qs = self.quantile_levels_t.view(1, 1, -1).to(err.dtype)
            pin = torch.maximum((qs - 1) * err, qs * err) * fmask.unsqueeze(-1)
            q_loss = (pin.sum(dim=1) / nvalid.unsqueeze(-1)).mean(dim=-1)
            per_sample = cfg.point_loss_weight * mse + q_loss
            has = (fmask.sum(dim=1) > 0).float()
            loss = (per_sample * has).sum() / has.sum().clamp(min=1.0)
        full = revin(full, mu_g, sigma_g, reverse=True)
        return {
            "quantile_preds": full[..., 1:].permute(0, 2, 1).contiguous(),
            "mean_preds": full[..., 0].contiguous(),
            "loss": loss,
            "info": info,
        }

    @torch.no_grad()
    def initialize_anchor_from_data(self, dataloader, device, num_batches=10):
        from timesfm.torch.util import revin

        self.base.eval()
        embeds, count = ([], 0)
        for batch in dataloader:
            if not batch:
                continue
            past = batch["past_target"].squeeze(-1).to(device)
            obs = batch["past_observed_target"].squeeze(-1).float().to(device)
            pad = batch["past_is_pad"].to(device)
            ts, valid = self._prepare(past, obs, pad)
            ts = revin(
                ts,
                ts.mean(-1, keepdim=True),
                ts.std(-1, keepdim=True),
                reverse=False,
            )
            B = ts.shape[0]
            patched = ts.reshape(B, -1, self.p)
            pmask = (valid <= 0).reshape(B, -1, self.p)
            cmu, csigma = self._running_stats(patched, pmask)
            normed = revin(patched, cmu, csigma, reverse=False)
            normed = torch.where(pmask, torch.zeros_like(normed), normed)
            emb = self.base.tokenizer(
                torch.cat([normed, pmask.to(normed.dtype)], dim=-1)
            )
            vis = (~pmask.all(-1)).unsqueeze(-1).to(emb.dtype)
            embeds.append((emb * vis).sum(dim=(0, 1)) / vis.sum().clamp(min=1))
            count += 1
            if count >= num_batches:
                break
        if embeds:
            anchor = torch.stack(embeds).mean(0)
            self.prompt_anchor.copy_(
                anchor.unsqueeze(0).expand(self.cfg.prompt_len, -1).contiguous()
            )
            print(
                f"[init] TimesFM-2.5 anchor from {count} batches, norm={anchor.norm().item():.4f}"
            )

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
        s["backbone_frozen"] = sum((p.numel() for p in self.base.parameters()))
        s["total_trainable"] = sum((p.numel() for p in self.trainable_parameters()))
        return s

    def prompt_state_dict(self):
        return {
            k: v.cpu()
            for k, v in self.state_dict().items()
            if not k.startswith("base.")
        }


def load_timesfm25_backbone(model_id: str, device, torch_dtype=torch.float32):
    import timesfm

    wrapper = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
        model_id, torch_compile=False
    )
    base = wrapper.model.to(device).to(torch_dtype).eval()
    return (base, wrapper)
