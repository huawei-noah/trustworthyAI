"""PaCTS adapter for the frozen Chronos-2 backbone."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
from einops import rearrange

from pacts.prompt import (
    ContextPromptGenerator,
    SegmentedStatsExtractor,
    SegmentRefiner,
    StatsExtractor,
)


@dataclass
class Chronos2PromptCFG:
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
    masked_mean_loss: bool = True


class PromptedChronos2Module(nn.Module):
    def __init__(self, base_model, cfg: Chronos2PromptCFG):
        super().__init__()
        self.base = base_model
        from pacts.checkpoint import validate_release_config

        validate_release_config(vars(cfg))
        self.cfg = cfg
        d = base_model.model_dim
        self.register_buffer("prompt_anchor", torch.zeros(cfg.prompt_len, d))
        self.prompt_delta = nn.Parameter(torch.zeros(cfg.prompt_len, d))
        nn.init.normal_(self.prompt_delta, std=0.02)
        self.prompt_gate = nn.Parameter(torch.tensor(cfg.prompt_gate_init))
        self.ctx_gate = nn.Parameter(torch.tensor(cfg.ctx_gate_init))
        self.stats_extractor = StatsExtractor(
            n_stats=cfg.n_stats,
            pad_invariant=False,
            len_ref=int(cfg.context_length),
        )
        self.ctx_generator = ContextPromptGenerator(
            feat_dim=cfg.n_stats,
            prompt_len=cfg.prompt_len,
            d_model=d,
            rank=cfg.ctx_rank,
            hidden_dim=cfg.ctx_hidden,
            n_layers=cfg.ctx_mlp_layers,
            basis_init_std=0.001,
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
    def model_dim(self):
        return self.base.model_dim

    @property
    def chronos_config(self):
        return self.base.chronos_config

    @property
    def num_quantiles(self):
        return self.base.num_quantiles

    @property
    def device(self):
        return self.base.device

    @property
    def dtype(self):
        return self.base.dtype

    def freeze_base(self):
        for p in self.base.parameters():
            p.requires_grad_(False)

    def get_prompt_embedding(self):
        return self.prompt_anchor + torch.sigmoid(self.prompt_gate) * self.prompt_delta

    def initialize_anchor_from_data(self, dataloader, device, num_batches=10):
        self.base.eval()
        embeds_list, count = ([], 0)
        with torch.no_grad():
            for batch in dataloader:
                if not batch:
                    continue
                context = batch["past_target"].to(device)
                obs = batch["past_observed_target"].float().to(device)
                pad = batch["past_is_pad"].to(device)
                if context.shape[-1] == 1:
                    context, obs = (context.squeeze(-1), obs.squeeze(-1))
                else:
                    Bm, Cm, Vm = context.shape
                    context = context.permute(0, 2, 1).reshape(Bm * Vm, Cm)
                    obs = obs.permute(0, 2, 1).reshape(Bm * Vm, Cm)
                    pad = pad.unsqueeze(1).expand(Bm, Vm, Cm).reshape(Bm * Vm, Cm)
                context_mask = obs * (~pad).float()
                context = torch.where(
                    context_mask > 0,
                    context,
                    torch.tensor(float("inf") - float("inf"), device=device),
                )
                patched_ctx, attn_mask, loc_scale = self.base._prepare_patched_context(
                    context, context_mask
                )
                input_embeds = self.base.input_patch_embedding(patched_ctx)
                valid = attn_mask.unsqueeze(-1)
                avg = (input_embeds * valid).sum(dim=(0, 1)) / valid.sum().clamp(min=1)
                embeds_list.append(avg)
                count += 1
                if count >= num_batches:
                    break
        if embeds_list:
            anchor = torch.stack(embeds_list).mean(0)
            self.prompt_anchor.copy_(
                anchor.unsqueeze(0).expand(self.cfg.prompt_len, -1)
            )
            print(f"[init] Anchor from {count} batches, norm={anchor.norm():.4f}")

    def forward(
        self,
        context: torch.Tensor,
        context_mask: torch.Tensor = None,
        num_output_patches: int = 1,
        future_target: torch.Tensor = None,
        future_target_mask: torch.Tensor = None,
        group_ids: torch.Tensor = None,
        output_attentions: bool = False,
        task_ids: torch.Tensor = None,
    ):
        B = context.shape[0]
        M = self.cfg.prompt_len
        patched_ctx, attn_mask, loc_scale = self.base._prepare_patched_context(
            context, context_mask
        )
        input_embeds = self.base.input_patch_embedding(patched_ctx)
        fixed_prompt = self.get_prompt_embedding()
        prompt = fixed_prompt.unsqueeze(0).expand(B, M, -1)
        with torch.no_grad():
            ctx_for_stats = context.clone()
            if context_mask is not None:
                ctx_for_stats = torch.where(
                    context_mask > 0,
                    ctx_for_stats,
                    torch.tensor(
                        float("inf") - float("inf"), device=ctx_for_stats.device
                    ),
                )
            max_ctx = self.base.chronos_config.context_length
            if ctx_for_stats.shape[-1] > max_ctx:
                ctx_for_stats = ctx_for_stats[..., -max_ctx:]
            normalized, _ln_loc_scale = self.base.instance_norm(ctx_for_stats)
            normalized = torch.nan_to_num(normalized.float(), nan=0.0)
        stats_mask = (
            context_mask
            if context_mask is not None
            else torch.isnan(context).logical_not().float()
        )
        if stats_mask.shape[-1] > max_ctx:
            stats_mask = stats_mask[..., -max_ctx:]
        stats_mask = stats_mask.float()
        global_stats = self.stats_extractor(normalized, stats_mask)
        base_prompt = self.ctx_generator(global_stats)
        seg_matrix, seg_valid = self.seg_extractor(normalized, stats_mask)
        seg_refine = self.seg_refiner(seg_matrix, seg_valid, base_prompt)
        ctx_prompt = base_prompt + seg_refine
        ctx_gate = torch.sigmoid(self.ctx_gate)
        prompt = prompt + ctx_gate * ctx_prompt
        prompt = prompt.to(input_embeds.dtype)
        input_embeds = torch.cat([prompt, input_embeds], dim=1)
        attn_mask = attn_mask.to(input_embeds.dtype)
        _first_real = (attn_mask > 0).to(torch.long).argmax(dim=1)
        prompt_mask = torch.ones(B, M, dtype=attn_mask.dtype, device=attn_mask.device)
        attn_mask = torch.cat([prompt_mask, attn_mask], dim=1)
        if self.base.chronos_config.use_reg_token:
            reg_ids = torch.full(
                (B, 1), self.base.config.reg_token_id, device=input_embeds.device
            )
            reg_embeds = self.base.shared(reg_ids)
            input_embeds = torch.cat([input_embeds, reg_embeds], dim=1)
            attn_mask = torch.cat(
                [
                    attn_mask,
                    torch.ones(B, 1, dtype=attn_mask.dtype, device=attn_mask.device),
                ],
                dim=1,
            )
        patched_future, patched_future_cov_mask = self.base._prepare_patched_future(
            future_covariates=None,
            future_covariates_mask=None,
            loc_scale=loc_scale,
            num_output_patches=num_output_patches,
            batch_size=B,
        )
        future_embeds = self.base.input_patch_embedding(patched_future)
        future_attn = torch.ones(
            B, num_output_patches, dtype=attn_mask.dtype, device=attn_mask.device
        )
        input_embeds = torch.cat([input_embeds, future_embeds], dim=1)
        attn_mask = torch.cat([attn_mask, future_attn], dim=1)
        total_len = input_embeds.shape[1]
        rest_len = total_len - M
        position_ids = torch.cat(
            [
                torch.zeros(M, dtype=torch.long, device=input_embeds.device),
                torch.arange(rest_len, dtype=torch.long, device=input_embeds.device),
            ]
        ).unsqueeze(0)
        if group_ids is None:
            group_ids = torch.arange(B, dtype=torch.long, device=input_embeds.device)
        _enc = self.base.encoder
        encoder_out = _enc(
            inputs_embeds=input_embeds,
            attention_mask=attn_mask,
            group_ids=group_ids,
            position_ids=position_ids,
            output_attentions=output_attentions,
        )
        hidden_states = encoder_out.last_hidden_state
        forecast_embeds = hidden_states[:, -num_output_patches:]
        quantile_preds = self.base.output_patch_embedding(forecast_embeds)
        output_patch_size = self.base.chronos_config.output_patch_size
        quantile_preds = rearrange(
            quantile_preds,
            "b n (q p) -> b q (n p)",
            n=num_output_patches,
            q=self.base.num_quantiles,
            p=output_patch_size,
        )
        loss = None
        if future_target is not None:
            loss = self._compute_loss_masked_mean(
                quantile_preds=quantile_preds,
                future_target=future_target,
                future_target_mask=future_target_mask,
                patched_future_covariates_mask=patched_future_cov_mask,
                loc_scale=loc_scale,
                num_output_patches=num_output_patches,
            )
        H = num_output_patches * output_patch_size
        qp_flat = rearrange(
            quantile_preds, "b q h -> b (q h)", q=self.num_quantiles, h=H
        )
        qp_flat = self.base.instance_norm.inverse(qp_flat, loc_scale)
        quantile_preds = rearrange(
            qp_flat, "b (q h) -> b q h", q=self.num_quantiles, h=H
        )
        info = {
            "prompt_gate": torch.sigmoid(self.prompt_gate).item(),
            "ctx_gate": torch.sigmoid(self.ctx_gate).item(),
        }
        return {"quantile_preds": quantile_preds, "loss": loss, "info": info}

    def _compute_loss_masked_mean(
        self,
        quantile_preds,
        future_target,
        future_target_mask,
        patched_future_covariates_mask,
        loc_scale,
        num_output_patches,
    ):
        base = self.base
        batch_size = future_target.shape[0]
        output_patch_size = base.chronos_config.output_patch_size
        assert (
            quantile_preds.shape[0] == batch_size
            and quantile_preds.shape[-1] >= future_target.shape[-1]
        )
        future_target, _ = base.instance_norm(future_target, loc_scale)
        future_target = future_target.unsqueeze(1).to(quantile_preds.device)
        future_target_mask = (
            future_target_mask.unsqueeze(1).to(quantile_preds.device)
            if future_target_mask is not None
            else ~torch.isnan(future_target)
        )
        future_target = torch.where(
            future_target_mask > 0.0, future_target, torch.zeros_like(future_target)
        )
        if quantile_preds.shape[-1] > future_target.shape[-1]:
            padding_shape = (
                *future_target.shape[:-1],
                quantile_preds.shape[-1] - future_target.shape[-1],
            )
            future_target = torch.cat(
                [future_target, torch.zeros(padding_shape).to(future_target)], dim=-1
            )
            future_target_mask = torch.cat(
                [future_target_mask, torch.zeros(padding_shape).to(future_target_mask)],
                dim=-1,
            )
        quantiles = rearrange(base.quantiles, "q -> 1 q 1")
        quantile_loss = 2 * torch.abs(
            (future_target - quantile_preds)
            * ((future_target <= quantile_preds).float() - quantiles)
        )
        inv_future_covariate_mask = 1 - rearrange(
            patched_future_covariates_mask,
            "b n p -> b 1 (n p)",
            b=batch_size,
            n=num_output_patches,
            p=output_patch_size,
        )
        loss_mask = future_target_mask.float() * inv_future_covariate_mask
        valid = loss_mask.sum(dim=-1).clamp(min=1.0)
        loss = (quantile_loss * loss_mask).sum(dim=-1) / valid
        _pw = 0.0
        return loss.sum(dim=-1).mean()

    def trainable_parameters(self):
        params = []
        params.extend([self.prompt_delta, self.prompt_gate])
        params.extend(list(self.ctx_generator.parameters()))
        params.extend(list(self.seg_refiner.parameters()))
        params.append(self.ctx_gate)
        return [p for p in params if p.requires_grad]

    def param_summary(self) -> dict:
        summary = {}
        summary["phase1_prompt"] = self.prompt_delta.numel() + 1
        summary["ctx_generator(base)"] = sum(
            (p.numel() for p in self.ctx_generator.parameters())
        )
        summary["seg_refiner"] = sum((p.numel() for p in self.seg_refiner.parameters()))
        summary["mode"] = (
            f"segmented(S={self.cfg.max_segments}, seg_mode={self.cfg.seg_mode}, rel_pos={self.cfg.seg_relative_pos}, q_from_base={self.cfg.query_from_base})"
        )
        summary["ctx_gate"] = 1
        summary["total_trainable"] = sum(
            (p.numel() for p in self.trainable_parameters())
        )
        return summary
