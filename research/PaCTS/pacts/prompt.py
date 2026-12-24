"""Shared PaCTS statistics, low-rank conditioner and segment refinement."""

import math

import torch
import torch.nn as nn


class StatsExtractor(nn.Module):
    """Ten mask-aware features from normalized visible history."""

    def __init__(
        self, n_stats: int = 10, pad_invariant: bool = False, len_ref: int = 0
    ):
        super().__init__()
        self.n_stats = n_stats
        self.pad_invariant = bool(pad_invariant)
        self.len_ref = int(len_ref or 0)

    def _autocorr(self, centered, valid, lag):
        if centered.shape[1] <= lag:
            return torch.zeros(centered.shape[0], device=centered.device)
        x0, x1 = (centered[:, :-lag], centered[:, lag:])
        pair_valid = valid[:, :-lag] * valid[:, lag:]
        n = pair_valid.sum(-1).clamp(min=1)
        cov = (x0 * x1 * pair_valid).sum(-1) / n
        var = (centered**2 * valid).sum(-1) / valid.sum(-1).clamp(min=1)
        return (cov / var.clamp(min=1e-06)).clamp(-1, 1)

    def forward(self, values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, T = values.shape
        v = values * mask
        n_valid = mask.sum(-1).clamp(min=1)
        stats = []
        mean = v.sum(-1) / n_valid
        stats.append(mean)
        var = ((v - mean.unsqueeze(-1)) ** 2 * mask).sum(-1) / n_valid.clamp(min=2)
        stats.append(var.sqrt().clamp(max=10.0))
        v_min = values.clone()
        v_min[mask == 0] = 1000000.0
        stats.append(v_min.min(-1).values.clamp(-10, 10))
        v_max = values.clone()
        v_max[mask == 0] = -1000000.0
        stats.append(v_max.max(-1).values.clamp(-10, 10))
        half = T // 2
        m1 = (v[:, :half] * mask[:, :half]).sum(-1) / mask[:, :half].sum(-1).clamp(
            min=1
        )
        m2 = (v[:, half:] * mask[:, half:]).sum(-1) / mask[:, half:].sum(-1).clamp(
            min=1
        )
        stats.append((m2 - m1).clamp(-5, 5))
        diff = v[:, 1:] - v[:, :-1]
        dv = mask[:, 1:] * mask[:, :-1]
        nd = dv.sum(-1).clamp(min=1)
        dm = (diff * dv).sum(-1) / nd
        dvar = ((diff * dv - dm.unsqueeze(-1)) ** 2 * dv).sum(-1) / nd.clamp(min=2)
        stats.append(dm.clamp(-5, 5))
        stats.append(dvar.sqrt().clamp(max=10.0))
        centered = (v - mean.unsqueeze(-1)) * mask
        stats.append(self._autocorr(centered, mask, 1))
        stats.append(
            n_valid / (self.len_ref if self.pad_invariant and self.len_ref > 0 else T)
        )
        stats.append(torch.log1p(n_valid) / 10.0)
        result = torch.stack(stats[: self.n_stats], dim=-1)
        return torch.nan_to_num(result, nan=0.0)


class SegmentedStatsExtractor(nn.Module):
    """Right-aligned adaptive segments, anchored to the configured context width."""

    def __init__(
        self,
        n_stats=10,
        max_segments=16,
        seg_mode="adaptive_horizon",
        min_seg_len=48,
        prediction_length=48,
        season_period=1,
        context_length=4096,
    ):
        super().__init__()
        self.n_stats = n_stats
        self.max_segments = max_segments
        self.seg_mode = seg_mode
        self.min_seg_len = min_seg_len
        self.prediction_length = prediction_length
        self.season_period = season_period
        self.context_length = context_length
        self.base = StatsExtractor(n_stats)

    def _seg_len_for(self, valid_len, W):
        base = (
            self.season_period
            if self.season_period and self.season_period > 1
            else self.prediction_length
        )
        floor = min(W, max(self.min_seg_len, int(base)))
        return int(max(floor, valid_len // self.max_segments))

    def forward(self, values, mask):
        B, T = values.shape
        S = self.max_segments
        device, dtype = (values.device, values.dtype)
        W = max(1, self.context_length // S)
        seg_stats = torch.zeros(B, S, self.n_stats, device=device, dtype=dtype)
        seg_valid = torch.zeros(B, S, device=device, dtype=dtype)
        vlen = mask.sum(-1).long()
        base = (
            self.season_period
            if self.season_period and self.season_period > 1
            else self.prediction_length
        )
        floor = min(W, max(self.min_seg_len, int(base)))
        seg_len = torch.clamp(vlen // self.max_segments, min=floor)
        seg_len = torch.minimum(seg_len, vlen)
        row_ok = (vlen > 0) & (seg_len > 0)
        sl = seg_len.clamp(min=1)
        n = (vlen // sl).clamp(min=1, max=S)
        j = torch.arange(S, device=device).unsqueeze(0)
        end = T - j * sl.unsqueeze(1)
        start = torch.maximum(T - vlen.unsqueeze(1), end - sl.unsqueeze(1))
        seg_ok = row_ok.unsqueeze(1) & (j < n.unsqueeze(1)) & (end > start)
        b_idx, j_idx = seg_ok.nonzero(as_tuple=True)
        if b_idx.numel() == 0:
            return (seg_stats, seg_valid)
        seg_L = (end - start)[b_idx, j_idx]
        seg_s = start[b_idx, j_idx]
        slots = S - 1 - j_idx
        for L in torch.unique(seg_L).tolist():
            sel = (seg_L == L).nonzero(as_tuple=True)[0]
            bb, ss = (b_idx[sel], seg_s[sel])
            cols = ss.unsqueeze(1) + torch.arange(int(L), device=device).unsqueeze(0)
            vals = values[bb.unsqueeze(1), cols]
            msk = mask[bb.unsqueeze(1), cols]
            st = self.base(vals, msk)
            seg_stats[bb, slots[sel]] = st
            seg_valid[bb, slots[sel]] = (msk.sum(-1) > 0).to(dtype)
        return (seg_stats, seg_valid)


class SegmentRefiner(nn.Module):
    """Attend to segment statistics; zero-initialized output preserves the base prompt."""

    def __init__(
        self,
        n_stats,
        d_model,
        prompt_len,
        n_segments,
        d_attn=64,
        n_heads=4,
        query_from_base=True,
        relative_pos=True,
    ):
        super().__init__()
        assert d_attn % n_heads == 0
        self.query_from_base = query_from_base
        self.relative_pos = relative_pos
        self.kv_encoder = nn.Sequential(
            nn.Linear(n_stats, d_attn), nn.GELU(), nn.Linear(d_attn, d_attn)
        )
        self.seg_pos = nn.Parameter(torch.zeros(n_segments, d_attn))
        nn.init.normal_(self.seg_pos, std=0.02)
        self.q_from_base = nn.Linear(d_model, d_attn)
        self.k_proj = nn.Linear(d_attn, d_attn)
        self.v_proj = nn.Linear(d_attn, d_attn)
        self.out_proj = nn.Linear(d_attn, d_model)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        self.n_heads = n_heads
        self.head_dim = d_attn // n_heads
        self.d_attn = d_attn

    def _relative_pos(self, seg_valid):
        B, S = seg_valid.shape
        device = seg_valid.device
        grid = self.seg_pos
        G = grid.shape[0]
        valid = seg_valid > 0
        nv = valid.sum(-1)
        rank = (valid.long().cumsum(-1) - 1).clamp(min=0)
        key = (str(device), S)
        table = getattr(self, "_linspace_table", None)
        if table is None or table[0] != key:
            rows = [torch.zeros(S, device=device)]
            for k in range(1, S + 1):
                r = torch.zeros(S, device=device)
                r[:k] = torch.linspace(0, 1, k, device=device)
                rows.append(r)
            table = (key, torch.stack(rows))
            self._linspace_table = table
        rel = table[1][nv.unsqueeze(1).expand(B, S), rank]
        idx = rel * (G - 1)
        lo = idx.floor().long().clamp(0, G - 1)
        hi = idx.ceil().long().clamp(0, G - 1)
        w = (idx - lo.float()).unsqueeze(-1)
        interp = (1 - w) * grid[lo] + w * grid[hi]
        multi = (valid & (nv > 1).unsqueeze(1)).unsqueeze(-1)
        single = (valid & (nv == 1).unsqueeze(1)).unsqueeze(-1)
        zero = torch.zeros((), device=device, dtype=grid.dtype)
        return torch.where(
            multi, interp, torch.where(single, grid[-1].expand(B, S, -1), zero)
        )

    def forward(self, seg_matrix, seg_valid, base_prompt):
        B, S, _ = seg_matrix.shape
        M = base_prompt.shape[1]
        pos = self._relative_pos(seg_valid)
        kv = self.kv_encoder(seg_matrix) + pos
        k = self.k_proj(kv)
        v = self.v_proj(kv)
        q = self.q_from_base(base_prompt)
        q = q.view(B, M, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(seg_valid.view(B, 1, 1, S) == 0, -float("inf"))
        attn = torch.softmax(scores, dim=-1)
        attn = torch.nan_to_num(attn, nan=0.0)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, M, self.d_attn)
        out = self.out_proj(out)
        keep = ((seg_valid > 0).sum(-1) > 1).to(out.dtype).view(B, 1, 1)
        return out * keep


class ContextPromptGenerator(nn.Module):
    def __init__(
        self,
        feat_dim,
        prompt_len,
        d_model,
        rank=8,
        hidden_dim=64,
        n_layers=2,
        basis_init_std=0.001,
    ):
        super().__init__()
        self.rank = rank
        layers = [nn.Linear(feat_dim, hidden_dim), nn.GELU()]
        for _ in range(n_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.GELU()]
        layers.append(nn.Linear(hidden_dim, rank))
        self.mlp = nn.Sequential(*layers)
        self.basis = nn.Parameter(torch.zeros(rank, prompt_len, d_model))
        nn.init.normal_(self.basis, std=basis_init_std)

    def forward(self, features):
        weights = self.mlp(features)
        return torch.einsum("br, rpd -> bpd", weights, self.basis)
