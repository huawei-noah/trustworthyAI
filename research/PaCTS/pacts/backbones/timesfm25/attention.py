from __future__ import annotations

import torch


def make_prompted_attn_mask(
    M: int, N: int, num_masked_data: torch.Tensor, device: torch.device
) -> torch.Tensor:
    L = M + N
    q_index = torch.arange(L, device=device)[None, None, :, None]
    kv_index = torch.arange(L, device=device)[None, None, None, :]
    causal = q_index >= kv_index
    K = num_masked_data[:, None, None, None]
    is_prompt_kv = kv_index < M
    is_unpadded_data_kv = kv_index >= M + K
    valid_kv = torch.logical_or(is_prompt_kv, is_unpadded_data_kv)
    return torch.logical_and(causal, valid_kv)


def make_prompted_position(
    M: int,
    N: int,
    num_masked_data: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    B = num_masked_data.shape[0]
    prompt_pos = torch.zeros(B, M, device=device, dtype=dtype)
    data_arange = torch.arange(N, device=device, dtype=dtype)[None, :]
    data_pos = data_arange - num_masked_data[:, None].to(dtype)
    position = torch.cat([prompt_pos, data_pos], dim=1)
    return position


class PromptedTransformerLayerForward:
    @staticmethod
    def __call__(
        layer,
        input_embeddings: torch.Tensor,
        M: int,
        num_masked_data: torch.Tensor,
        position: torch.Tensor = None,
        attn_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        x_normed = layer.pre_attn_ln(input_embeddings)
        attn_output = _custom_attention_forward(
            layer.attn,
            x_normed,
            M,
            num_masked_data,
            position=position,
            attn_mask=attn_mask,
        )
        attn_output = layer.post_attn_ln(attn_output) + input_embeddings
        output = (
            layer.post_ff_ln(
                layer.ff1(layer.activation(layer.ff0(layer.pre_ff_ln(attn_output))))
            )
            + attn_output
        )
        return output


def _custom_attention_forward(
    attn,
    inputs_q: torch.Tensor,
    M: int,
    num_masked_data: torch.Tensor,
    position: torch.Tensor = None,
    attn_mask: torch.Tensor = None,
) -> torch.Tensor:
    b, L, d = inputs_q.shape
    N = L - M
    device = inputs_q.device
    if attn.fuse_qkv:
        qkv = attn.qkv_proj(inputs_q)
        query, key, value = torch.chunk(qkv, 3, dim=-1)
    else:
        query = attn.query(inputs_q)
        key = attn.key(inputs_q)
        value = attn.value(inputs_q)
    query = query.view(b, L, attn.num_heads, attn.head_dim)
    key = key.view(b, L, attn.num_heads, attn.head_dim)
    value = value.view(b, L, attn.num_heads, attn.head_dim)
    if attn.use_rotary_position_embeddings:
        if position is None:
            position = make_prompted_position(
                M, N, num_masked_data, device=device, dtype=torch.float32
            )
        query = attn.rotary_position_embedding(query, position)
        key = attn.rotary_position_embedding(key, position)
    query = attn.query_ln(query)
    key = attn.key_ln(key)
    if attn.use_per_dim_scale:
        query = attn.per_dim_scale(query)
    if attn_mask is None:
        attn_mask = make_prompted_attn_mask(M, N, num_masked_data, device=device)
    x = attn.attention_fn(query, key, value, mask=attn_mask)
    x = x.reshape(b, L, d)
    out = attn.out(x)
    return out


prompted_layer_forward = PromptedTransformerLayerForward()
