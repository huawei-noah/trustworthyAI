"""Reject excluded experiment checkpoints before reconstructing a release model."""


def validate_release_config(config):
    fixed = {
        "query_from_base": True,
        "seg_relative_pos": True,
        "normalize_inputs": True,
        "masked_mean_loss": True,
        "trim_pad_patches": True,
        "deep_prompt": False,
        "deep_cond": "none",
        "neighbor_fill": False,
        "long_ctx_len": 0,
        "long_max_segments": 0,
        "ctx_rms": False,
        "ctx_gate_cond": "none",
        "prompt_group_isolate": False,
        "prompt_pos": "zero",
        "anchor_init": "mean",
        "stats_pad_invariant": False,
        "ctx_basis_init_scale": 1.0,
        "loss_quantile_subset": False,
        "loss_point_weight": 0.0,
        "prompt_init_mode": "anchor_delta",
        "seg_mode": "adaptive_horizon",
        "context_aware": True,
        "segmented": True,
    }
    if config.get("prompt_len", 10) <= 0:
        raise ValueError("A PaCTS prompt is required")
    incompatible = {
        key: value
        for key, value in config.items()
        if key in fixed and value != fixed[key]
    }
    if incompatible:
        raise ValueError(
            f"Checkpoint uses experimental settings excluded from this release: {incompatible}"
        )


def load_prompt(path, backbone, context, config_type):
    """Load only the prompt produced by the matching release recipe."""
    from dataclasses import fields

    import torch

    from pacts.defaults import RECIPES, TUNABLE

    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    config = ckpt["config"]
    validate_release_config(config)
    model = RECIPES["models"][backbone]
    settings = {
        **RECIPES["common"],
        **model["defaults"],
        **model["contexts"][str(context)],
        "context_length": context,
    }
    expected = config_type(
        **{f.name: settings[f.name] for f in fields(config_type) if f.name in settings}
    )
    mismatch = [
        k for k, v in vars(expected).items() if k not in TUNABLE and config.get(k) != v
    ]
    if config.get("backbone", backbone) != backbone:
        mismatch.append("backbone")
    if mismatch:
        raise ValueError(
            f"Checkpoint does not match {backbone} at {context}: {mismatch}"
        )
    return ckpt, config_type(**{f.name: config[f.name] for f in fields(config_type)})
