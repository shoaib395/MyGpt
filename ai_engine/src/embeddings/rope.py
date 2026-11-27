"""Rotary Positional Embeddings (RoPE) implementation."""

from __future__ import annotations

import torch


def precompute_rope_freqs(
    head_dim: int,
    max_seq_len: int,
    theta: float = 10000.0,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute cosine and sine tables for RoPE of shape ``(max_seq_len, head_dim // 2)``."""
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")

    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    )
    positions = torch.arange(max_seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rotary_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply rotary embeddings to a tensor of shape ``(batch, n_heads, seq_len, head_dim)``."""
    orig_dtype = x.dtype
    x_float = x.float()
    x_even = x_float[..., 0::2]
    x_odd = x_float[..., 1::2]

    cos_view = cos.unsqueeze(0).unsqueeze(0).to(x_float.device)
    sin_view = sin.unsqueeze(0).unsqueeze(0).to(x_float.device)

    out_even = x_even * cos_view - x_odd * sin_view
    out_odd = x_even * sin_view + x_odd * cos_view

    out = torch.stack((out_even, out_odd), dim=-1).flatten(-2)
    return out.to(orig_dtype)
