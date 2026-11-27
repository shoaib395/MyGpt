"""Pre-RMSNorm Transformer decoder block."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.attention.causal_attention import CausalSelfAttention
from src.utils.config import ModelConfig
from .feed_forward import SwiGLUFFN
from .norm import RMSNorm


class TransformerBlock(nn.Module):
    """Single pre-norm decoder block with causal attention and SwiGLU FFN."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.attn = CausalSelfAttention(config)
        self.ffn_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.ffn = SwiGLUFFN(config.d_model, config.d_ff, dropout=config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        attn_out, present_kv = self.attn(
            self.attn_norm(x),
            cos,
            sin,
            past_kv=past_kv,
            use_cache=use_cache,
        )
        x = x + attn_out
        x = x + self.ffn(self.ffn_norm(x))
        return x, present_kv
