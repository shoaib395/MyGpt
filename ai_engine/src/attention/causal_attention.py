"""Multi-Head / Grouped-Query Causal Self-Attention with RoPE and KV-cache."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.embeddings.rope import apply_rotary_emb
from src.utils.config import ModelConfig


class CausalSelfAttention(nn.Module):
    """Causal self-attention supporting MHA, GQA, SDPA, and KV-caching."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        config.validate()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.n_rep = self.n_heads // self.n_kv_heads
        self.dropout_p = config.dropout

        self.q_proj = nn.Linear(config.d_model, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, config.d_model, bias=False)
        self.resid_dropout = nn.Dropout(config.dropout) if config.dropout > 0.0 else nn.Identity()

    def _repeat_kv(self, x: torch.Tensor) -> torch.Tensor:
        if self.n_rep == 1:
            return x
        bsz, n_kv, seq_len, head_dim = x.shape
        return (
            x.unsqueeze(2)
            .expand(bsz, n_kv, self.n_rep, seq_len, head_dim)
            .reshape(bsz, n_kv * self.n_rep, seq_len, head_dim)
        )

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        bsz, seq_len, _ = x.shape

        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rotary_emb(q, cos, sin)
        k = apply_rotary_emb(k, cos, sin)

        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat((past_k, k), dim=2)
            v = torch.cat((past_v, v), dim=2)

        present_kv = (k, v) if use_cache else None

        k_rep = self._repeat_kv(k)
        v_rep = self._repeat_kv(v)

        dropout_p = self.dropout_p if self.training else 0.0
        if past_kv is None:
            attn_out = F.scaled_dot_product_attention(
                q,
                k_rep,
                v_rep,
                attn_mask=None,
                dropout_p=dropout_p,
                is_causal=True,
            )
        else:
            # Explicit attention when decoding with a KV-cache (q_len <= kv_len)
            kv_len = k_rep.size(2)
            scores = torch.matmul(q, k_rep.transpose(-2, -1)) / math.sqrt(self.head_dim)
            if seq_len > 1:
                causal_mask = torch.triu(
                    torch.full((seq_len, kv_len), float("-inf"), device=x.device, dtype=scores.dtype),
                    diagonal=kv_len - seq_len + 1,
                )
                scores = scores + causal_mask
            probs = F.softmax(scores.float(), dim=-1).to(q.dtype)
            if dropout_p > 0.0:
                probs = F.dropout(probs, p=dropout_p, training=self.training)
            attn_out = torch.matmul(probs, v_rep)

        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.head_dim)
        return self.resid_dropout(self.o_proj(attn_out)), present_kv
