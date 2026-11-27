"""Complete MyGPT LLaMA-style Decoder Language Model."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.embeddings.rope import precompute_rope_freqs
from src.embeddings.token_embedding import TokenEmbedding
from src.transformer.decoder_block import TransformerBlock
from src.transformer.norm import RMSNorm
from src.utils.config import ModelConfig


class MyGPTModel(nn.Module):
    """Autoregressive Transformer decoder with RoPE, RMSNorm, SwiGLU, and KV-cache."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        config.validate()
        self.config = config

        self.tok_emb = TokenEmbedding(
            vocab_size=config.vocab_size,
            d_model=config.d_model,
            dropout=config.dropout,
        )
        self.layers = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_layers)]
        )
        self.norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        if config.tie_word_embeddings:
            self.lm_head.weight = self.tok_emb.embedding.weight

        cos, sin = precompute_rope_freqs(
            head_dim=config.head_dim,
            max_seq_len=config.context_length,
            theta=config.rope_theta,
        )
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        # Scale residual output projections by 1/sqrt(2 * n_layers) for deep stability
        resid_std = 0.02 / math.sqrt(2 * config.n_layers)
        for layer in self.layers:
            nn.init.normal_(layer.attn.o_proj.weight, mean=0.0, std=resid_std)
            nn.init.normal_(layer.ffn.down_proj.weight, mean=0.0, std=resid_std)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def count_parameters(self, trainable_only: bool = True) -> int:
        """Return total (or trainable) parameter count, counting tied weights once."""
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        *,
        past_key_values: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None] | tuple[torch.Tensor, torch.Tensor | None, list[tuple[torch.Tensor, torch.Tensor]]]:
        _, seq_len = input_ids.shape
        past_len = past_key_values[0][0].size(2) if past_key_values is not None else 0

        if past_len + seq_len > self.config.context_length:
            raise ValueError(
                f"Sequence length ({past_len + seq_len}) exceeds "
                f"context_length ({self.config.context_length})"
            )

        cos = self.rope_cos[past_len : past_len + seq_len]
        sin = self.rope_sin[past_len : past_len + seq_len]

        x = self.tok_emb(input_ids)
        present_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []

        for idx, layer in enumerate(self.layers):
            past_kv = past_key_values[idx] if past_key_values is not None else None
            x, present_kv = layer(x, cos, sin, past_kv=past_kv, use_cache=use_cache)
            if use_cache and present_kv is not None:
                present_kvs.append(present_kv)

        x = self.norm(x)
        logits = self.lm_head(x)

        loss: torch.Tensor | None = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-100,
            )

        if use_cache:
            return logits, loss, present_kvs
        return logits, loss

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        *,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        eos_token_id: int | None = None,
    ) -> torch.Tensor:
        """Autoregressively generate tokens using KV-caching."""
        was_training = self.training
        self.eval()
        idx = input_ids
        past_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None = None

        for _ in range(max_new_tokens):
            if idx.size(1) >= self.config.context_length and past_kvs is not None:
                # Reset cache with a sliding window if prompt + generation reaches context_length
                idx_cond = idx[:, -(self.config.context_length - 1) :]
                past_kvs = None
            elif past_kvs is None:
                idx_cond = idx[:, -self.config.context_length :]
            else:
                idx_cond = idx[:, -1:]

            logits, _, past_kvs = self(idx_cond, past_key_values=past_kvs, use_cache=True)
            next_logits = logits[:, -1, :]

            if temperature <= 0.0:
                next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                scaled = next_logits / temperature
                if top_k is not None and top_k > 0:
                    v, _ = torch.topk(scaled, min(top_k, scaled.size(-1)))
                    scaled = scaled.masked_fill(scaled < v[:, [-1]], float("-inf"))
                if top_p is not None and 0.0 < top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(scaled, descending=True)
                    cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    remove_mask = cum_probs > top_p
                    remove_mask[..., 1:] = remove_mask[..., :-1].clone()
                    remove_mask[..., 0] = False
                    indices_to_remove = remove_mask.scatter(1, sorted_indices, remove_mask)
                    scaled = scaled.masked_fill(indices_to_remove, float("-inf"))

                probs = F.softmax(scaled, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            idx = torch.cat((idx, next_token), dim=1)
            if eos_token_id is not None and torch.all(next_token == eos_token_id):
                break

        if was_training:
            self.train()
        return idx
