"""Unit tests for Step 3: RoPE, RMSNorm, SwiGLU, CausalSelfAttention, and MyGPTModel."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest

from src.utils.config import ModelConfig, load_config


HAS_TORCH = importlib.util.find_spec("torch") is not None
AI_ENGINE_ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(HAS_TORCH, "torch not installed in this environment")
class TestModelArchitecture(unittest.TestCase):
    def _tiny_config(self) -> ModelConfig:
        return ModelConfig(
            vocab_size=256,
            context_length=32,
            d_model=64,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,  # Also exercises Grouped-Query Attention (GQA)
            d_ff=176,
            dropout=0.0,
            tie_word_embeddings=True,
        )

    def test_parameter_count_matches_yaml_configs(self) -> None:
        from src.model import MyGPTModel

        for name in ("model_tiny.yaml", "model_small.yaml"):
            cfg = load_config(AI_ENGINE_ROOT / "configs" / name)
            model = MyGPTModel(cfg.model)
            self.assertEqual(model.count_parameters(), cfg.model.estimate_parameters())

    def test_forward_shapes_and_loss(self) -> None:
        import torch
        from src.model import MyGPTModel

        cfg = self._tiny_config()
        model = MyGPTModel(cfg)
        x = torch.randint(0, cfg.vocab_size, (2, 16))
        y = torch.randint(0, cfg.vocab_size, (2, 16))

        logits, loss = model(x, targets=y)
        self.assertEqual(logits.shape, (2, 16, cfg.vocab_size))
        self.assertIsNotNone(loss)
        assert loss is not None
        self.assertTrue(torch.isfinite(loss))

    def test_causal_mask_prevents_future_leakage(self) -> None:
        import torch
        from src.model import MyGPTModel

        cfg = self._tiny_config()
        model = MyGPTModel(cfg)
        model.eval()

        x1 = torch.randint(0, cfg.vocab_size, (1, 12))
        x2 = x1.clone()
        x2[0, 8:] = (x2[0, 8:] + 1) % cfg.vocab_size

        with torch.no_grad():
            logits1, _ = model(x1)
            logits2, _ = model(x2)

        # Positions 0..7 must be identical because future tokens 8..11 cannot affect them
        self.assertTrue(torch.allclose(logits1[:, :8, :], logits2[:, :8, :], atol=1e-5))
        self.assertFalse(torch.allclose(logits1[:, 8:, :], logits2[:, 8:, :], atol=1e-5))

    def test_kv_cache_matches_full_forward_and_generate(self) -> None:
        import torch
        from src.model import MyGPTModel

        cfg = self._tiny_config()
        model = MyGPTModel(cfg)
        model.eval()

        prompt = torch.randint(0, cfg.vocab_size, (1, 10))
        with torch.no_grad():
            full_logits, _ = model(prompt)

            prefix_logits, _, past_kvs = model(prompt[:, :9], use_cache=True)
            last_logits, _, _ = model(prompt[:, 9:10], past_key_values=past_kvs, use_cache=True)

        self.assertTrue(torch.allclose(full_logits[:, :9, :], prefix_logits, atol=1e-5))
        self.assertTrue(torch.allclose(full_logits[:, 9:10, :], last_logits, atol=1e-5))

        generated = model.generate(prompt[:, :4], max_new_tokens=5, temperature=0.0)
        self.assertEqual(generated.shape, (1, 9))


if __name__ == "__main__":
    unittest.main()
