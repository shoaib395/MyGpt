"""Unit tests for ai_engine/src/utils modules."""

from __future__ import annotations

from pathlib import Path
import json
import os
import tempfile
import unittest
from unittest.mock import patch

from src.utils.config import (
    DataConfig,
    ModelConfig,
    find_ai_engine_root,
    load_config,
)
from src.utils.device import DeviceInfo, is_kaggle_environment
from src.utils.logger import setup_logger
from src.utils.seed import set_seed


AI_ENGINE_ROOT = Path(__file__).resolve().parents[1]


class TestConfig(unittest.TestCase):
    def test_load_tiny_and_small_configs(self) -> None:
        tiny = load_config(AI_ENGINE_ROOT / "configs" / "model_tiny.yaml")
        small = load_config(AI_ENGINE_ROOT / "configs" / "model_small.yaml")

        self.assertEqual(tiny.model.vocab_size, tiny.tokenizer.vocab_size)
        self.assertEqual(small.model.vocab_size, small.tokenizer.vocab_size)
        self.assertGreater(small.model.estimate_parameters(), tiny.model.estimate_parameters())
        self.assertEqual(small.data.languages, ["en", "ur", "roman_ur"])

    def test_load_config_with_overrides(self) -> None:
        cfg = load_config(
            "configs/model_tiny.yaml",
            overrides={"training": {"batch_size": 8, "max_steps": 50}},
        )
        self.assertEqual(cfg.training.batch_size, 8)
        self.assertEqual(cfg.training.max_steps, 50)

    def test_invalid_model_heads_raises(self) -> None:
        with self.assertRaises(ValueError):
            ModelConfig(d_model=256, n_heads=5).validate()

    def test_invalid_language_weights_raises(self) -> None:
        with self.assertRaises(ValueError):
            DataConfig(
                languages=["en", "ur"],
                language_weights={"en": 0.5, "ur": 0.2},
            ).validate()

    def test_find_ai_engine_root_from_notebooks(self) -> None:
        found = find_ai_engine_root(AI_ENGINE_ROOT / "notebooks")
        self.assertEqual(found, AI_ENGINE_ROOT)

    def test_paths_resolve_creates_directories(self) -> None:
        cfg = load_config(AI_ENGINE_ROOT / "configs" / "model_tiny.yaml")
        with tempfile.TemporaryDirectory() as tmp:
            resolved = cfg.paths.resolve(base_dir=tmp, ensure_exists=True)
            for path in resolved.values():
                self.assertTrue(path.is_dir())


class TestSeedAndLogger(unittest.TestCase):
    def test_set_seed_reproducible(self) -> None:
        import random

        set_seed(123)
        seq1 = [random.randint(0, 1000) for _ in range(5)]
        set_seed(123)
        seq2 = [random.randint(0, 1000) for _ in range(5)]
        self.assertEqual(seq1, seq2)

    def test_setup_logger_utf8_urdu_and_no_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "test.log"
            logger1 = setup_logger("mygpt.test", log_file=log_path)
            logger1.info("Urdu test: السلام علیکم | Roman Urdu: kya haal hai")
            logger2 = setup_logger("mygpt.test", log_file=log_path)
            self.assertEqual(len(logger2.handlers), 2)
            # Close handlers before TemporaryDirectory cleanup on Windows
            for handler in list(logger2.handlers):
                handler.close()
                logger2.removeHandler(handler)

            content = log_path.read_text(encoding="utf-8")
            self.assertIn("السلام علیکم", content)
            self.assertIn("kya haal hai", content)

    def test_load_json_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "tiny.json"
            cfg_path.write_text(
                json.dumps({"experiment": {"name": "json-test"}}),
                encoding="utf-8",
            )
            cfg = load_config(cfg_path)
            self.assertEqual(cfg.experiment.name, "json-test")


class TestDevice(unittest.TestCase):
    def test_device_info_summary_formats(self) -> None:
        cpu_info = DeviceInfo(
            device_str="cpu",
            device_type="cpu",
            gpu_count=0,
            gpu_names=(),
            total_vram_gb=(),
            is_kaggle=False,
            supports_fp16=False,
            supports_bf16=False,
            recommended_precision="fp32",
        )
        self.assertIn("Device: CPU", cpu_info.summary())

        gpu_info = DeviceInfo(
            device_str="cuda:0",
            device_type="cuda",
            gpu_count=2,
            gpu_names=("Tesla T4", "Tesla T4"),
            total_vram_gb=(14.74, 14.74),
            is_kaggle=True,
            supports_fp16=True,
            supports_bf16=False,
            recommended_precision="fp16",
        )
        summary = gpu_info.summary()
        self.assertIn("[Kaggle]", summary)
        self.assertIn("Tesla T4", summary)
        self.assertIn("fp16", summary)

    def test_is_kaggle_environment_env_var(self) -> None:
        with patch.dict(os.environ, {"KAGGLE_KERNEL_RUN_TYPE": "Interactive"}):
            self.assertTrue(is_kaggle_environment())


if __name__ == "__main__":
    unittest.main()
