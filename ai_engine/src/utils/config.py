"""Configuration dataclasses, YAML loader, validation, and path resolution."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any
import math


VALID_PRECISIONS = {"fp32", "fp16", "bf16"}
VALID_NORMALIZATIONS = {"NFC", "NFKC", "NFD", "NFKD", "none"}


def find_ai_engine_root(start_path: str | Path | None = None) -> Path:
    """Locate the ``ai_engine`` directory from a starting path or cwd.

    Works whether executed from the repo root, ``ai_engine/``, or
    ``ai_engine/notebooks/``.
    """
    origin = Path(start_path or Path.cwd()).resolve()
    candidates = [origin, *origin.parents]

    for candidate in candidates:
        if candidate.name == "ai_engine" and (candidate / "configs").is_dir():
            return candidate
        nested = candidate / "ai_engine"
        if nested.is_dir() and (nested / "configs").is_dir():
            return nested

    # Fallback to module location: ai_engine/src/utils/config.py -> ai_engine
    return Path(__file__).resolve().parents[2]


@dataclass
class ExperimentConfig:
    name: str
    seed: int = 42
    description: str = ""


@dataclass
class ModelConfig:
    architecture: str = "llama_style_decoder"
    vocab_size: int = 32000
    context_length: int = 512
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    n_kv_heads: int = 8
    d_ff: int = 1408
    norm_eps: float = 1.0e-5
    rope_theta: float = 10000.0
    dropout: float = 0.0
    tie_word_embeddings: bool = True

    def validate(self) -> None:
        if self.vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {self.vocab_size}")
        if self.context_length <= 0:
            raise ValueError(f"context_length must be positive, got {self.context_length}")
        if self.d_model <= 0 or self.n_heads <= 0 or self.n_layers <= 0:
            raise ValueError("d_model, n_heads, and n_layers must all be positive")
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if self.n_kv_heads <= 0 or self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})"
            )
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"dropout must be in [0.0, 1.0), got {self.dropout}")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def estimate_parameters(self) -> int:
        """Estimate total trainable parameter count for the LLaMA-style decoder."""
        embed_params = self.vocab_size * self.d_model
        kv_dim = self.n_kv_heads * self.head_dim

        # Attention projections (Q, K, V, O) + SwiGLU FFN (gate, up, down) + 2 RMSNorms
        attn_params = (self.d_model * self.d_model) + (2 * self.d_model * kv_dim) + (self.d_model * self.d_model)
        ffn_params = 3 * self.d_model * self.d_ff
        norm_params = 2 * self.d_model
        per_layer = attn_params + ffn_params + norm_params

        final_norm = self.d_model
        lm_head = 0 if self.tie_word_embeddings else embed_params
        return embed_params + (self.n_layers * per_layer) + final_norm + lm_head


@dataclass
class TokenizerConfig:
    type: str = "byte_level_bpe"
    vocab_size: int = 32000
    min_frequency: int = 2
    unicode_normalization: str = "NFC"
    special_tokens: list[str] = field(
        default_factory=lambda: [
            "<|pad|>",
            "<|unk|>",
            "<|bos|>",
            "<|eos|>",
            "<|system|>",
            "<|user|>",
            "<|assistant|>",
        ]
    )

    def validate(self) -> None:
        if self.vocab_size <= len(self.special_tokens):
            raise ValueError("tokenizer.vocab_size must exceed the number of special_tokens")
        if self.unicode_normalization not in VALID_NORMALIZATIONS:
            raise ValueError(
                f"unicode_normalization must be one of {sorted(VALID_NORMALIZATIONS)}, "
                f"got {self.unicode_normalization!r}"
            )


@dataclass
class DataConfig:
    languages: list[str] = field(default_factory=lambda: ["en", "ur", "roman_ur"])
    language_weights: dict[str, float] = field(
        default_factory=lambda: {"en": 0.40, "ur": 0.35, "roman_ur": 0.25}
    )
    val_split: float = 0.02
    num_workers: int = 2

    def validate(self) -> None:
        if not self.languages:
            raise ValueError("data.languages cannot be empty")
        missing = [lang for lang in self.languages if lang not in self.language_weights]
        if missing:
            raise ValueError(f"Missing language_weights for: {missing}")
        total_weight = sum(self.language_weights[lang] for lang in self.languages)
        if not math.isclose(total_weight, 1.0, rel_tol=1e-3, abs_tol=1e-3):
            raise ValueError(f"data.language_weights must sum to 1.0, got {total_weight:.4f}")
        if not 0.0 < self.val_split < 0.5:
            raise ValueError(f"data.val_split must be between 0 and 0.5, got {self.val_split}")


@dataclass
class TrainingConfig:
    batch_size: int = 16
    gradient_accumulation_steps: int = 8
    learning_rate: float = 3.0e-4
    min_learning_rate: float = 3.0e-5
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    warmup_steps: int = 500
    max_steps: int = 20000
    eval_interval: int = 500
    save_interval: int = 1000
    log_interval: int = 25
    mixed_precision: str = "fp16"

    def validate(self) -> None:
        if self.batch_size <= 0 or self.gradient_accumulation_steps <= 0:
            raise ValueError("batch_size and gradient_accumulation_steps must be positive")
        if self.learning_rate <= 0 or self.min_learning_rate < 0:
            raise ValueError("Invalid learning rate bounds")
        if self.mixed_precision not in VALID_PRECISIONS:
            raise ValueError(
                f"mixed_precision must be one of {sorted(VALID_PRECISIONS)}, "
                f"got {self.mixed_precision!r}"
            )


@dataclass
class PathsConfig:
    datasets_dir: str = "datasets"
    checkpoints_dir: str = "checkpoints"
    saved_models_dir: str = "saved_models"
    logs_dir: str = "logs"

    def resolve(self, base_dir: str | Path | None = None, ensure_exists: bool = False) -> dict[str, Path]:
        """Resolve configured directories relative to ``ai_engine`` root."""
        root = Path(base_dir).resolve() if base_dir else find_ai_engine_root()
        resolved = {
            "datasets_dir": (root / self.datasets_dir).resolve(),
            "checkpoints_dir": (root / self.checkpoints_dir).resolve(),
            "saved_models_dir": (root / self.saved_models_dir).resolve(),
            "logs_dir": (root / self.logs_dir).resolve(),
        }
        if ensure_exists:
            for path in resolved.values():
                path.mkdir(parents=True, exist_ok=True)
        return resolved


@dataclass
class ProjectConfig:
    experiment: ExperimentConfig
    model: ModelConfig
    tokenizer: TokenizerConfig
    data: DataConfig
    training: TrainingConfig
    paths: PathsConfig

    def validate(self) -> None:
        self.model.validate()
        self.tokenizer.validate()
        self.data.validate()
        self.training.validate()
        if self.model.vocab_size != self.tokenizer.vocab_size:
            raise ValueError(
                f"model.vocab_size ({self.model.vocab_size}) must match "
                f"tokenizer.vocab_size ({self.tokenizer.vocab_size})"
            )


def _deep_merge(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(
    config_path: str | Path,
    overrides: dict[str, Any] | None = None,
) -> ProjectConfig:
    """Load, validate, and return a structured :class:`ProjectConfig` from YAML."""
    path = Path(config_path)
    if not path.is_absolute() and not path.exists():
        path = find_ai_engine_root() / path
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        if path.suffix.lower() == ".json":
            raw: dict[str, Any] = json.load(handle) or {}
        else:
            import yaml

            raw = yaml.safe_load(handle) or {}

    if overrides:
        raw = _deep_merge(raw, overrides)

    cfg = ProjectConfig(
        experiment=ExperimentConfig(**raw.get("experiment", {"name": "mygpt"})),
        model=ModelConfig(**raw.get("model", {})),
        tokenizer=TokenizerConfig(**raw.get("tokenizer", {})),
        data=DataConfig(**raw.get("data", {})),
        training=TrainingConfig(**raw.get("training", {})),
        paths=PathsConfig(**raw.get("paths", {})),
    )
    cfg.validate()
    return cfg
