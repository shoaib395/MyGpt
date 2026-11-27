"""Custom Byte-Level BPE tokenizer for Urdu, English, and Roman Urdu."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Sequence

from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers


DEFAULT_SPECIAL_TOKENS = [
    "<|pad|>",
    "<|unk|>",
    "<|bos|>",
    "<|eos|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
]


def _get_normalizer(name: str):
    norm_map = {
        "NFC": normalizers.NFC(),
        "NFKC": normalizers.NFKC(),
        "NFD": normalizers.NFD(),
        "NFKD": normalizers.NFKD(),
    }
    if not name or name.lower() == "none":
        return None
    if name not in norm_map:
        raise ValueError(f"Unsupported unicode normalization: {name!r}")
    return norm_map[name]


class MyGPTTokenizer:
    """Byte-Level BPE tokenizer with UTF-8 lossless encoding and chat formatting."""

    def __init__(
        self,
        tokenizer: Tokenizer,
        special_tokens: Sequence[str] = DEFAULT_SPECIAL_TOKENS,
    ) -> None:
        self._tokenizer = tokenizer
        self.special_tokens = list(special_tokens)

    @classmethod
    def train_from_iterator(
        cls,
        texts: Iterable[str],
        *,
        vocab_size: int = 32000,
        min_frequency: int = 2,
        special_tokens: Sequence[str] = DEFAULT_SPECIAL_TOKENS,
        unicode_normalization: str = "NFC",
        show_progress: bool = True,
    ) -> "MyGPTTokenizer":
        """Train a fresh Byte-Level BPE tokenizer from an iterator of text strings."""
        special_list = list(special_tokens)
        unk_token = "<|unk|>" if "<|unk|>" in special_list else special_list[0]

        tok = Tokenizer(models.BPE(unk_token=unk_token))
        normalizer = _get_normalizer(unicode_normalization)
        if normalizer is not None:
            tok.normalizer = normalizer

        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()

        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=special_list,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=show_progress,
        )
        tok.train_from_iterator(texts, trainer=trainer)
        return cls(tok, special_tokens=special_list)

    @classmethod
    def train_from_jsonl(
        cls,
        jsonl_paths: Sequence[str | Path],
        *,
        text_key: str = "text",
        vocab_size: int = 32000,
        min_frequency: int = 2,
        special_tokens: Sequence[str] = DEFAULT_SPECIAL_TOKENS,
        unicode_normalization: str = "NFC",
        show_progress: bool = True,
    ) -> "MyGPTTokenizer":
        """Train a Byte-Level BPE tokenizer from one or more JSONL corpus files."""

        def _iter_texts():
            for path in jsonl_paths:
                with Path(path).open("r", encoding="utf-8") as handle:
                    for line in handle:
                        line = line.strip()
                        if not line:
                            continue
                        row = json.loads(line)
                        val = row.get(text_key)
                        if isinstance(val, str) and val:
                            yield val

        return cls.train_from_iterator(
            _iter_texts(),
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=special_tokens,
            unicode_normalization=unicode_normalization,
            show_progress=show_progress,
        )

    @property
    def vocab_size(self) -> int:
        return self._tokenizer.get_vocab_size()

    def token_to_id(self, token: str) -> int | None:
        return self._tokenizer.token_to_id(token)

    @property
    def pad_id(self) -> int | None:
        return self.token_to_id("<|pad|>")

    @property
    def unk_id(self) -> int | None:
        return self.token_to_id("<|unk|>")

    @property
    def bos_id(self) -> int | None:
        return self.token_to_id("<|bos|>")

    @property
    def eos_id(self) -> int | None:
        return self.token_to_id("<|eos|>")

    def encode(
        self,
        text: str,
        *,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        """Encode a string into token IDs."""
        ids = self._tokenizer.encode(text).ids
        if add_bos and self.bos_id is not None:
            ids = [self.bos_id, *ids]
        if add_eos and self.eos_id is not None:
            ids = [*ids, self.eos_id]
        return ids

    def encode_batch(self, texts: Sequence[str]) -> list[list[int]]:
        """Batch-encode multiple strings."""
        return [enc.ids for enc in self._tokenizer.encode_batch(list(texts))]

    def decode(self, ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
        """Decode token IDs back into a UTF-8 string."""
        return self._tokenizer.decode(list(ids), skip_special_tokens=skip_special_tokens)

    @staticmethod
    def format_chat(messages: Sequence[dict[str, str]], add_generation_prompt: bool = False) -> str:
        """Format multi-turn chat messages using MyGPT special turn delimiters."""
        role_tokens = {
            "system": "<|system|>",
            "user": "<|user|>",
            "assistant": "<|assistant|>",
        }
        parts: list[str] = []
        for msg in messages:
            role = msg.get("role", "user").lower()
            token = role_tokens.get(role, "<|user|>")
            content = msg.get("content", "").strip()
            parts.append(f"{token}\n{content}<|eos|>")
        if add_generation_prompt:
            parts.append("<|assistant|>\n")
        return "\n".join(parts)

    def save(self, output_dir: str | Path) -> Path:
        """Save tokenizer.json and metadata into ``output_dir``."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        tok_file = out / "tokenizer.json"
        self._tokenizer.save(str(tok_file))
        meta = {
            "vocab_size": self.vocab_size,
            "special_tokens": self.special_tokens,
        }
        (out / "tokenizer_meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return tok_file

    @classmethod
    def load(cls, model_dir: str | Path) -> "MyGPTTokenizer":
        """Load a saved MyGPTTokenizer from ``model_dir``."""
        dir_path = Path(model_dir)
        tok_file = dir_path / "tokenizer.json"
        if not tok_file.is_file():
            raise FileNotFoundError(f"Tokenizer file not found: {tok_file}")

        tok = Tokenizer.from_file(str(tok_file))
        meta_file = dir_path / "tokenizer_meta.json"
        special_tokens = DEFAULT_SPECIAL_TOKENS
        if meta_file.is_file():
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            special_tokens = meta.get("special_tokens", DEFAULT_SPECIAL_TOKENS)
        return cls(tok, special_tokens=special_tokens)
