"""Trilingual (English, Urdu, Roman Urdu) corpus builder and train/val splitter."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import random
from typing import Iterable, Iterator

from .preprocessing import clean_text, deduplicate_texts


@dataclass
class CorpusStats:
    counts: dict[str, int]
    total_docs: int
    train_docs: int
    val_docs: int


def iter_hf_dataset_texts(
    dataset_name: str,
    *,
    config_name: str | None = None,
    split: str = "train",
    text_column: str = "text",
    limit: int | None = None,
) -> Iterator[str]:
    """Stream text documents from a HuggingFace dataset without full download."""
    from datasets import load_dataset

    ds = load_dataset(
        dataset_name,
        name=config_name,
        split=split,
        streaming=True,
    )
    yielded = 0
    for row in ds:
        value = row.get(text_column)
        if isinstance(value, str) and value.strip():
            yield value
            yielded += 1
            if limit is not None and yielded >= limit:
                break


def iter_local_texts(path: str | Path, text_key: str = "text") -> Iterator[str]:
    """Read documents from a local ``.txt`` (blank-line/line separated) or ``.jsonl`` file."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Corpus file not found: {file_path}")

    with file_path.open("r", encoding="utf-8") as handle:
        if file_path.suffix.lower() == ".jsonl":
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                val = obj.get(text_key)
                if isinstance(val, str) and val.strip():
                    yield val
        else:
            for line in handle:
                line = line.strip()
                if line:
                    yield line


def build_trilingual_corpus(
    language_sources: dict[str, Iterable[str]],
    output_dir: str | Path,
    *,
    language_weights: dict[str, float] | None = None,
    total_target_docs: int | None = None,
    val_split: float = 0.02,
    unicode_norm: str = "NFC",
    min_chars: int = 20,
    seed: int = 42,
) -> CorpusStats:
    """Clean, deduplicate, balance, and split trilingual documents into train/val JSONL."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    cleaned_by_lang: dict[str, list[str]] = {}
    for lang, raw_iter in language_sources.items():
        cleaned = (
            doc
            for raw in raw_iter
            if (
                doc := clean_text(
                    raw,
                    language=lang,
                    unicode_norm=unicode_norm,
                    min_chars=min_chars,
                )
            )
            is not None
        )
        cleaned_by_lang[lang] = list(deduplicate_texts(cleaned))

    rng = random.Random(seed)
    combined: list[dict[str, str]] = []

    if language_weights and total_target_docs:
        for lang, docs in cleaned_by_lang.items():
            if not docs:
                continue
            target = max(1, int(round(total_target_docs * language_weights.get(lang, 0.0))))
            if len(docs) >= target:
                sampled = rng.sample(docs, target)
            else:
                # Upsample smaller corpora (e.g., Roman Urdu) up to target weight
                sampled = [rng.choice(docs) for _ in range(target)]
            combined.extend({"language": lang, "text": doc} for doc in sampled)
    else:
        for lang, docs in cleaned_by_lang.items():
            combined.extend({"language": lang, "text": doc} for doc in docs)

    rng.shuffle(combined)

    val_count = max(1, int(len(combined) * val_split)) if len(combined) > 1 else 0
    val_docs = combined[:val_count]
    train_docs = combined[val_count:]

    _write_jsonl(out_path / "train.jsonl", train_docs)
    _write_jsonl(out_path / "val.jsonl", val_docs)

    counts = {lang: len(docs) for lang, docs in cleaned_by_lang.items()}
    return CorpusStats(
        counts=counts,
        total_docs=len(combined),
        train_docs=len(train_docs),
        val_docs=len(val_docs),
    )


def _write_jsonl(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
