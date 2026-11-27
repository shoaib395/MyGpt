"""Text cleaning, Urdu script normalization, and deduplication utilities."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from typing import Iterable, Iterator


# Common Arabic -> Urdu character mappings for consistent Perso-Arabic script
URDU_CHAR_MAP = str.maketrans(
    {
        "\u0643": "\u06a9",  # Arabic Kaf (ك) -> Urdu Keheh (ک)
        "\u064a": "\u06cc",  # Arabic Yeh (ي) -> Urdu Farsi Yeh (ی)
        "\u0649": "\u06cc",  # Arabic Alef Maksura (ى) -> Urdu Farsi Yeh (ی)
        "\u06c0": "\u06c1",  # Heh with Yeh above (ۀ) -> Heh Goal (ہ)
        "\u06be": "\u06be",  # Keep Doachashmee Heh (ھ) intact
        "\u0629": "\u06c1",  # Teh Marbuta (ة) -> Heh Goal (ہ)
    }
)

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_MULTI_SPACE_RE = re.compile(r"[ \t\r\f\v]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
# Strip invisible control chars except newline (\n), tab (\t), and ZWNJ (\u200c)
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b\u200d\ufeff]")


def normalize_urdu_chars(text: str) -> str:
    """Standardize common Arabic variants to canonical Urdu Unicode codepoints."""
    return text.translate(URDU_CHAR_MAP)


def clean_text(
    text: str,
    *,
    language: str | None = None,
    unicode_norm: str = "NFC",
    strip_urls: bool = True,
    strip_html: bool = True,
    min_chars: int = 20,
    max_chars: int = 20000,
) -> str | None:
    """Clean and normalize a single document for pretraining.

    Returns ``None`` if the cleaned document falls outside length bounds.
    """
    if not text or not isinstance(text, str):
        return None

    if unicode_norm and unicode_norm.lower() != "none":
        text = unicodedata.normalize(unicode_norm, text)

    text = _CONTROL_RE.sub("", text)

    if strip_html:
        text = _HTML_TAG_RE.sub(" ", text)
    if strip_urls:
        text = _URL_RE.sub("", text)

    if language == "ur":
        text = normalize_urdu_chars(text)

    # Normalize horizontal whitespace line-by-line while preserving paragraph breaks
    lines = [_MULTI_SPACE_RE.sub(" ", line).strip() for line in text.splitlines()]
    text = "\n".join(line for line in lines if line)
    text = _MULTI_NEWLINE_RE.sub("\n\n", text).strip()

    if len(text) < min_chars or len(text) > max_chars:
        return None
    return text


def deduplicate_texts(texts: Iterable[str]) -> Iterator[str]:
    """Yield unique texts preserving order using SHA-256 content hashes."""
    seen: set[str] = set()
    for text in texts:
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if digest not in seen:
            seen.add(digest)
            yield text
