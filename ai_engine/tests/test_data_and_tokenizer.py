"""Unit tests for Step 2: trilingual preprocessing, corpus builder, and Byte-Level BPE tokenizer."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from src.data.corpus_builder import build_trilingual_corpus
from src.data.dataset import write_tokenized_bin
from src.data.preprocessing import clean_text, deduplicate_texts, normalize_urdu_chars


HAS_TOKENIZERS = importlib.util.find_spec("tokenizers") is not None
HAS_NUMPY = importlib.util.find_spec("numpy") is not None


class TestPreprocessingAndCorpus(unittest.TestCase):
    def test_normalize_urdu_chars(self) -> None:
        arabic_variant = "كتاب اور يہاں على"
        normalized = normalize_urdu_chars(arabic_variant)
        self.assertIn("ک", normalized)
        self.assertIn("ی", normalized)
        self.assertNotIn("ك", normalized)
        self.assertNotIn("ي", normalized)

    def test_clean_text_strips_html_urls_and_short_docs(self) -> None:
        raw = "<p>Visit https://example.com for Urdu اردو خبر اور معلومات!</p>"
        cleaned = clean_text(raw, language="ur", min_chars=10)
        self.assertIsNotNone(cleaned)
        assert cleaned is not None
        self.assertNotIn("<p>", cleaned)
        self.assertNotIn("https://", cleaned)

        self.assertIsNone(clean_text("short", min_chars=20))

    def test_deduplicate_texts(self) -> None:
        items = ["hello world", "سلام دنیا", "hello world", "kya haal hai"]
        self.assertEqual(list(deduplicate_texts(items)), ["hello world", "سلام دنیا", "kya haal hai"])

    def test_build_trilingual_corpus_splits_and_balances(self) -> None:
        sources = {
            "en": [f"English sample document number {i} for LLM training." for i in range(15)],
            "ur": [f"اردو کا نمونہ جملہ نمبر {i} ماڈل کی تربیت کے لیے ہے۔" for i in range(15)],
            "roman_ur": [f"Roman Urdu ka jumla number {i} model ki training ke liye hai." for i in range(10)],
        }
        with tempfile.TemporaryDirectory() as tmp:
            stats = build_trilingual_corpus(
                sources,
                tmp,
                language_weights={"en": 0.4, "ur": 0.35, "roman_ur": 0.25},
                total_target_docs=20,
                val_split=0.1,
                min_chars=15,
                seed=42,
            )
            self.assertEqual(stats.total_docs, 20)
            self.assertEqual(stats.val_docs, 2)
            self.assertEqual(stats.train_docs, 18)
            self.assertTrue((Path(tmp) / "train.jsonl").is_file())
            self.assertTrue((Path(tmp) / "val.jsonl").is_file())


@unittest.skipUnless(HAS_TOKENIZERS, "tokenizers package not installed in this environment")
class TestMyGPTTokenizer(unittest.TestCase):
    def test_train_save_load_and_trilingual_roundtrip(self) -> None:
        from src.tokenizer.bpe_tokenizer import MyGPTTokenizer

        corpus = [
            "Large language models learn from diverse multilingual text.",
            "اردو زبان کی پروسیسنگ کے لیے اچھا ٹوکنائزر بہت ضروری ہے۔",
            "Roman Urdu mein baat cheet karna aam hai aur AI ko samajhna chahiye.",
        ] * 20

        tok = MyGPTTokenizer.train_from_iterator(
            corpus,
            vocab_size=600,
            min_frequency=1,
            show_progress=False,
        )
        self.assertIsNotNone(tok.bos_id)
        self.assertIsNotNone(tok.eos_id)

        with tempfile.TemporaryDirectory() as tmp:
            tok.save(tmp)
            loaded = MyGPTTokenizer.load(tmp)

            for sample in [
                "Hello MyGPT!",
                "میرا نام شعیب ہے اور یہ اردو ٹیسٹ ہے۔",
                "Mera naam Shoaib hai aur yeh Roman Urdu test hai.",
            ]:
                ids = loaded.encode(sample, add_bos=True, add_eos=True)
                self.assertEqual(ids[0], loaded.bos_id)
                self.assertEqual(ids[-1], loaded.eos_id)
                self.assertEqual(loaded.decode(ids, skip_special_tokens=True), sample)

            chat_str = loaded.format_chat(
                [
                    {"role": "system", "content": "You are MyGPT."},
                    {"role": "user", "content": "Kya haal hai?"},
                ],
                add_generation_prompt=True,
            )
            self.assertIn("<|system|>", chat_str)
            self.assertIn("<|user|>", chat_str)
            self.assertTrue(chat_str.endswith("<|assistant|>\n"))

            if HAS_NUMPY:
                jsonl_path = Path(tmp) / "train.jsonl"
                jsonl_path.write_text(
                    "\n".join(json.dumps({"text": line}, ensure_ascii=False) for line in corpus[:5]),
                    encoding="utf-8",
                )
                bin_path = Path(tmp) / "train.bin"
                n_tokens = write_tokenized_bin(jsonl_path, bin_path, loaded)
                self.assertGreater(n_tokens, 0)
                self.assertTrue(bin_path.is_file())


if __name__ == "__main__":
    unittest.main()
