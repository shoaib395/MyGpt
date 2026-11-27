# Tokenizer Design

## Overview
This document describes the design of the custom tokenizer used by **MyGPT**, located in `ai_engine/src/tokenizer/` and developed interactively in `ai_engine/notebooks/03_tokenizer_development.ipynb`.

## Responsibilities
- **Vocabulary Construction**: Building subword/token vocabularies from prepared training corpora.
- **Special Tokens**: Managing structural tokens (padding, unknown, beginning-of-sequence, end-of-sequence, and chat turn delimiters).
- **Encoding & Decoding**: Converting raw text strings to integer token sequences and reconstructing text from generated token IDs.
- **Serialization**: Saving and loading trained tokenizer artifacts in `ai_engine/saved_models/` for consistent use across training and backend inference.
