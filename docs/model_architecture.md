# Model Architecture

## Overview
This document outlines the architectural specification for the custom **MyGPT** Decoder-Only Transformer language model located in `ai_engine/src/`.

## Architectural Components
- **Embeddings (`ai_engine/src/embeddings/`)**: Maps input token IDs to dense vector representations combined with positional information.
- **Causal Self-Attention (`ai_engine/src/attention/`)**: Multi-head scaled dot-product attention with causal masking to ensure autoregressive generation.
- **Transformer Decoder Blocks (`ai_engine/src/transformer/`)**: Stacked layers combining pre-normalization, causal self-attention, residual connections, and position-wise feed-forward networks.
- **Language Model Head (`ai_engine/src/model/`)**: Final normalization layer and linear projection mapping hidden states to vocabulary logits.

## Experimentation
Prototyping and architecture verification are conducted in `ai_engine/notebooks/04_transformer_architecture.ipynb`.
