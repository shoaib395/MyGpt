# MyGPT — AI Engine

The `ai_engine/` directory encapsulates all machine learning, natural language processing, and deep learning workflows required to build, train, evaluate, and serve the custom MyGPT Large Language Model using PyTorch.

---

## Folder Responsibilities

### `notebooks/`
Interactive Jupyter notebooks designed for experimentation and execution on Kaggle GPU environments:
- `01_environment_setup.ipynb` — Hardware verification, PyTorch GPU checks, and environment initialization.
- `02_data_preparation.ipynb` — Corpus loading, cleaning, filtering, deduplication, and train/validation splitting.
- `03_tokenizer_development.ipynb` — Custom tokenizer training, vocabulary construction, and encoding/decoding verification.
- `04_transformer_architecture.ipynb` — Prototyping embeddings, causal self-attention, feed-forward blocks, and decoder layers.
- `05_model_pretraining.ipynb` — Autoregressive language model pretraining loop, mixed-precision training, and checkpointing on Kaggle GPU.
- `06_model_evaluation.ipynb` — Perplexity computation, validation loss analysis, and benchmark evaluation.
- `07_model_testing.ipynb` — Interactive prompt completion, sampling strategies (temperature, top-k, top-p), and qualitative testing.

### `src/`
Reusable, modular Python packages extracted from research notebooks for clean engineering and backend integration:
- `data/` — Dataset classes, data loaders, streaming iterators, and preprocessing utilities.
- `tokenizer/` — Custom tokenizer implementation, vocabulary management, and special token handling.
- `embeddings/` — Token embeddings and positional encoding modules (sinusoidal, learned, or rotary).
- `attention/` — Scaled dot-product causal self-attention and multi-head attention modules.
- `transformer/` — Transformer decoder blocks, layer normalization, and residual connections.
- `model/` — Complete GPT language model assembly, weight initialization, and configuration classes.
- `training/` — Trainer classes, learning rate schedulers, loss functions, and checkpoint managers.
- `evaluation/` — Evaluation metrics, perplexity calculators, and validation runners.
- `inference/` — Text generation pipelines, KV-caching, and decoding strategies for API serving.
- `utils/` — Logging, device management, reproducibility seeds, and file I/O helpers.

### Artifact & Support Directories
- `datasets/` — Local storage for raw and tokenized datasets (excluded from Git).
- `checkpoints/` — Intermediate model and optimizer checkpoints saved during training runs (excluded from Git).
- `saved_models/` — Final exported model weights and tokenizer files consumed by the Backend service (excluded from Git).
- `configs/` — YAML/JSON hyperparameter and model size configuration files.
- `logs/` — Training logs and metric histories (excluded from Git).
- `tests/` — Unit tests verifying module shapes, tokenizer determinism, and inference pipelines.
