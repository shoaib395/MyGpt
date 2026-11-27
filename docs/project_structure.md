# Project Structure Documentation

## Monorepo Layout Responsibilities

### `ai_engine/`
- `notebooks/`: Sequential Jupyter notebooks (`01` to `07`) for interactive workflows and Kaggle GPU training.
- `src/data/`: Dataset ingestion, preprocessing, and PyTorch `Dataset`/`DataLoader` modules.
- `src/tokenizer/`: Custom tokenization algorithms and vocabulary serialization.
- `src/embeddings/`: Token and positional embedding layers.
- `src/attention/`: Multi-head causal self-attention mechanisms.
- `src/transformer/`: Decoder blocks, feed-forward networks, and normalization layers.
- `src/model/`: Full GPT model assembly and configuration definitions.
- `src/training/`: Training loops, optimizers, schedulers, and checkpoint handlers.
- `src/evaluation/`: Validation metrics and perplexity evaluation modules.
- `src/inference/`: Autoregressive text generation and sampling modules.
- `src/utils/`: Common utilities for logging, seeding, and configuration management.
- `datasets/`, `checkpoints/`, `saved_models/`, `configs/`, `logs/`, `tests/`: Storage and verification directories.

### `backend/`
- `app/api/v1/endpoints/`: Modular route controllers (`auth`, `chat`, `conversations`, `messages`, `users`, `models`).
- `app/api/v1/router.py`: Central API router aggregating all v1 endpoints.
- `app/core/`: Environment config, security settings, and constants.
- `app/database/`: Database session factories and connection management.
- `app/models/`: SQLAlchemy ORM table definitions.
- `app/schemas/`: Pydantic data validation schemas.
- `app/services/`: Core business logic and AI model service orchestration.
- `app/repositories/`: Database CRUD operations.
- `app/middleware/`: Cross-cutting HTTP middleware.
- `app/utils/`: Shared helper functions.

### `frontend/mygpt-react/`
- `src/components/`: Grouped UI components (`common`, `chat`, `sidebar`, `layout`, `ui`).
- `src/pages/`: Route-level pages (`Login`, `Register`, `Dashboard`, `Chat`, `Settings`).
- `src/services/`, `hooks/`, `context/`, `routes/`, `types/`, `utils/`: Client state, networking, routing, and TypeScript definitions.

### `infrastructure/`
- `docker/`, `deployment/`, `scripts/`, `monitoring/`: Container, deployment, automation, and observability assets.
