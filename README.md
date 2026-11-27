# MyGPT

**MyGPT** is a modular, full-stack ChatGPT-like conversational AI platform powered by a custom-built Large Language Model (LLM) trained from scratch using PyTorch and a custom Transformer architecture.

---

## Architecture Overview

The repository is organized as a clean, multi-tier monorepo separating four core domains:

1. **`ai_engine/`** — Custom LLM research, Kaggle training notebooks, custom tokenizer, Transformer architecture modules, training/evaluation pipelines, and inference engine.
2. **`backend/`** — FastAPI REST service providing authentication, user management, conversation persistence, message history, and LLM inference endpoints backed by PostgreSQL and SQLAlchemy.
3. **`frontend/mygpt-react/`** — React + TypeScript + Vite single-page application styled with Tailwind CSS for real-time conversational interaction.
4. **`infrastructure/`** — Docker configurations, deployment manifests, automation scripts, and monitoring configurations.
5. **`docs/`** — Architectural and technical documentation covering every subsystem of MyGPT.

---

## Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **AI Engine** | Python, PyTorch, Jupyter Notebooks, Kaggle GPU, Custom Tokenizer, Transformer Architecture |
| **Backend** | Python, FastAPI, REST APIs, PostgreSQL, SQLAlchemy |
| **Frontend** | React.js, TypeScript, Vite, Tailwind CSS, React Router, Axios |
| **Dev Tools** | VS Code, Git, GitHub Copilot, Kaggle |

---

## Repository Directory Responsibilities

- **`ai_engine/`**: Contains all deep learning code (`src/`), step-by-step Kaggle experimentation notebooks (`notebooks/`), dataset storage (`datasets/`), training checkpoints (`checkpoints/`), exported production weights (`saved_models/`), hyperparameter configs (`configs/`), training logs (`logs/`), and unit tests (`tests/`).
- **`backend/`**: Contains the FastAPI application (`app/`) structured using clean layered architecture (`api/`, `core/`, `database/`, `models/`, `schemas/`, `services/`, `repositories/`, `middleware/`, `utils/`), database migrations (`migrations/`), and backend tests (`tests/`).
- **`frontend/mygpt-react/`**: Contains the React + TypeScript client organized into reusable UI components (`components/`), route views (`pages/`), API clients (`services/`), custom React hooks (`hooks/`), state providers (`context/`), routing definitions (`routes/`), TypeScript contracts (`types/`), and helpers (`utils/`).
- **`infrastructure/`**: Houses containerization (`docker/`), environment deployment manifests (`deployment/`), utility scripts (`scripts/`), and observability configs (`monitoring/`).
- **`docs/`**: Comprehensive engineering documentation for architecture, data, model design, APIs, database schema, and roadmap.

See [`PROJECT_STRUCTURE.md`](./PROJECT_STRUCTURE.md) for the complete file and directory tree.
