# MyGPT — Complete Project Structure

This document defines the canonical directory tree and the responsibility of every folder and placeholder file in the **MyGPT** project.

## Directory Tree

```text
MyGPT/
│
├── ai_engine/
│   ├── notebooks/
│   │   ├── 01_environment_setup.ipynb
│   │   ├── 02_data_preparation.ipynb
│   │   ├── 03_tokenizer_development.ipynb
│   │   ├── 04_transformer_architecture.ipynb
│   │   ├── 05_model_pretraining.ipynb
│   │   ├── 06_model_evaluation.ipynb
│   │   └── 07_model_testing.ipynb
│   │
│   ├── src/
│   │   ├── data/
│   │   ├── tokenizer/
│   │   ├── embeddings/
│   │   ├── attention/
│   │   ├── transformer/
│   │   ├── model/
│   │   ├── training/
│   │   ├── evaluation/
│   │   ├── inference/
│   │   └── utils/
│   │
│   ├── datasets/
│   ├── checkpoints/
│   ├── saved_models/
│   ├── configs/
│   ├── logs/
│   ├── tests/
│   ├── requirements.txt
│   └── README.md
│
├── backend/
│   ├── app/
│   │   ├── api/
│   │   │   └── v1/
│   │   │       ├── endpoints/
│   │   │       │   ├── auth.py
│   │   │       │   ├── chat.py
│   │   │       │   ├── conversations.py
│   │   │       │   ├── messages.py
│   │   │       │   ├── users.py
│   │   │       │   └── models.py
│   │   │       └── router.py
│   │   │
│   │   ├── core/
│   │   ├── database/
│   │   ├── models/
│   │   ├── schemas/
│   │   ├── services/
│   │   ├── repositories/
│   │   ├── middleware/
│   │   ├── utils/
│   │   └── main.py
│   │
│   ├── migrations/
│   ├── tests/
│   ├── requirements.txt
│   └── .env.example
│
├── frontend/
│   └── mygpt-react/
│       ├── public/
│       ├── src/
│       │   ├── assets/
│       │   ├── components/
│       │   │   ├── common/
│       │   │   ├── chat/
│       │   │   ├── sidebar/
│       │   │   ├── layout/
│       │   │   └── ui/
│       │   │
│       │   ├── pages/
│       │   │   ├── Login/
│       │   │   ├── Register/
│       │   │   ├── Dashboard/
│       │   │   ├── Chat/
│       │   │   └── Settings/
│       │   │
│       │   ├── services/
│       │   ├── hooks/
│       │   ├── context/
│       │   ├── routes/
│       │   ├── types/
│       │   ├── utils/
│       │   ├── App.tsx
│       │   └── main.tsx
│       │
│       ├── index.html
│       ├── package.json
│       ├── tsconfig.json
│       ├── vite.config.ts
│       └── .env.example
│
├── infrastructure/
│   ├── docker/
│   ├── deployment/
│   ├── scripts/
│   └── monitoring/
│
├── docs/
│   ├── project_overview.md
│   ├── system_architecture.md
│   ├── project_structure.md
│   ├── model_architecture.md
│   ├── tokenizer_design.md
│   ├── training_strategy.md
│   ├── api_documentation.md
│   ├── database_design.md
│   ├── frontend_architecture.md
│   ├── deployment_guide.md
│   └── development_roadmap.md
│
├── .gitignore
├── README.md
└── PROJECT_STRUCTURE.md
```

---

## Module Breakdown

### 1. `ai_engine/`
Dedicated to the custom Large Language Model lifecycle:
- `notebooks/`: Sequential Jupyter notebooks for Kaggle GPU training and experimentation.
- `src/`: Modular Python packages (`data`, `tokenizer`, `embeddings`, `attention`, `transformer`, `model`, `training`, `evaluation`, `inference`, `utils`).
- `datasets/`, `checkpoints/`, `saved_models/`, `configs/`, `logs/`, `tests/`: Artifacts, configs, and test suites.

### 2. `backend/`
FastAPI REST backend adhering to layered separation of concerns:
- `app/api/v1/endpoints/`: Route handlers (`auth.py`, `chat.py`, `conversations.py`, `messages.py`, `users.py`, `models.py`).
- `app/api/v1/router.py`: Central v1 API router.
- `app/core/`, `database/`, `models/`, `schemas/`, `services/`, `repositories/`, `middleware/`, `utils/`: Layered backend modules.
- `migrations/` & `tests/`: Schema migrations and test suites.

### 3. `frontend/mygpt-react/`
React + TypeScript + Vite single-page application:
- `src/components/`: Reusable UI components (`common/`, `chat/`, `sidebar/`, `layout/`, `ui/`).
- `src/pages/`: Route views (`Login/`, `Register/`, `Dashboard/`, `Chat/`, `Settings/`).
- `src/services/`, `hooks/`, `context/`, `routes/`, `types/`, `utils/`: Client architecture layers.

### 4. `infrastructure/`
DevOps and operational configurations (`docker/`, `deployment/`, `scripts/`, `monitoring/`).

### 5. `docs/`
Centralized architecture and engineering documentation.
