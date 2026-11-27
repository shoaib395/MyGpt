# System Architecture

## High-Level Architecture
MyGPT follows a modular 4-tier architecture:

1. **Presentation Layer (`frontend/mygpt-react/`)**
   - Built with React.js, TypeScript, Vite, Tailwind CSS, React Router, and Axios.
   - Communicates exclusively with the FastAPI backend over RESTful HTTP/JSON endpoints.

2. **Application & API Layer (`backend/`)**
   - Built with Python and FastAPI.
   - Implements layered architecture: Endpoints -> Services -> Repositories -> Database / AI Inference Engine.

3. **Persistence Layer (`PostgreSQL` + `SQLAlchemy`)**
   - Stores users, authentication metadata, conversations, message histories, and model metadata.
   - Managed via SQLAlchemy ORM models (`backend/app/models/`) and schema migrations (`backend/migrations/`).

4. **AI / ML Inference & Training Layer (`ai_engine/`)**
   - Houses the PyTorch Transformer implementation, custom tokenizer, and inference utilities (`ai_engine/src/`).
   - Trained using Kaggle GPU notebooks (`ai_engine/notebooks/`) with exported model weights loaded from `ai_engine/saved_models/`.
