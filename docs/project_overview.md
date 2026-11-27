# Project Overview

## 1. Purpose
**MyGPT** is an end-to-end conversational AI application modeled after ChatGPT and powered by a custom-developed Large Language Model (LLM) built from the ground up in PyTorch.

## 2. Core Objectives
- **Custom AI Engine**: Design, train, evaluate, and export a Transformer-based causal language model and custom tokenizer using PyTorch and Kaggle GPUs.
- **Scalable Backend API**: Provide a clean, modular FastAPI REST backend with PostgreSQL and SQLAlchemy for user authentication, conversation management, and model inference integration.
- **Modern Web Interface**: Deliver a responsive React + TypeScript + Tailwind CSS frontend for seamless multi-turn chat interactions.
- **Architectural Separation**: Maintain strict separation between AI/ML experimentation (`ai_engine/`), API orchestration (`backend/`), UI presentation (`frontend/`), and deployment (`infrastructure/`).
