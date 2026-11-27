# Training Strategy

## Overview
This document outlines the training workflow for the **MyGPT** language model using PyTorch and Kaggle GPU accelerators.

## Training Pipeline Stages
1. **Environment Setup (`01_environment_setup.ipynb`)**: Configure PyTorch, CUDA/GPU devices, and reproducibility seeds.
2. **Data Preparation (`02_data_preparation.ipynb`)**: Clean, normalize, and split text datasets into training and validation sets stored in `ai_engine/datasets/`.
3. **Tokenizer Training (`03_tokenizer_development.ipynb`)**: Train and export the custom tokenizer.
4. **Model Pretraining (`05_model_pretraining.ipynb` & `ai_engine/src/training/`)**: Execute next-token prediction pretraining with gradient accumulation, mixed precision, learning rate scheduling, and periodic checkpointing to `ai_engine/checkpoints/`.
5. **Evaluation & Testing (`06_model_evaluation.ipynb` & `07_model_testing.ipynb`)**: Track validation loss/perplexity and export verified weights to `ai_engine/saved_models/`.
