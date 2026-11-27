# Database Design

## Overview
**MyGPT** uses **PostgreSQL** as its relational datastore, accessed through **SQLAlchemy** ORM models in `backend/app/models/` and repository classes in `backend/app/repositories/`.

## Core Domain Entities
- **Users**: Stores account credentials, profile metadata, and timestamps.
- **Conversations**: Represents individual chat sessions belonging to a user.
- **Messages**: Stores ordered conversation messages, roles (`user`, `assistant`, `system`), token counts, and timestamps.
- **Models / Configurations**: Tracks available model versions and inference parameters.

## Migrations
Database schema versioning is managed inside `backend/migrations/`.
