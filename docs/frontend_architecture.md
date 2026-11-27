# Frontend Architecture

## Overview
The **MyGPT** web client (`frontend/mygpt-react/`) is a single-page application built with React.js, TypeScript, Vite, Tailwind CSS, React Router, and Axios.

## Directory Structure & Responsibilities
- **`src/components/common/`**: Shared generic UI elements (loaders, modals, error boundaries).
- **`src/components/chat/`**: Chat message bubbles, prompt input box, and conversation stream views.
- **`src/components/sidebar/`**: Conversation history list, new-chat controls, and user navigation.
- **`src/components/layout/`**: Page shells, headers, and responsive layout wrappers.
- **`src/components/ui/`**: Atomic design system primitives (buttons, inputs, dropdowns, badges).
- **`src/pages/`**: Route-level views (`Login`, `Register`, `Dashboard`, `Chat`, `Settings`).
- **`src/services/`**: Axios HTTP clients and modular API service wrappers.
- **`src/hooks/`**: Custom React hooks encapsulating state and API interactions.
- **`src/context/`**: Global state providers (auth state, active conversation, UI theme).
- **`src/routes/`**: React Router configuration and route protection guards.
- **`src/types/`**: TypeScript interfaces matching backend Pydantic schemas.
- **`src/utils/`**: Formatting, storage, and client helper utilities.
