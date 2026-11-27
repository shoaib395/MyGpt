# Deployment Guide

## Overview
Deployment configurations, container definitions, and operational scripts are maintained under the `infrastructure/` directory.

## Infrastructure Subdirectories
- **`infrastructure/docker/`**: Dockerfiles for the FastAPI backend, React frontend, and multi-container compose definitions.
- **`infrastructure/deployment/`**: Environment-specific deployment manifests and reverse-proxy configurations.
- **`infrastructure/scripts/`**: Shell/PowerShell automation scripts for environment initialization, database migration execution, and service startup.
- **`infrastructure/monitoring/`**: Health check, logging, and resource monitoring configurations.
