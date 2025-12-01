# Deployment Guide

This guide explains how to deploy the RAG & Evaluation Platform to a new VM or server.

## Prerequisites

- **Docker** and **Docker Compose** installed.
- **Git** (optional, for cloning).
- API Keys for your LLM providers (Groq, OpenAI, Google, etc.).

## 1. Setup

1.  **Copy the project files** to your server.
    ```bash
    scp -r eval-platform user@your-server:/path/to/
    ```

2.  **Navigate to the project directory**:
    ```bash
    cd eval-platform
    ```

3.  **Configure API Keys**:
    Edit `backend/model_config.json` to add your API keys.
    ```bash
    nano backend/model_config.json
    ```
    *Alternatively, you can use the setup scripts later.*

## 2. Start the Application

Run the following command to build and start the containers:

```bash
docker-compose up -d --build
```

This will start:
- **Frontend**: http://localhost:3000
- **Backend**: http://localhost:8000
- **ChromaDB**: http://localhost:8000 (internal)
- **PostgreSQL**: (internal)

## 3. Configuration & Data Ingestion

### Option A: Use OpenAI Embeddings
If you want to use OpenAI for embeddings, run the setup script:

```bash
./scripts/setup_openai.sh <YOUR_OPENAI_API_KEY>
```

### Option B: Default Configuration (HuggingFace)
By default, the system uses HuggingFace embeddings (running locally).
You can populate the default collection with sample data:

```bash
docker exec eval-platform-backend-1 python3 scripts/populate_default.py
```

## 4. Verification

Run the health check script to ensure everything is running correctly:

```bash
./scripts/health_check.sh
```

## 5. Troubleshooting

- **500 Error on Query**: Check if you hit a rate limit (common with Groq).
- **Empty Results**: Ensure you have ingested data into the `default` collection.
- **Logs**: View logs with `docker-compose logs -f backend`.

## Directory Structure

- `backend/`: FastAPI application and services.
- `frontend/`: Next.js application.
- `scripts/`: Helper scripts for setup and health checks.
- `backend/scripts/`: Utility scripts for data management (run inside container).
