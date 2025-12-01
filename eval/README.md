# RAG & Evaluation Platform

A comprehensive platform for RAG (Retrieval-Augmented Generation) applications and LLM evaluation.

## Features

- **RAG Playground**: Chat with your data using various LLMs and embedding models.
- **Evaluation**: Run RAGAS metrics (Faithfulness, Answer Relevancy) and custom LLM-as-a-Judge metrics.
- **Dashboard**: Visualize evaluation results.
- **Multi-Provider Support**: OpenAI, Google Gemini, Groq, Azure, AWS.

## Getting Started

### Prerequisites
- Docker & Docker Compose
- API Keys for your preferred LLM provider

### Quick Start

1.  **Configure API Keys**:
    Edit `backend/model_config.json` to add your keys.

2.  **Start the Platform**:
    ```bash
    docker-compose up -d --build
    ```

3.  **Access the UI**:
    Open [http://localhost:3000](http://localhost:3000)

## Deployment

For detailed deployment instructions, see [DEPLOY.md](DEPLOY.md).

## Project Structure

- `backend/`: FastAPI backend service.
- `frontend/`: Next.js frontend application.
- `scripts/`: Helper scripts for setup and maintenance.
- `backend/scripts/`: Utility scripts for data management.
