---
title: Python QA Assistant
emoji: 🚀
colorFrom: blue
colorTo: indigo
sdk: docker
pinned: false
---

# Python Q&A Assistant

A Retrieval-Augmented Generation (RAG) system built with FastAPI, LangChain, and ChromaDB that answers Python programming questions using Stack Overflow data.

**Live Demo**: [https://huggingface.co/spaces/AyushDaiyya/python-qa-assistant](https://huggingface.co/spaces/AyushDaiyya/python-qa-assistant)

## Setup Instructions

1. Clone the repository and create a virtual environment:
```bash
python -m venv venv
venv\Scripts\activate  # Windows
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Create a `.env` file from the example:
```bash
cp .env.example .env
```
Add your Groq API key to the `.env` file.

## Data Ingestion
Before running the API, you need to populate the vector store.
1. Download the Stack Overflow Python Questions dataset.
2. Place `Questions.csv` and `Answers.csv` in the `data/` folder.
3. Run the ingestion script:
```bash
python -m scripts.ingest_data
```

## Running the API
Start the FastAPI server:
```bash
uvicorn app.main:app --reload
```
You can access the interactive API docs at `http://localhost:8000/docs`.

## Running Tests
Run the pytest suite to verify the API and RAG pipeline:
```bash
pytest -v
```

## Docker Deployment
To run via Docker:
```bash
docker build -t python-qa-assistant .
docker run -p 7860:7860 --env-file .env python-qa-assistant
```
