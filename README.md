# RAG Persona Chatbot

This project extracts persona traits and historical conversational context from a dataset of message logs, and exposes a chatbot via a FastAPI backend and Streamlit frontend.

## Setup

1. **Create and activate a virtual environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure Environment Variables**:
   Copy `.env.example` to `.env` and fill in your API keys (e.g. `NVIDIA_API_KEY` or `OPENAI_API_KEY`) and LLM model name.
   ```bash
   cp .env.example .env
   ```

## Workflow

1. **Ingest Data**:
   This parses `data/conversations.csv`, extracts topics using rolling TF-IDF and cosine similarity, generates summaries, and stores embeddings in ChromaDB.
   ```bash
   python ingest.py
   ```

2. **Extract Persona**:
   This script parses the first few conversations to extract rule-based heuristics (message length, emoji usage) and uses the LLM to extract habits, traits, and facts. Output is saved to `data/persona.json`.
   ```bash
   python persona.py
   ```

3. **Start the API Server**:
   Launch the FastAPI backend.
   ```bash
   uvicorn api:app --reload
   ```

4. **Run the Chatbot UI**:
   In a separate terminal (with the virtual environment activated), start the Streamlit app.
   ```bash
   streamlit run chatbot.py
   ```
