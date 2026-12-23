# AI-Powered Customer Support Chatbot System

An end-to-end **AI Customer Support Chatbot** built with **Python**, **Machine Learning (`scikit-learn`)**, **NLP**, **LangChain**, **LLMs** (OpenAI, Google Gemini, Ollama, or zero-API-key Smart Local Mode), and **Streamlit**.

It automatically understands customer queries, adapts tone and perks to each customer's profile and live order status, resolves common issues 24/7, escalates urgent cases to human support tickets, and tracks business impact in real time.

## Key Benefits
- **24/7 Customer Support** — Always-on automated assistance across orders, shipping, returns, billing, accounts, troubleshooting, and more.
- **Fast Response** — Millisecond-level ML/NLP classification and RAG retrieval instead of waiting in support queues.
- **Less Manual Work** — Automatic resolution of repetitive queries, plus pre-summarized support tickets only when human review is needed.
- **Better Customer Experience** — Sentiment-aware empathetic replies, membership-tier personalization (Standard / Gold / Platinum), live order lookup, and CSAT feedback tracking.

## Architecture

```mermaid
flowchart LR
    U[Customer Message + Profile] --> NLP["NLP & ML Engine\n(TF-IDF + LogisticRegression\nSentiment + Entity Extraction)"]
    NLP --> RAG["LangChain BaseRetriever\n(TF-IDF Cosine RAG over\nFAQs + Uploaded Docs)"]
    NLP --> CRM["Order Lookup & CRM\n(SQLite + sample_orders.json)"]
    RAG --> LC["LangChain Orchestrator\n(LCEL Prompt + Memory)"]
    CRM --> LC
    LC --> LLM["LLM Provider\n(Smart Local / OpenAI / Gemini / Ollama)"]
    LLM --> UI["Streamlit Web App\n(Chat • KB Training • Analytics • Tickets)"]
    UI --> DB["SQLite Analytics & Tickets DB"]
```

## Project Structure

```text
├── app.py                     # Streamlit web application (4 interactive tabs)
├── requirements.txt           # Python dependencies
├── .env.example               # Optional LLM API keys & branding configuration
├── data/
│   ├── knowledge_base.json    # Structured FAQ intents, answers & ML training examples
│   └── sample_orders.json     # Mock CRM orders (ORD-1001 .. ORD-1005) for testing
├── src/
│   ├── config.py              # Environment & provider configuration
│   ├── nlp_engine.py          # Preprocessing, ML intent classifier, sentiment, entities, escalation
│   ├── rag_retriever.py       # LangChain TF-IDF retriever & PDF/CSV/MD/TXT document parser
│   ├── order_service.py       # Order lookup & SQLite persistence (interactions, CSAT, tickets)
│   └── chatbot_chain.py       # LangChain LCEL orchestrator & multi-provider LLM runner
└── tests/
    └── test_core.py           # Automated pytest verification suite
```

## Quick Start

### 1. Create a virtual environment & install dependencies

Using **`uv`** (recommended):
```powershell
uv venv --python 3.12
uv pip install -r requirements.txt
```

Or using standard `pip`:
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. (Optional) Configure an LLM API Key

The app works **immediately out of the box** in **Smart Local (ML + NLP + LangChain RAG)** mode with zero API keys.

To connect an external LLM, copy `.env.example` to `.env` and fill in your key (or paste it safely in the Streamlit sidebar for the current session):
- `OPENAI_API_KEY` — uses `gpt-4o-mini` via `langchain-openai`
- `GOOGLE_API_KEY` — uses `gemini-2.0-flash` via `langchain-google-genai`
- `OLLAMA_BASE_URL` / `OLLAMA_MODEL` — connects to a local Ollama model

### 3. Run the Streamlit app

```powershell
.venv\Scripts\streamlit.exe run app.py
```

*(Note: On Windows environments where Application Control blocks `scikit-learn`'s native `_vector_sentinel` DLL, the ML intent classifier and LangChain TF-IDF retriever automatically switch to a zero-DLL pure-Python TF-IDF + Naive Bayes/Centroid implementation with no extra setup.)*

### 4. Run automated tests

```powershell
.venv\Scripts\pytest.exe -v
```

## Testing Personalized Responses
Pick a sample customer in the sidebar or type an Order ID directly in chat:
- `ORD-1001` — Aarav Sharma (*Gold*, In Transit)
- `ORD-1002` — Maya Patel (*Platinum*, Delivered)
- `ORD-1003` — Liam Chen (*Standard*, Processing — cancellable)
- `ORD-1004` — Sofia Garcia (*Gold*, Delayed — weather hold)
- `ORD-1005` — Noah Brooks (*Standard*, Refund Processed)
