"""Application configuration and constants."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
KNOWLEDGE_BASE_PATH = DATA_DIR / "knowledge_base.json"
SAMPLE_ORDERS_PATH = DATA_DIR / "sample_orders.json"
DB_PATH = DATA_DIR / "support.db"
UPLOAD_DIR = DATA_DIR / "custom_kb_uploads"

load_dotenv(BASE_DIR / ".env")

PROVIDER_LOCAL = "Smart Local (ML + NLP + LangChain RAG)"
PROVIDER_OPENAI = "OpenAI (LangChain ChatOpenAI)"
PROVIDER_GEMINI = "Google Gemini (LangChain ChatGoogleGenerativeAI)"
PROVIDER_OLLAMA = "Ollama Local LLM (LangChain)"

AVAILABLE_PROVIDERS = [
    PROVIDER_LOCAL,
    PROVIDER_OPENAI,
    PROVIDER_GEMINI,
    PROVIDER_OLLAMA,
]


@dataclass
class AppConfig:
    company_name: str = os.getenv("COMPANY_NAME", "NovaShop")
    support_email: str = os.getenv("SUPPORT_EMAIL", "support@novashop.example")
    default_provider: str = os.getenv("DEFAULT_LLM_PROVIDER", PROVIDER_LOCAL)
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    google_api_key: str = os.getenv("GOOGLE_API_KEY", "")
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3.2")
    escalation_confidence_threshold: float = 0.28
    escalation_sentiment_threshold: float = -0.55


def get_config() -> AppConfig:
    """Return runtime configuration loaded from environment variables."""
    return AppConfig()
