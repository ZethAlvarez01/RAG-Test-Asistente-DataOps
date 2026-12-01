"""Configuración central del proyecto.

Todos los valores se leen de variables de entorno (o del archivo .env en la raíz).
Ningún otro módulo debe leer os.getenv directamente.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

# --- PostgreSQL + pgvector ---
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = int(os.getenv("DB_PORT", "5433"))
DB_NAME = os.getenv("DB_NAME", "dataops_rag")
DB_USER = os.getenv("DB_USER", "rag_user")
DB_PASSWORD = os.getenv("DB_PASSWORD")
DB_CONNECT_TIMEOUT = int(os.getenv("DB_CONNECT_TIMEOUT", "5"))

# --- Ollama ---
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "embeddinggemma")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "768"))
CHAT_MODEL = os.getenv("CHAT_MODEL", "qwen3:8b")

# --- RAG ---
TOP_K = int(os.getenv("TOP_K", "5"))
DOCS_DIR = Path(os.getenv("DOCS_DIR", ROOT_DIR / "docs"))
