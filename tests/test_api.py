"""Pruebas HTTP de la API.

No dependen de Ollama ni de PostgreSQL: las dependencias se reemplazan con monkeypatch,
así que corren rápido y de forma determinista (`python -m pytest`).
"""
import httpx
import ollama
import psycopg
import pytest
from fastapi.testclient import TestClient

from src import api, embeddings, generation, retrieval
from src.errors import DatabaseUnavailableError, LLMUnavailableError

QUESTION = "¿Cuántos reintentos realiza Airflow?"

FAKE_CHUNK = {
    "source": "pipeline_execution.md",
    "title": "Procedimiento de ejecución de pipelines ETL",
    "section": "Manejo de errores",
    "subsection": None,
    "content": "Si un pipeline falla, Airflow realizará 3 reintentos con intervalos de 5 minutos.",
    "distance": 0.33,
}


@pytest.fixture
def client() -> TestClient:
    return TestClient(api.app, raise_server_exceptions=False)


@pytest.fixture
def fake_rag(monkeypatch):
    """Reemplaza generate_answer por una respuesta fija y registra las preguntas recibidas."""
    calls = []

    def fake_generate_answer(question: str) -> dict:
        calls.append(question)
        return {
            "question": question,
            "answer": "Airflow realiza 3 reintentos con intervalos de 5 minutos.",
            "sources": ["pipeline_execution.md"],
            "used_documents": [1],
            "chunks": [FAKE_CHUNK],
        }

    monkeypatch.setattr(api, "generate_answer", fake_generate_answer)
    return calls


def raise_(exc: Exception):
    def _raise(*args, **kwargs):
        raise exc
    return _raise


# --- GET /health ---

def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


# --- GET / (interfaz de chat) ---

def test_chat_page_is_served(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert 'fetch("/ask"' in response.text


# --- POST /ask válido ---

def test_ask_returns_answer_and_sources(client, fake_rag):
    response = client.post("/ask", json={"question": QUESTION})

    assert response.status_code == 200
    assert response.json() == {
        "answer": "Airflow realiza 3 reintentos con intervalos de 5 minutos.",
        "sources": ["pipeline_execution.md"],
    }
    assert fake_rag == [QUESTION]


def test_ask_strips_whitespace(client, fake_rag):
    response = client.post("/ask", json={"question": f"   {QUESTION}  "})
    assert response.status_code == 200
    assert fake_rag == [QUESTION]


# --- Preguntas vacías e inválidas (422) ---

@pytest.mark.parametrize("payload", [
    {"question": ""},
    {"question": "   "},
    {"question": "\n\t"},
    {},
    {"question": None},
    {"question": 123},
    {"question": ["lista"]},
    {"question": "a" * (api.MAX_QUESTION_LENGTH + 1)},
])
def test_ask_rejects_invalid_questions(client, fake_rag, payload):
    response = client.post("/ask", json=payload)
    assert response.status_code == 422
    assert fake_rag == []  # el RAG nunca se ejecuta con una entrada inválida


def test_ask_rejects_malformed_json(client, fake_rag):
    response = client.post(
        "/ask", content="esto no es json", headers={"Content-Type": "application/json"}
    )
    assert response.status_code == 422
    assert fake_rag == []


# --- Errores de dependencias (503 / 500), simulados en la capa de la API ---

@pytest.mark.parametrize("error", [
    DatabaseUnavailableError("db down"),
    LLMUnavailableError("ollama down"),
])
def test_ask_dependency_errors_return_503(client, monkeypatch, error):
    monkeypatch.setattr(api, "generate_answer", raise_(error))
    response = client.post("/ask", json={"question": QUESTION})
    assert response.status_code == 503
    assert "no está disponible" in response.json()["detail"]


def test_ask_unexpected_error_returns_500_without_internal_details(client, monkeypatch):
    secret = "password=super-secreto host=10.0.0.5"
    monkeypatch.setattr(api, "generate_answer", raise_(RuntimeError(secret)))

    response = client.post("/ask", json={"question": QUESTION})

    assert response.status_code == 500
    body = response.text
    assert "super-secreto" not in body
    assert "Traceback" not in body
    assert response.json() == {"detail": "Ocurrió un error interno al procesar la pregunta."}


# --- Errores reales de las librerías, traducidos por las capas inferiores ---

def fake_embed_ok(monkeypatch):
    class FakeEmbedResponse:
        embeddings = [[0.0] * 768]

    monkeypatch.setattr(embeddings.client, "embed", lambda **kwargs: FakeEmbedResponse())


def test_postgres_connection_error_returns_503(client, monkeypatch):
    fake_embed_ok(monkeypatch)
    monkeypatch.setattr(
        retrieval, "get_connection",
        raise_(psycopg.OperationalError('connection failed: password authentication failed for user "rag_user"')),
    )

    response = client.post("/ask", json={"question": QUESTION})

    assert response.status_code == 503
    assert "base de datos" in response.json()["detail"]
    assert "rag_user" not in response.text


@pytest.mark.parametrize("error", [
    ConnectionError("Failed to connect to Ollama"),
    ollama.ResponseError("model 'qwen3:8b' not found", 404),
    httpx.ReadTimeout("timeout"),
])
def test_ollama_embedding_errors_return_503(client, monkeypatch, error):
    monkeypatch.setattr(embeddings.client, "embed", raise_(error))
    response = client.post("/ask", json={"question": QUESTION})
    assert response.status_code == 503
    assert "Ollama" in response.json()["detail"]


def test_ollama_chat_error_returns_503(client, monkeypatch):
    monkeypatch.setattr(generation, "search_similar_chunks", lambda question, top_k: [FAKE_CHUNK])
    monkeypatch.setattr(generation.client, "chat", raise_(ConnectionError("Failed to connect to Ollama")))

    response = client.post("/ask", json={"question": QUESTION})

    assert response.status_code == 503
    assert "Ollama" in response.json()["detail"]


def test_generation_pipeline_with_fake_llm(client, monkeypatch):
    """Recorre generate_answer real (sin Ollama ni PostgreSQL) y comprueba el mapeo de fuentes."""
    monkeypatch.setattr(generation, "search_similar_chunks", lambda question, top_k: [FAKE_CHUNK])

    class FakeMessage:
        content = "Airflow realiza 3 reintentos cada 5 minutos.\n\nDocumentos usados: 1, 7"

    class FakeChatResponse:
        message = FakeMessage()

    monkeypatch.setattr(generation.client, "chat", lambda **kwargs: FakeChatResponse())

    response = client.post("/ask", json={"question": QUESTION})

    assert response.status_code == 200
    # "7" no corresponde a ningún chunk recuperado, así que se descarta.
    assert response.json() == {
        "answer": "Airflow realiza 3 reintentos cada 5 minutos.",
        "sources": ["pipeline_execution.md"],
    }


@pytest.mark.parametrize("raw, expected", [
    ("Sigue el protocolo detallado en el documento 4: identifica el pipeline.",
     "Sigue el protocolo: identifica el pipeline."),
    ("Verifica el puerto 5432, según el documento 2.", "Verifica el puerto 5432."),
    ("Revisa la red. (Documento 5)", "Revisa la red."),
    ("Un texto sin referencias.", "Un texto sin referencias."),
])
def test_inline_document_references_are_removed(raw, expected):
    assert generation.strip_inline_doc_refs(raw) == expected
