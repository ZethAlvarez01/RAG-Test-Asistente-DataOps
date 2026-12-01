"""Pruebas del router de pedidos (sin Ollama ni PostgreSQL: todo con monkeypatch)."""
from datetime import date

import psycopg
import pytest
from fastapi.testclient import TestClient

from src import api, generation, orders
from src.orders import ORDERS_SOURCE

TODAY = date(2026, 12, 1)

ORDER_1002 = {
    "order_id": 1002, "customer": "Distribuidora Sur", "status": "enviado",
    "created_at": date(2026, 11, 27), "estimated_delivery": date(2026, 12, 3),
    "carrier": "Transportes Ruta 5",
}
ORDER_1003 = {
    "order_id": 1003, "customer": "Tienda Centro", "status": "pendiente",
    "created_at": date(2026, 11, 24), "estimated_delivery": date(2026, 11, 29),
    "carrier": None,
}
DOC_CHUNK = {
    "source": "order_management.md", "title": "Gestión de pedidos",
    "section": "Pedidos retrasados", "subsection": None,
    "content": "Si un pedido retrasado sigue en estado pendiente, notificar al equipo de Operaciones de almacén.",
    "distance": 0.3,
}


@pytest.fixture
def client() -> TestClient:
    return TestClient(api.app, raise_server_exceptions=False)


def raise_(exc: Exception):
    def _raise(*args, **kwargs):
        raise exc
    return _raise


# --- Detección del número de pedido ---

@pytest.mark.parametrize("question, expected", [
    ("¿Cuál es el estado del pedido 1003?", [1003]),
    ("pedido #1002", [1002]),
    ("Pedido: 1001", [1001]),
    ("¿Y la orden número 1001?", [1001]),
    ("revisa el pedido no. 1003", [1003]),
    ("¿Cómo van los pedidos 1001, 1002 y 1003?", [1001, 1002, 1003]),
    ("pedido 1001 y otra vez el pedido 1001", [1001]),
    ("¿Cuántos reintentos realiza Airflow?", []),
    ("¿Qué puerto usa PostgreSQL? 5432", []),
    ("¿Dónde está mi pedido?", []),
    ("pedido 12345678901", []),  # no cabe en INTEGER: se ignora
])
def test_extract_order_ids(question, expected):
    assert orders.extract_order_ids(question) == expected


def test_extract_order_ids_is_capped():
    question = "pedidos " + ", ".join(str(n) for n in range(1, 20))
    assert len(orders.extract_order_ids(question)) == orders.MAX_ORDERS_PER_QUESTION


# --- Contexto del pedido (los cálculos los hace el código, no el LLM) ---

def test_delayed_pending_order_context():
    text = orders.format_order(1003, ORDER_1003, TODAY)
    assert "Estado: pendiente (RETRASADO" in text
    assert "Retrasado: sí" in text
    assert "hace 7 días" in text
    assert "Admite cambios o cancelación: sí" in text
    assert "Paquetería: sin asignar" in text


def test_shipped_order_is_not_delayed_and_not_editable():
    text = orders.format_order(1002, ORDER_1002, TODAY)
    assert "Estado: enviado\n" in text
    assert "Retrasado: no" in text
    assert "Admite cambios o cancelación: no, porque el pedido ya está enviado" in text


def test_missing_order_context():
    assert "no existe ningún pedido con el número 9999" in orders.format_order(9999, None, TODAY)


def test_not_found_messages():
    assert orders.orders_not_found_message([9999]).startswith("No existe ningún pedido con el número 9999.")
    assert "9998 y 9999" in orders.orders_not_found_message([9998, 9999])


# --- Integración con generate_answer ---

class FakeChat:
    """Sustituye a client.chat y guarda los mensajes que recibió."""

    def __init__(self, content: str):
        self.content = content
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)

        class Message:
            content = self.content

        class Response:
            message = Message()

        return Response()


def test_question_without_order_never_queries_orders(monkeypatch):
    monkeypatch.setattr(generation, "get_orders", raise_(AssertionError("no debía consultar pedidos")))
    monkeypatch.setattr(generation, "search_similar_chunks", lambda question, top_k: [DOC_CHUNK])
    fake_chat = FakeChat("Respuesta.\n\nDocumentos usados: 1")
    monkeypatch.setattr(generation.client, "chat", fake_chat)

    result = generation.generate_answer("¿Cuántos reintentos realiza Airflow?")

    assert result["orders"] == {}
    assert ORDERS_SOURCE not in result["sources"]
    assert fake_chat.calls[0]["messages"][0]["content"] == generation.SYSTEM_PROMPT


def test_order_question_uses_order_data_and_orders_prompt(monkeypatch):
    monkeypatch.setattr(generation, "get_orders", lambda ids: {1003: ORDER_1003})
    monkeypatch.setattr(generation, "search_similar_chunks", lambda question, top_k: [DOC_CHUNK])
    fake_chat = FakeChat("El pedido 1003 está pendiente y retrasado.\n\nDocumentos usados: 1")
    monkeypatch.setattr(generation.client, "chat", fake_chat)

    result = generation.generate_answer("¿Cuál es el estado del pedido 1003?")

    system, user = fake_chat.calls[0]["messages"]
    assert system["content"] == generation.ORDERS_SYSTEM_PROMPT
    assert "[Pedido 1003]" in user["content"]
    assert "Estado: pendiente" in user["content"]
    assert result["sources"] == [ORDERS_SOURCE, "order_management.md"]


def test_unknown_order_answers_without_llm(monkeypatch):
    monkeypatch.setattr(generation, "get_orders", lambda ids: {9999: None})
    monkeypatch.setattr(generation, "search_similar_chunks", raise_(AssertionError("no debía buscar")))
    monkeypatch.setattr(generation.client, "chat", raise_(AssertionError("no debía llamar al LLM")))

    result = generation.generate_answer("¿Cuál es el estado del pedido 9999?")

    assert result["answer"].startswith("No existe ningún pedido con el número 9999.")
    assert result["sources"] == [ORDERS_SOURCE]


def test_empty_llm_answer_gets_fallback(monkeypatch):
    monkeypatch.setattr(generation, "search_similar_chunks", lambda question, top_k: [DOC_CHUNK])
    monkeypatch.setattr(generation.client, "chat", FakeChat("Documentos usados: ninguno"))

    result = generation.generate_answer("¿Dónde está mi pedido?")

    assert result["answer"] == generation.EMPTY_ANSWER_FALLBACK


@pytest.mark.parametrize("raw, expected", [
    ("Pregunta: ¿Dónde está mi pedido?\n\nRespuesta:\nNecesito el número.", "Necesito el número."),
    ("Respuesta: Necesito el número.", "Necesito el número."),
    ("La respuesta está en el log.", "La respuesta está en el log."),
])
def test_echoed_labels_are_removed(raw, expected):
    assert generation.strip_echoed_labels(raw) == expected


# --- Errores: la consulta de pedidos usa el mismo manejo que el resto (503) ---

def test_orders_database_error_returns_503(client, monkeypatch):
    monkeypatch.setattr(
        orders, "get_connection",
        raise_(psycopg.OperationalError('connection failed for user "rag_user"')),
    )

    response = client.post("/ask", json={"question": "¿Cuál es el estado del pedido 1003?"})

    assert response.status_code == 503
    assert "base de datos" in response.json()["detail"]
    assert "rag_user" not in response.text
