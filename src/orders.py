"""Consulta de pedidos en PostgreSQL (datos estructurados, fuera del índice vectorial).

Los pedidos no se indexan con embeddings: "pedido 1002" y "pedido 1003" serían casi el mismo
vector. Se buscan por número exacto en el momento de la pregunta.

Seguridad:
  - El LLM nunca escribe SQL. El número se detecta con una regex en el código y viaja como
    parámetro (%s) de una consulta fija.
  - La conexión se marca como de solo lectura.
  - Los cálculos (si está retrasado, días transcurridos) los hace el código, no el modelo.
"""
import re
from datetime import date

import psycopg

from src.database import get_connection
from src.errors import DatabaseUnavailableError

ORDERS_SOURCE = "pedidos (base de datos)"
MAX_ORDERS_PER_QUESTION = 5
FINAL_STATUSES = {"entregado", "cancelado"}
# order_management.md: los cambios y cancelaciones solo se hacen mientras el pedido no esté enviado.
EDITABLE_STATUSES = {"pendiente", "en_preparacion"}

# "pedido 1003", "pedido #1003", "orden número 1003", "pedido no. 1003", "pedidos 1001 y 1002".
# \d{1,9} cabe en INTEGER; un número más largo no coincide (\b exige que termine ahí).
ORDER_REF_PATTERN = re.compile(
    r"\b(?:pedidos?|[oó]rden(?:es)?)\s*(?:n[uú]mero|n[oº°]\.?)?\s*[:#]?\s*"
    r"(\d{1,9}(?:\s*(?:,|y)\s*#?\d{1,9})*)\b",
    re.IGNORECASE,
)

ORDERS_SQL = """
    SELECT order_id, customer, status, created_at, estimated_delivery, carrier
    FROM orders
    WHERE order_id = ANY(%s)
"""


def extract_order_ids(question: str) -> list[int]:
    """Devuelve los números de pedido mencionados en la pregunta, sin repetir y en orden."""
    ids: list[int] = []
    for match in ORDER_REF_PATTERN.finditer(question):
        for number in re.findall(r"\d+", match.group(1)):
            order_id = int(number)
            if order_id not in ids:
                ids.append(order_id)
    return ids[:MAX_ORDERS_PER_QUESTION]


def get_orders(order_ids: list[int]) -> dict[int, dict | None]:
    """Consulta los pedidos por número. Los que no existen quedan como None."""
    try:
        with get_connection() as conn:
            conn.read_only = True
            rows = conn.execute(ORDERS_SQL, (order_ids,)).fetchall()
    except psycopg.Error as exc:
        raise DatabaseUnavailableError("No se pudo consultar la tabla orders") from exc

    found = {
        order_id: {
            "order_id": order_id,
            "customer": customer,
            "status": status,
            "created_at": created_at,
            "estimated_delivery": estimated_delivery,
            "carrier": carrier,
        }
        for order_id, customer, status, created_at, estimated_delivery, carrier in rows
    }
    return {order_id: found.get(order_id) for order_id in order_ids}


def is_delayed(order: dict, today: date) -> bool:
    """Retrasado = la fecha estimada ya pasó y no está entregado ni cancelado (order_management.md)."""
    estimated = order["estimated_delivery"]
    return estimated is not None and estimated < today and order["status"] not in FINAL_STATUSES


def format_order(order_id: int, order: dict | None, today: date) -> str:
    header = f"[Pedido {order_id}]\nFuente: base de datos de pedidos (consulta en vivo)"
    if order is None:
        return f"{header}\nResultado: no existe ningún pedido con el número {order_id}."

    days = (today - order["created_at"]).days
    estimated = order["estimated_delivery"]
    status = order["status"]
    if is_delayed(order, today):
        # El retraso va en la misma línea del estado para que el modelo no lo omita.
        status += f" (RETRASADO: la fecha estimada de entrega {estimated.isoformat()} ya pasó)"
        delayed = "sí"
    elif order["status"] in FINAL_STATUSES:
        delayed = f"no aplica (el pedido ya está {order['status']})"
    else:
        delayed = "no"

    if order["status"] in EDITABLE_STATUSES:
        editable = "sí, solicitándolo al equipo de Operaciones de almacén"
    else:
        editable = f"no, porque el pedido ya está {order['status']}"

    return (
        f"{header}\n"
        f"Cliente: {order['customer']}\n"
        f"Estado: {status}\n"
        f"Fecha de registro: {order['created_at'].isoformat()} (hace {days} días)\n"
        f"Entrega estimada: {estimated.isoformat() if estimated else 'sin fecha'}\n"
        f"Retrasado: {delayed}\n"
        f"Admite cambios o cancelación: {editable}\n"
        f"Paquetería: {order['carrier'] or 'sin asignar'}"
    )


def orders_not_found_message(order_ids: list[int]) -> str:
    if len(order_ids) == 1:
        return f"No existe ningún pedido con el número {order_ids[0]}. Verifica el número e intenta de nuevo."
    numbers = ", ".join(str(n) for n in order_ids[:-1]) + f" y {order_ids[-1]}"
    return f"No existen pedidos con los números {numbers}. Verifica los números e intenta de nuevo."


def build_orders_context(orders: dict[int, dict | None], today: date | None = None) -> str:
    today = today or date.today()
    return "\n\n".join(format_order(order_id, order, today) for order_id, order in orders.items())
