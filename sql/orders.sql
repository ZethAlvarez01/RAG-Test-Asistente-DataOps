-- Tabla de pedidos de ejemplo (datos estructurados, NO se indexan con embeddings).
-- El RAG la consulta en vivo por número exacto cuando la pregunta menciona un pedido.
--
-- Se ejecuta automáticamente al crear el contenedor (volumen vacío). Para aplicarlo a un
-- contenedor que ya existe:
--   docker compose exec -T db psql -U rag_user -d dataops_rag -f /docker-entrypoint-initdb.d/02-orders.sql
-- Es idempotente: no duplica ni sobrescribe pedidos existentes.

CREATE TABLE IF NOT EXISTS orders (
    order_id            INTEGER PRIMARY KEY,
    customer            TEXT NOT NULL,
    status              TEXT NOT NULL CHECK (
                            status IN ('pendiente', 'en_preparacion', 'enviado', 'entregado', 'cancelado')
                        ),
    created_at          DATE NOT NULL,
    estimated_delivery  DATE,
    carrier             TEXT,
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);

INSERT INTO orders (order_id, customer, status, created_at, estimated_delivery, carrier) VALUES
    (1001, 'Comercial del Norte', 'entregado', '2026-11-20', '2026-11-25', 'Transportes Ruta 5'),
    (1002, 'Distribuidora Sur',   'enviado',   '2026-11-27', '2026-12-03', 'Transportes Ruta 5'),
    (1003, 'Tienda Centro',       'pendiente', '2026-11-24', '2026-11-29', NULL)
ON CONFLICT (order_id) DO NOTHING;
