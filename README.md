# DataOps RAG

Asistente de preguntas y respuestas sobre la documentación interna de DataOps (conexión a PostgreSQL, gestión de incidentes, ejecución de pipelines ETL y gestión de pedidos), construido con **RAG** (Retrieval-Augmented Generation) y ejecutado 100 % en local.

- **Embeddings:** `embeddinggemma` (768 dimensiones) vía Ollama
- **Base vectorial:** PostgreSQL 19 + pgvector (distancia coseno, búsqueda exacta)
- **LLM:** `qwen3:8b` vía Ollama
- **API:** FastAPI

```
docs/*.md ──► ingestion (chunks por ## / ###) ──► embeddings ──► PostgreSQL + pgvector
                                                                        │
POST /ask ──► embedding de la pregunta ──► top-5 por distancia coseno ──┘
                                     └──► prompt con contexto ──► qwen3:8b ──► respuesta + fuentes
```

Además, si la pregunta menciona un **número de pedido**, se consulta en vivo la tabla `orders` (ver [Consulta de pedidos](#consulta-de-pedidos-datos-estructurados)).

## Requisitos

- Python 3.10 o superior
- Docker (para PostgreSQL + pgvector)
- [Ollama](https://ollama.com/download) en ejecución, con los modelos:

```bash
ollama pull embeddinggemma
ollama pull qwen3:8b
```

## Instalación

Todos los comandos se ejecutan desde la raíz del proyecto.

```bash
# 1. Entorno virtual y dependencias
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux / macOS
pip install -r requirements.txt

# 2. Configuración: copia el ejemplo y define tu contraseña en DB_PASSWORD
copy .env.example .env          # Windows
# cp .env.example .env          # Linux / macOS

# 3. PostgreSQL + pgvector (crea la extensión, document_chunks y la tabla orders con 3 pedidos de prueba)
docker compose up -d

# 4. Indexar los documentos de docs/ (genera los 16 chunks con sus embeddings)
python -m src.indexer
```

`src.indexer` es idempotente: reemplaza el contenido de la tabla en una sola transacción, así que puedes volver a ejecutarlo cada vez que cambien los documentos sin generar duplicados. La API **nunca** inserta datos; solo consulta.

## Ejecución

```bash
python -m uvicorn src.api:app --reload
```

- Health check: <http://127.0.0.1:8000/health>
- Swagger UI (para probar los endpoints): <http://127.0.0.1:8000/docs>

También hay un chat interactivo en la terminal:

```bash
python -m src.generation
```

## Consulta de pedidos (datos estructurados)

La documentación responde *cómo* se hacen las cosas; el estado de un pedido concreto es un dato
que vive en la tabla `orders`. Ese dato no se indexa con embeddings ("pedido 1002" y "pedido 1003"
serían casi el mismo vector): se busca por número exacto en el momento de la pregunta.

```
Pregunta ──► ¿menciona "pedido N"? ──no──► RAG normal (SYSTEM_PROMPT)
                    │ sí
                    ▼
        SELECT ... FROM orders WHERE order_id = ANY(%s)   (solo lectura)
                    │
        ┌───────────┴────────────┐
   ninguno existe           alguno existe
        │                        │
 respuesta fija, sin LLM   datos del pedido + chunks recuperados ──► ORDERS_SYSTEM_PROMPT ──► qwen3:8b
```

| Pedido | Cliente | Estado | Entrega estimada | Para probar |
|---|---|---|---|---|
| 1001 | Comercial del Norte | entregado | 2026-11-25 | "¿Ya se entregó el pedido 1001?" |
| 1002 | Distribuidora Sur | enviado | 2026-12-03 | "¿Puedo cancelar el pedido 1002?" |
| 1003 | Tienda Centro | pendiente (retrasado) | 2026-11-29 | "¿Cuál es el estado del pedido 1003 y qué se debe hacer?" |

Decisiones de diseño ([`src/orders.py`](src/orders.py)):

- **El LLM nunca escribe SQL.** Una regex detecta el número ("pedido 1003", "orden #1003", "pedidos 1001 y 1002") y viaja como parámetro de una consulta fija.
- **Conexión de solo lectura** (`conn.read_only = True`): un `UPDATE` falla con `ReadOnlySqlTransaction`.
- **Lo calculable lo calcula el código:** si está retrasado y si admite cambios o cancelación se derivan de las reglas de [`docs/order_management.md`](docs/order_management.md) y se entregan al modelo ya resueltos. Un modelo de 8B se equivoca al comparar fechas o cruzar estado y regla.
- **Prompt separado para pedidos.** Con un solo prompt, las reglas de formato por puntos se imponían y producían respuestas contradictorias ("la documentación no especifica… / no, porque ya está enviado").
- **Pedido inexistente → respuesta determinista**, sin llamar al LLM.
- La fuente `pedidos (base de datos)` aparece en `sources` cuando se usaron datos de la tabla.

Para aplicar `sql/orders.sql` a un contenedor que ya existía (el script de init solo corre con el volumen vacío):

```bash
docker compose exec -T db psql -U rag_user -d dataops_rag -f /docker-entrypoint-initdb.d/02-orders.sql
```

(Si el contenedor se creó antes de este cambio, primero `docker compose up -d` para que monte el archivo, o pásalo por stdin: `docker compose exec -T db psql -U rag_user -d dataops_rag < sql/orders.sql`.)

## API

### `GET /health`

```json
{ "status": "ok" }
```

### `POST /ask`

Petición:

```json
{ "question": "¿Cuántos reintentos realiza Airflow?" }
```

Respuesta `200`:

```json
{
  "answer": "Airflow realiza 3 reintentos cuando un pipeline falla.",
  "sources": ["pipeline_execution.md"]
}
```

Ejemplo con PowerShell:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/ask `
  -ContentType "application/json; charset=utf-8" `
  -Body '{"question": "¿Qué hago si PostgreSQL rechaza conexiones?"}'
```

| Código | Cuándo |
|---|---|
| `200` | Respuesta generada (incluye abstenciones: "No encontré información suficiente…") |
| `422` | `question` vacía, solo espacios, de otro tipo, ausente, mayor a 1000 caracteres o JSON inválido |
| `503` | PostgreSQL u Ollama no están disponibles (o el modelo no existe) |
| `500` | Error interno inesperado |

Los mensajes de error son genéricos: las trazas, hosts y credenciales solo se registran en el log del servidor.

## Configuración

Todo se configura con variables de entorno (archivo `.env`), centralizadas en `src/config.py`:

| Variable | Valor por defecto | Descripción |
|---|---|---|
| `DB_HOST` / `DB_PORT` | `localhost` / `5433` | PostgreSQL (5433 evita chocar con un PostgreSQL local) |
| `DB_NAME` / `DB_USER` | `dataops_rag` / `rag_user` | Base de datos y usuario |
| `DB_PASSWORD` | — | Obligatoria |
| `OLLAMA_HOST` | `http://localhost:11434` | Servidor de Ollama |
| `EMBEDDING_MODEL` / `EMBEDDING_DIM` | `embeddinggemma` / `768` | Modelo de embeddings y su dimensión |
| `CHAT_MODEL` | `qwen3:8b` | Modelo que genera las respuestas |
| `TOP_K` | `5` | Chunks recuperados por pregunta |

## Pruebas

### Pruebas de la API (rápidas, sin Ollama ni PostgreSQL)

```bash
python -m pytest
```

50 pruebas: `test_api.py` cubre `/health`, `/ask` válido, preguntas vacías e inválidas (422) y fallos simulados de PostgreSQL y Ollama (503 / 500, sin filtrar detalles internos); `test_orders.py` cubre la detección de números de pedido, el contexto calculado (retraso, cancelación), el router de prompts y la respuesta sin LLM para pedidos inexistentes. Las dependencias se reemplazan con `monkeypatch`.

### Evaluación de calidad del RAG (usa Ollama y PostgreSQL reales)

```bash
python tests/evaluate.py
```

Ejecuta los casos de [`tests/evaluation_cases.json`](tests/evaluation_cases.json) y guarda el detalle en `tests/evaluation_report.json`:

- **Recall@5:** proporción de chunks esperados (documento + sección + subsección) entre los 5 recuperados. Los casos sin chunks esperados cuentan como N/A.
- **Answer Score:** proporción de hechos esperados presentes en la respuesta (patrones deterministas).
- **Abstención:** en los casos sin información documentada, si el modelo se abstuvo sin citar fuentes.

Último resultado:

| Caso | Recall@5 | Answer Score | Abstención |
|---|---|---|---|
| Conexión rechazada | 100 % | 100 % | — |
| Reintentos Airflow | 100 % | 50 % | — |
| Escalamiento | 100 % | 100 % | — |
| Respaldos | N/A | 100 % | correcta |
| Puerto y respaldos (parcial) | 100 % | 100 % | — |
| Pedido retrasado | 100 % | 100 % | — |
| Cancelar pedido enviado | 100 % | 100 % | — |
| Pedido inexistente | N/A | 100 % | — |
| **Promedio** | **100 %** (6 casos) | **94 %** | **100 %** |

## Limitaciones conocidas

- **Respuestas incompletas en algunos casos.** En "Reintentos Airflow" el chunk correcto se recupera en primer lugar, pero el modelo omite "cada 5 minutos" de forma consistente: es un fallo de generación, no de retrieval.
- **El LLM no es determinista.** La misma pregunta puede producir respuestas distintas entre ejecuciones; los resultados de la evaluación pueden variar.
- **Formato por puntos aplicado de más.** A veces el modelo responde preguntas simples con el formato de varios puntos (repitiendo la pregunta como etiqueta).
- **Las fuentes las elige el modelo.** Solo se aceptan archivos de los chunks recuperados, pero el modelo puede citar uno que no usó realmente.
- **Answer Score es cobertura de hechos, no precisión semántica.** Busca patrones previstos: no detecta contradicciones ("el puerto 5432 *no* es…") ni paráfrasis no contempladas.
- **Dataset de evaluación pequeño.** 8 casos con un solo chunk esperado cada uno, así que Recall@5 solo puede valer 0 % o 100 % por caso.
- **El retrieval depende de la redacción.** Preguntas como "¿qué hago si falla un pipeline crítico?" necesitan `top_k=5` para recuperar Procedimiento y Escalamiento, cuyo texto no menciona "crítico" ni "severidad alta".
- **Chunking solo por encabezados.** Las secciones largas no se subdividen.
- **Búsqueda exacta sin índice vectorial.** Suficiente para 16 chunks; con más volumen convendría un índice HNSW.
- **Sin autenticación ni límite de peticiones** en la API; pensada para uso local. Con pedidos reales esto es crítico: hoy cualquiera puede consultar cualquier número de pedido. Antes de exponerla habría que autenticar al usuario y filtrar por sus pedidos (`WHERE order_id = %s AND customer_id = %s`).
- **La fecha de "retrasado" usa la fecha del servidor** (`date.today()`); los pedidos de prueba tienen fechas fijas, así que su estado de retraso cambia con el tiempo.
- **Detección de pedidos por regex.** Solo reconoce las formas previstas ("pedido 1003", "orden #1003"…); "¿y el 1003?" sin la palabra pedido no se detecta.
- **Latencia de segundos por pregunta**, por ejecutar `qwen3:8b` en local.

## Estructura

```
RAG proyect/
├── docs/                      # Documentación fuente (Markdown)
├── sql/init.sql               # Extensión vector + tabla document_chunks
├── sql/orders.sql             # Tabla orders + 3 pedidos de prueba
├── src/
│   ├── config.py              # Configuración central (variables de entorno)
│   ├── errors.py              # Errores de dependencias (DB / LLM)
│   ├── ingestion.py           # Carga de documentos y chunking por encabezados
│   ├── embeddings.py          # Cliente de Ollama y generación de embeddings
│   ├── database.py            # Conexión a PostgreSQL con pgvector
│   ├── indexer.py             # Construye el índice (python -m src.indexer)
│   ├── retrieval.py           # Búsqueda por similitud (top-k)
│   ├── orders.py              # Detección y consulta de pedidos (solo lectura)
│   ├── generation.py          # Router, prompts, llamada al LLM y fuentes
│   └── api.py                 # FastAPI: /health y /ask
├── tests/
│   ├── test_api.py            # Pruebas HTTP con pytest
│   ├── test_orders.py         # Pruebas del router de pedidos
│   ├── evaluate.py            # Evaluación de calidad del RAG
│   ├── evaluation_cases.json  # Casos de evaluación
│   └── evaluation_report.json # Último reporte generado
├── docker-compose.yml
├── requirements.txt
├── pytest.ini
└── .env.example
```
