# DataOps RAG

Asistente de preguntas y respuestas sobre la documentación interna de DataOps (conexión a PostgreSQL, gestión de incidentes y ejecución de pipelines ETL), construido con **RAG** (Retrieval-Augmented Generation) y ejecutado 100 % en local.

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

# 3. PostgreSQL + pgvector (crea la extensión y la tabla automáticamente)
docker compose up -d

# 4. Indexar los documentos de docs/ (genera los 13 chunks con sus embeddings)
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

21 pruebas con `TestClient`: `/health`, `/ask` válido, preguntas vacías e inválidas (422), y fallos simulados de PostgreSQL y Ollama (503 / 500, sin filtrar detalles internos). Las dependencias se reemplazan con `monkeypatch`.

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
| **Promedio** | **100 %** (4 casos) | **90 %** | **100 %** |

## Limitaciones conocidas

- **Respuestas incompletas en algunos casos.** En "Reintentos Airflow" el chunk correcto se recupera en primer lugar, pero el modelo omite "cada 5 minutos" de forma consistente: es un fallo de generación, no de retrieval.
- **El LLM no es determinista.** La misma pregunta puede producir respuestas distintas entre ejecuciones; los resultados de la evaluación pueden variar.
- **Formato por puntos aplicado de más.** A veces el modelo responde preguntas simples con el formato de varios puntos (repitiendo la pregunta como etiqueta).
- **Las fuentes las elige el modelo.** Solo se aceptan archivos de los chunks recuperados, pero el modelo puede citar uno que no usó realmente.
- **Answer Score es cobertura de hechos, no precisión semántica.** Busca patrones previstos: no detecta contradicciones ("el puerto 5432 *no* es…") ni paráfrasis no contempladas.
- **Dataset de evaluación pequeño.** 5 casos con un solo chunk esperado cada uno, así que Recall@5 solo puede valer 0 % o 100 % por caso.
- **El retrieval depende de la redacción.** Preguntas como "¿qué hago si falla un pipeline crítico?" necesitan `top_k=5` para recuperar Procedimiento y Escalamiento, cuyo texto no menciona "crítico" ni "severidad alta".
- **Chunking solo por encabezados.** Las secciones largas no se subdividen.
- **Búsqueda exacta sin índice vectorial.** Suficiente para 13 chunks; con más volumen convendría un índice HNSW.
- **Sin autenticación ni límite de peticiones** en la API; pensada para uso local.
- **Latencia de segundos por pregunta**, por ejecutar `qwen3:8b` en local.

## Estructura

```
RAG proyect/
├── docs/                      # Documentación fuente (Markdown)
├── sql/init.sql               # Extensión vector + tabla document_chunks
├── src/
│   ├── config.py              # Configuración central (variables de entorno)
│   ├── errors.py              # Errores de dependencias (DB / LLM)
│   ├── ingestion.py           # Carga de documentos y chunking por encabezados
│   ├── embeddings.py          # Cliente de Ollama y generación de embeddings
│   ├── database.py            # Conexión a PostgreSQL con pgvector
│   ├── indexer.py             # Construye el índice (python -m src.indexer)
│   ├── retrieval.py           # Búsqueda por similitud (top-k)
│   ├── generation.py          # Prompt, llamada al LLM y fuentes
│   └── api.py                 # FastAPI: /health y /ask
├── tests/
│   ├── test_api.py            # Pruebas HTTP con pytest
│   ├── evaluate.py            # Evaluación de calidad del RAG
│   ├── evaluation_cases.json  # Casos de evaluación
│   └── evaluation_report.json # Último reporte generado
├── docker-compose.yml
├── requirements.txt
├── pytest.ini
└── .env.example
```
