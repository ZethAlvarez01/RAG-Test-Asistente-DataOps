"""API HTTP del RAG de DataOps.

Ejecutar desde la raíz del proyecto:
    python -m uvicorn src.api:app --reload
"""
import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException, status
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from src.errors import DatabaseUnavailableError, LLMUnavailableError
from src.generation import generate_answer

logger = logging.getLogger("rag.api")

MAX_QUESTION_LENGTH = 1000
STATIC_DIR = Path(__file__).resolve().parent / "static"
CHAT_PAGE = STATIC_DIR / "index.html"

app = FastAPI(
    title="DataOps RAG API",
    description="API para consultar la documentación de DataOps mediante RAG.",
    version="1.0.0",
)


class AskRequest(BaseModel):
    question: str = Field(
        min_length=1,
        max_length=MAX_QUESTION_LENGTH,
        description="Pregunta sobre la documentación de DataOps.",
        examples=["¿Qué hago si PostgreSQL rechaza conexiones?"],
    )

    @field_validator("question")
    @classmethod
    def question_not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("La pregunta no puede estar vacía.")
        return value


class AskResponse(BaseModel):
    answer: str = Field(description="Respuesta generada a partir de la documentación.")
    sources: list[str] = Field(description="Archivos de documentación que respaldan la respuesta.")


class ErrorResponse(BaseModel):
    detail: str


@app.get("/", include_in_schema=False)
def chat_page() -> FileResponse:
    """Interfaz de chat que consume POST /ask."""
    return FileResponse(CHAT_PAGE, media_type="text/html; charset=utf-8")


@app.get("/health")
def health() -> dict:
    """Comprueba que la API está en funcionamiento."""
    return {"status": "ok"}


@app.post(
    "/ask",
    response_model=AskResponse,
    responses={
        503: {"model": ErrorResponse, "description": "PostgreSQL u Ollama no están disponibles."},
        500: {"model": ErrorResponse, "description": "Error interno inesperado."},
    },
)
def ask(request: AskRequest) -> AskResponse:
    """Responde una pregunta usando únicamente la documentación indexada."""
    # Los mensajes al cliente son genéricos; el detalle (traza, host, etc.) solo va al log.
    try:
        result = generate_answer(request.question)
    except DatabaseUnavailableError:
        logger.exception("Fallo de PostgreSQL al responder /ask")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="La base de datos no está disponible. Intenta de nuevo más tarde.",
        )
    except LLMUnavailableError:
        logger.exception("Fallo de Ollama al responder /ask")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="El servicio de modelos (Ollama) no está disponible. Intenta de nuevo más tarde.",
        )
    except Exception:
        logger.exception("Error inesperado al responder /ask")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Ocurrió un error interno al procesar la pregunta.",
        )

    return AskResponse(answer=result["answer"], sources=result["sources"])


# Archivos de la interfaz (chat.css, tokens.css, base.css). Se monta al final para que
# /, /health, /ask y /docs tengan prioridad sobre los archivos estáticos.
app.mount("/", StaticFiles(directory=STATIC_DIR), name="static")
