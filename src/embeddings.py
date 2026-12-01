import httpx
import ollama

from src import config
from src.errors import LLMUnavailableError

# Cliente compartido de Ollama (embeddings y chat), apuntando a OLLAMA_HOST.
client = ollama.Client(host=config.OLLAMA_HOST)

# Errores que indican que Ollama no está disponible o no pudo atender la petición.
OLLAMA_ERRORS = (ollama.ResponseError, ConnectionError, httpx.HTTPError)


def build_text(chunk: dict) -> str:
    """Combina title, section, subsection (si existe) y content en un solo texto."""
    parts = [
        f"Documento: {chunk['title']}",
        f"Sección: {chunk['section']}",
    ]
    if chunk.get("subsection"):
        parts.append(f"Subsección: {chunk['subsection']}")
    parts.append(chunk["content"])

    return "\n".join(parts)


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Genera un embedding por texto con EMBEDDING_MODEL."""
    try:
        response = client.embed(model=config.EMBEDDING_MODEL, input=texts)
    except OLLAMA_ERRORS as exc:
        raise LLMUnavailableError("No se pudieron generar los embeddings con Ollama") from exc
    return list(response.embeddings)


def embed_chunks(chunks: list[dict]) -> list[dict]:
    """Devuelve cada chunk con su embedding en el campo 'embedding'."""
    vectors = embed_texts([build_text(chunk) for chunk in chunks])
    return [{**chunk, "embedding": vector} for chunk, vector in zip(chunks, vectors)]
