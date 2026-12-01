import psycopg
from pgvector import Vector

from src import config
from src.database import get_connection
from src.embeddings import embed_texts
from src.errors import DatabaseUnavailableError

SEARCH_SQL = """
    SELECT source, title, section, subsection, content,
           embedding <=> %s AS distance
    FROM document_chunks
    ORDER BY distance ASC
    LIMIT %s
"""


def search_similar_chunks(question: str, top_k: int = config.TOP_K) -> list[dict]:
    """Devuelve los top_k chunks más cercanos a la pregunta (distancia coseno, búsqueda exacta)."""
    query_vector = Vector(embed_texts([question])[0])

    try:
        with get_connection() as conn:
            rows = conn.execute(SEARCH_SQL, (query_vector, top_k)).fetchall()
    except psycopg.Error as exc:
        raise DatabaseUnavailableError("No se pudo consultar document_chunks") from exc

    return [
        {
            "source": source,
            "title": title,
            "section": section,
            "subsection": subsection,
            "content": content,
            "distance": distance,
        }
        for source, title, section, subsection, content, distance in rows
    ]
