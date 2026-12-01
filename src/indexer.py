"""Construye (o reconstruye) el índice vectorial a partir de los documentos de docs/.

Uso, desde la raíz del proyecto:
    python -m src.indexer

Es idempotente: en una sola transacción borra los chunks existentes y vuelve a insertar
los actuales, así que ejecutarlo varias veces no genera duplicados.
La API nunca llama a este módulo: solo consulta la tabla.
"""
from pgvector import Vector

from src import config
from src.database import get_connection
from src.embeddings import embed_chunks
from src.ingestion import chunk_documents, load_documents

SCHEMA_SQL = f"""
    CREATE EXTENSION IF NOT EXISTS vector;
    CREATE TABLE IF NOT EXISTS document_chunks (
        id          BIGSERIAL PRIMARY KEY,
        source      TEXT NOT NULL,
        title       TEXT NOT NULL,
        section     TEXT,
        subsection  TEXT,
        content     TEXT NOT NULL,
        embedding   vector({config.EMBEDDING_DIM}) NOT NULL
    );
"""

INSERT_CHUNK_SQL = """
    INSERT INTO document_chunks (source, title, section, subsection, content, embedding)
    VALUES (%s, %s, %s, %s, %s, %s)
"""


def replace_chunks(chunks: list[dict]) -> int:
    """Reemplaza el contenido de document_chunks por los chunks dados (una transacción)."""
    with get_connection() as conn:
        with conn.transaction():
            conn.execute(SCHEMA_SQL)
            conn.execute("TRUNCATE document_chunks RESTART IDENTITY")
            with conn.cursor() as cur:
                cur.executemany(INSERT_CHUNK_SQL, [
                    (
                        chunk["source"],
                        chunk["title"],
                        chunk["section"],
                        chunk["subsection"],
                        chunk["content"],
                        Vector(chunk["embedding"]),
                    )
                    for chunk in chunks
                ])
    return len(chunks)


def build_index() -> int:
    """Carga los documentos, genera los chunks y sus embeddings, y los guarda."""
    chunks = chunk_documents(load_documents())
    return replace_chunks(embed_chunks(chunks))


if __name__ == "__main__":
    total = build_index()
    print(f"Índice reconstruido: {total} chunks en document_chunks.")
