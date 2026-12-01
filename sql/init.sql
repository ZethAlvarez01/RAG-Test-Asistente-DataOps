-- Se ejecuta automáticamente la primera vez que arranca el contenedor de PostgreSQL
-- (volumen vacío). También lo aplica `python -m src.indexer` si la tabla no existe.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS document_chunks (
    id          BIGSERIAL PRIMARY KEY,
    source      TEXT NOT NULL,
    title       TEXT NOT NULL,
    section     TEXT,
    subsection  TEXT,
    content     TEXT NOT NULL,
    embedding   vector(768) NOT NULL  -- dimensión de embeddinggemma
);
