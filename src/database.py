import psycopg
from pgvector.psycopg import register_vector

from src import config


def get_connection() -> psycopg.Connection:
    """Abre una conexión a PostgreSQL y registra el tipo vector de pgvector.

    Úsala siempre con `with get_connection() as conn:` para que se cierre al terminar.
    """
    conn = psycopg.connect(
        host=config.DB_HOST,
        port=config.DB_PORT,
        dbname=config.DB_NAME,
        user=config.DB_USER,
        password=config.DB_PASSWORD,
        connect_timeout=config.DB_CONNECT_TIMEOUT,
    )
    try:
        register_vector(conn)
    except Exception:
        conn.close()
        raise
    return conn


if __name__ == "__main__":
    with get_connection() as conn:
        print(conn.execute("SELECT current_database(), current_user;").fetchone())
