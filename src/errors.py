"""Errores de dependencias externas.

Los módulos de bajo nivel traducen las excepciones de psycopg y Ollama a estas clases,
para que la API pueda responder con el código HTTP adecuado sin conocer los detalles
de cada librería ni exponer sus mensajes internos.
"""


class DependencyError(Exception):
    """Una dependencia externa no está disponible o falló."""


class DatabaseUnavailableError(DependencyError):
    """No se pudo consultar PostgreSQL."""


class LLMUnavailableError(DependencyError):
    """No se pudo usar Ollama (embeddings o chat)."""
