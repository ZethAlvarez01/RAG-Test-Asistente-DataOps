# Procedimiento de ejecución de pipelines ETL

## Descripción
Los pipelines ETL de la empresa se ejecutan mediante
Apache Airflow y procesan información de distintas fuentes.

## Horarios
Los pipelines de ventas se ejecutan diariamente a las 02:00 AM.

## Procedimiento
1. Extraer información de la API de ventas.
2. Validar que los registros no contengan IDs nulos.
3. Transformar fechas al formato YYYY-MM-DD.
4. Cargar los datos en PostgreSQL.

## Manejo de errores
Si un pipeline falla, Airflow realizará 3 reintentos
con intervalos de 5 minutos.