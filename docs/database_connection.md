# Guía de conexión a PostgreSQL

## Descripción
Los pipelines utilizan PostgreSQL como base de datos principal.

## Configuración
- Host: db.internal.local
- Puerto: 5432
- Base de datos: analytics
- Usuario: etl_service

## Problemas comunes

### Connection refused
Verificar que PostgreSQL esté activo y que el puerto
5432 sea accesible desde el servidor de Airflow.

### Authentication failed
Verificar que las credenciales estén correctamente
configuradas en las variables de entorno.

### Connection timeout
Revisar las reglas de firewall y la conectividad de red.