# Protocolo de gestión de incidentes

## Clasificación de incidentes

### Severidad alta
Un pipeline crítico falla y afecta reportes de producción.

Tiempo objetivo de respuesta: 15 minutos.

### Severidad media
Un pipeline presenta retrasos, pero no afecta
directamente los reportes de producción.

Tiempo objetivo de respuesta: 1 hora.

## Procedimiento
1. Identificar el pipeline afectado.
2. Consultar los logs de Apache Airflow.
3. Clasificar la severidad.
4. Notificar al equipo de Data Engineering.
5. Aplicar la solución correspondiente.
6. Documentar la causa raíz del incidente.

## Escalamiento
Si un incidente de severidad alta no se resuelve
en 30 minutos, escalar al líder de Data Engineering.