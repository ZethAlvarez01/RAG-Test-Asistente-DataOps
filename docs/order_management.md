# Gestión de pedidos

## Estados de un pedido
- pendiente: el pedido fue registrado, pero el almacén aún no comienza a prepararlo.
- en_preparacion: el almacén está surtiendo y empacando el pedido.
- enviado: el pedido salió del almacén y está en manos de la paquetería.
- entregado: el cliente recibió el pedido.
- cancelado: el pedido se canceló y no se enviará.

## Pedidos retrasados
Un pedido está retrasado cuando su fecha estimada de entrega ya pasó
y su estado no es entregado ni cancelado.

Si un pedido retrasado sigue en estado pendiente o en_preparacion,
notificar al equipo de Operaciones de almacén con el número de pedido.

Si un pedido retrasado está en estado enviado, contactar a la paquetería
con el número de pedido para confirmar la nueva fecha de entrega.

## Cambios y cancelaciones
El asistente solo consulta el estado de los pedidos; no puede modificarlos.

Los cambios de dirección y las cancelaciones los realiza el equipo de
Operaciones de almacén, únicamente mientras el pedido no esté en estado enviado.
