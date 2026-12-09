# Exp64. Combinación de FRNet protegido con Exp19

Se usan los 294 replays nativos .531 de Rypar, CIeaD y Myco. Los únicos votos son las decisiones selladas de FRNet Exp53 y las propuestas de cabeza y cola ICEBERG + ISDB de Exp19. Se reconstruyen las listas de referencia por conectividad métrica y se comprueba paridad exacta antes de cargar las etiquetas. Exp58 ya cruzó FRNet sobre Exp19 con Exp49. El tercer brazo de este estudio reproduce exactamente el brazo FRNet protegido de Exp53 y sirve como referencia de orden de aplicación.

1. Aplicar el ascenso FRNet protegido calculado sobre .531. Mantener el líder nativo si FRNet se abstiene. Aplicar después la cola de Exp19 con los grupos, orden, empate y tope de tres adiciones de Exp23. Se usa la lista que ya recibió FRNet para determinar omisiones.
2. Igual que el brazo 1. Cuando FRNet se abstiene, por protección o falta de propuesta, permitir el ascenso ICEBERG + ISDB congelado de Exp19. Un voto FRNet tiene prioridad cuando ambos proponen conectividades distintas.
3. Reconstruir Exp19 completo, cabeza y cola, y aplicar el ascenso FRNet protegido ya calculado sobre esa lista. La protección se deriva de la .531 original y de la instantánea previa al reranking de vecinos, tal como en Exp53.

Se congelan las tres listas para FRNet real y para el donante original de Exp53, con idéntica protección. Los comparadores son .531, FRNet protegido solo sobre .531 y Exp19 solo. Se informan las diferencias pareadas de MRR@25, primeros puestos, rescates y pérdidas de top 25, conflictos entre votos, cambios por panel y efecto real menos donante. El intervalo 95 % se estima por bootstrap por panel y agrupado. Se incluye la sensibilidad Rypar de 42 identidades definida antes de ver resultados.

Se conservan las decisiones de cada brazo. Para preparar un paquete local se considerará una mejora sobre ambos padres sobre las listas agrupadas, se informará si gana en más de un panel y se verificará que el resultado no se explique solo por el donante. La elección de los dos canales es retrospectiva. La composición usa parámetros publicados y no introduce ajuste con etiquetas ni activa trabajo remoto.
