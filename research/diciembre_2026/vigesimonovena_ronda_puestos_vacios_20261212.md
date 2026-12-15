# Ronda 29 — Los puestos muertos se pueden **vaciar**, no hace falta rellenarlos

Fecha: 2026-12-12 (hora de Perú). Hilo: "Averiguar cómo es el test oculto".
Cierra una pregunta abierta de la ronda 26 y simplifica C-3, C-4 y C-12.

## La pregunta que quedaba abierta

La ronda 26 anotó que el scorer oficial aplica **un filtro previo por composición de átomos
pesados** antes de canonicalizar. Quedaba sin resolver algo que cambia la estrategia entera: ese
filtro, ¿**descarta** el candidato de la lista (y entonces no ocupa puesto), o solo **evita
canonicalizarlo** (y el puesto se gasta igual)?

Si descartara, insertar candidatas especulativas sería gratis y habría que llenar siempre los 25
puestos con lo que sea.

## Respuesta: el filtro NO libera puestos

Según la lectura del código oficial (v14, Apache-2.0, registrada en
`kaggle_recursos_20261212/notas_crudas.md`): *"Filtro previo por composición de átomos pesados (sin
H, ignora carga): si no coincide, **no se canonicaliza (no cambia puntaje)**"*.

Es una **optimización de velocidad**, no una regla de puntuación: se salta el trabajo caro de
canonicalizar un candidato que ya se sabe que no puede casar. El candidato sigue en la lista y
sigue ocupando su puesto.

**Conclusión: insertar un candidato que creemos equivocado por encima de uno que creemos acertado
cuesta puntos.** La tentación queda cerrada.

## Lo que sí libera puestos: las entradas vacías

Del mismo código: los candidatos se separan por `;`, se les quita el espacio en blanco y
**las entradas vacías se descartan**. El host lo confirmó en el hilo 742274: en `A;;B`, **B es el
rango 2**, no el 3.

Esto es la otra cara de la moneda y es un hallazgo operativo de primer orden:

> **Un candidato equivocado ocupa puesto. Una entrada vacía no.**

## Por qué simplifica C-3, C-4 y C-12

Las rondas 21 y 28 proponían identificar los puestos muertos (el relleno `FALLBACK='CCO'`,
los duplicados bajo la clave de la métrica, las SMILES que RDKit no puede leer) y **rellenarlos con
candidatas de la cola**. Eso obliga a tener una fuente de reemplazo y a decidir su orden.

Con las entradas vacías no hace falta nada de eso:

- **Poner `''` en lugar del candidato muerto.** Todo lo que estaba debajo sube un puesto.
- No hay que buscar reemplazo, no hay que ordenar nada, no se introduce ninguna candidata nueva.
- Es **Δ ≥ 0 por construcción**, y más fuerte que el relleno: el relleno añade una apuesta que
  podría colarse por encima de algo mejor; vaciar no añade nada.
- La ganancia es exactamente la tabla de la ronda 28: subir la respuesta 2 puestos desde el 3 vale
  +0,6667 en esa consulta; desde el 10, +0,0250; desde el 20, +0,0056.

El relleno de la cola (C-1/C-2) **sigue valiendo** y es compatible: vaciar promueve, rellenar añade
al final. Son dos operaciones distintas y el orden correcto es vaciar primero y rellenar después.

## Dos cautelas antes de tocar nada

1. **El tope de 25.** El código marca error con más de 25 candidatos, pero no sé si cuenta los
   campos **antes** o **después** de descartar los vacíos. Mientras no se compruebe, **no pasar de
   25 campos separados por `;`**, vacíos incluidos. Vaciar no aumenta la cuenta, así que esto solo
   importa si alguien combina vaciar con rellenar sin recontar.
2. **Nunca dejar una fila entera vacía.** Las filas que cayeron en `FALLBACK='CCO'` tienen el
   relleno en los 25 puestos. Vaciarlos todos deja la celda vacía, y la validación previa del
   proyecto exige que no haya nulos. Para esas filas hay que **dejar al menos un candidato** (el
   `CCO` o lo que haya) o, mejor, rellenarlas con la cola de C-1. Son justo las filas donde el
   pipeline no tenía nada, así que el relleno es la respuesta correcta allí.

## Lo que esto NO dice

- **El dato del código es de segunda mano.** Lo leyó el hilo de Kaggle y está transcrito en
  `notas_crudas.md`; yo no he podido abrir el notebook de la métrica desde este contenedor (las
  páginas de código de Kaggle se renderizan con JavaScript y `WebFetch` solo devuelve la cabecera
  de metadatos; lo intenté dos veces hoy). **Antes de confiar un envío a esto, conviene confirmar
  las dos líneas directamente**: la del filtro de composición y la del descarte de vacíos.
  Es una comprobación de minutos para quien tenga la página abierta.
- No es una mejora medida. Cuánto vale depende de cuántos puestos muertos haya realmente **por
  encima** de la respuesta, que es la medición pendiente del punto 1 de la ronda 28.
- No se tocó ningún archivo del repositorio ni ninguna submission.
