# `min_ok` en la fusión z: **la cola que justificaba la palanca no existe.** Cero casos de 2428

Medido el 2026-12-13 con `exp102/jn4_cobertura.py` → `exp102/jn4_cobertura.log`, leyendo
`exp100/out/w_base/neon17_dump.pkl` (el volcado del replay de A).

## De qué iba la sospecha

`exp98/iter17_cell.py:819`, `_zscore_dict_for_cands`, admite un canal con solo **dos** candidatas
puntuadas (`ok.sum() >= 2`) y desviación `>= 1e-9`. Un canal así emite prácticamente ±1 y entra en la
fusión **con su peso completo**. Y los cuatro canales afectados pesan mucho: son los `jn4`
—**v10 0,48 · v9 0,22 · cp 0,16 · v11 0,14**— y juntos valen `alpha_jn = 0,45` de la señal.
Si hubiera una cola de canales con 2-4 candidatas presentes, subir ese mínimo sería una mejora de una
línea.

La auditoría de A ya decía que el caché tiene 607 / 607 / 601 / 607 moléculas, con `n_jn4_used = 352`
y `n_jn4_full4 = 346`. Pero eso cuenta **moléculas**, no candidatas, y la pregunta era cuántas de las
25 puntúa cada canal en cada lista.

## La distribución real de `ok.sum()`

Replicando la condición exacta de la función (incluida la de desviación):

**357 limpias**

| canal | peso | descartado (0-1) | **2** | **3-4** | 5-8 | 9-13 | 14-24 | 25 |
|---|---|---|---|---|---|---|---|---|
| v10 | 0,48 | 41 | **0** | **0** | 2 | 0 | 57 | **257** |
| v9 | 0,22 | 41 | **0** | **0** | 2 | 0 | 57 | 257 |
| cp | 0,16 | 45 | **0** | **0** | 2 | 0 | 55 | 255 |
| v11 | 0,14 | 40 | **0** | **0** | 2 | 0 | 57 | 258 |

**607 completo:** idéntico en forma — 287 / 287 / 285 / 288 listas con las 25 puntuadas, 62 / 62 / 60
/ 62 con 14-24, **2 con 5-8, y cero en 2 y en 3-4**. Los 255 restantes son las moléculas que la capa
no procesa (`n_jn4_used = 352` de 607).

**74 timsTOF limpias:** 60 / 60 / 60 / 61 con las 25, 13 con 14-24, **cero por debajo de 14**.

> **Canales en la cola de 2-4 candidatas: 0 de 2428 (0,00 %).** En las tres poblaciones.

## Veredicto

**Se cierra en el paso 1, que era justo el criterio acordado.** La distribución es **bimodal**: o el
canal puntúa la lista entera (o casi), o no está presente en absoluto. **No hay ni un solo canal que
entre con 2, 3 o 4 candidatas**, así que el `ok.sum() >= 2` nunca llega a admitir el caso degenerado
que lo hacía sospechoso. Es un umbral laxo que en la práctica nunca se ejerce.

**No implemento `min_ok`, y no por falta de tiempo.** Añadirlo sería código muerto: con `min_ok = 5`
el comportamiento es **idéntico** a A en las tres poblaciones; con `min_ok = 8` solo tocaría **2
listas** de 357, y con 13 esas mismas 2. Barrer 5, 8 y 13 habría dado tres veces el mismo número que
A, y presentarlo como «el barrido sale plano» sugeriría que se midió un efecto cuando lo que pasa es
que no hay nada que medir.

**Lo que sí queda anotado como dato de arquitectura, por si sirve a otra vía:** en las 357 limpias
**41 listas (11,5 %) no reciben ninguna señal jn4**, y los cuatro canales caen y suben juntos — sus
columnas de descarte son 41 / 41 / 45 / 40, casi las mismas moléculas. O sea que **no son cuatro
opiniones independientes**: cuando uno falta, faltan todos. Eso limita lo que la fusión de esos cuatro
puede aportar como diversidad, y es una observación distinta de la que se venía a comprobar.
