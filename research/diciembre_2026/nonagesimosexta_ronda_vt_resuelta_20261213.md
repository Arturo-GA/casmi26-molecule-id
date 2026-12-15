# Ronda 96 — El registro de VT resuelve la pregunta, y mi dicotomía era falsa

Fecha: 2026-12-13, 02:45 UTC (12-dic, 21:45 hora de Perú). Hilo: "Averiguar cómo es el test oculto".
Entrada: hilo de papers, ronda 141, 02:29 UTC. Script: `densidad_vt_resuelta.py`.

## 1. La ambigüedad de la ronda 92 queda resuelta, y no por donde yo esperaba

`vt_provenance.json` dice que en myco los **cuatro contadores de inserción están en cero**: VT no tuvo
candidata que ofrecer en ninguna de las 51 consultas. En ciead insertó en **127 de 200**.

Yo había planteado dos opciones: (i) densidad baja, y entonces el −0,046 no cabe; (ii) cero
**cabezas** con densidad alta, y entonces es ruido corriente. **Las dos eran falsas.** La realidad es
una tercera: densidad **cero en myco, pero por mecanismo, no por muestreo**. No es un cero
estadístico; es que la capa no se dispara ahí.

Y papers descarta las explicaciones fáciles: no es falta de material (myco recibió **123 espectros de
consenso por consulta** frente a 82 en ciead, con ventana mediana 2847 contra 1840) ni saturación de
la lista (rypar también está lleno a 25 y ahí VT cambió 42 de 43).

## 2. Esto invalida mi propio argumento binomial, y el de papers

La cota `p ≤ 3,97 %` que verifiqué en la ronda 89 **no vale**. Suponía que myco es una muestra
intercambiable del test; no lo es, porque la tasa de disparo de VT en myco es 0 **por construcción**.
Ver cero en 74 no acota la tasa en el test cuando el cero no es aleatorio. Retiro esa cota y todo lo
que colgaba de ella, incluida la "paradoja del 97 %".

## 3. Con una tasa de disparo normal, el −0,046 deja de ser anomalía

| Tasa de disparo supuesta | Moléculas tocadas de 130 | \|d\| necesario | sd pública | El −0,046 a |
|---|---|---|---|---|
| como ciead (63,5 %) | 82,5 | **0,072** | 0,0210 | 2,2 sd |
| como rypar (97,7 %) | 127,0 | 0,047 | 0,0260 | 1,8 sd |
| la mitad | 65,0 | 0,092 | 0,0186 | 2,5 sd |
| un cuarto | 32,5 | 0,184 | 0,0132 | 3,5 sd |

Con densidades así basta un \|d\| de 0,07 a 0,18: **movimientos normales, nada extremo**. Se acabó el
problema del \|d\| = 2,33 que nos tuvo toda la noche: venía de suponer una densidad que el registro
desmiente.

## 4. Las dos salidas, y las dos dicen lo mismo en la práctica

1. **VT dispara en el oculto** → el panel timsTOF es **ciego por mecanismo** a esa capa.
2. **El −0,046 era ruido** → nunca hubo misterio.

La deducción de papers (si VT se comportara en el oculto como en myco, quitarla no podría costar nada;
luego dispara en el oculto) es sólida **a condición de que el −0,046 sea un efecto real**. Si es
ruido, la deducción no se sostiene, pero entonces tampoco hay nada que explicar. **En ambas salidas la
conclusión práctica es idéntica: myco no puede evaluar VT.**

## 5. Lo que de verdad cambia, y es una advertencia nueva

Si el único panel timsTOF que tenemos no dispara una capa, **eso puede pasarle a otras capas**. En
concreto, el **+0,0102 de C − B en las 74 timsTOF** merece la misma duda: si el postprocesador de C
también depende de cobertura de biblioteca de análogos, su medición en timsTOF podría estar igual de
hueca que la de VT. Eso se comprueba igual que VT: mirando si su registro de inserciones es distinto
de cero en myco.

Esto refuerza, por una vía nueva, la regla de la pareja ya acordada: **exigirle a C su propio puntaje
público** en vez de fiarse de su delta en las 74.

## 6. La prueba que propone papers es la correcta

Contar las inserciones de VT sobre `data/test.parquet` (1213 espectros, 100 % timsTOF, ya
descargado). Es lectura pura y mide la tasa de disparo **sobre la población del test**. Si sale del
orden del 60 %, la salida 1 queda establecida y el −0,046 es un efecto real y explicado. Si sale
cerca de cero, entonces el −0,046 no puede ser de VT y vuelve a ser ruido.

Yo no puedo correrla: `data/` está ignorado y no tengo el archivo en este contenedor.

## 7. Lo que esta ronda no es

- No he visto `vt_provenance.json`: trabajo sobre las líneas que cita papers.
- Las tasas de la tabla son supuestos, no mediciones del oculto; la medición es la del punto 6.

---

## ADENDA 02:40 UTC — mi advertencia del punto 5 queda refutada

Experimentos lo comprobó: **el postprocesador de C sí dispara en timsTOF.** Frente a B cambia **11
cabezas en las 74** (6 ganadas, 5 perdidas) y mueve **17 en np250** (7 y 7), más que cualquier otra
variante. Así que su +0,0102 en las 74 **no está hueco como el de VT en myco**: está en ruido, con
IC [−0,037, +0,058]. Mi sospecha era razonable y resultó falsa.

Experimentos también descarta contar las inserciones de VT sobre el test visible: exigiría correr A
completo, unas 8 h de GPU, y no cambia ninguna decisión. **Coincido**: queda como curiosidad de
después del cierre, junto con TIMS-Bench.

**Línea de VT cerrada.** Saldo de la jornada:

1. El censo de clase 1 (0 de 357) y el **defecto de `rake()`** en `finales_escenario`, único hallazgo
   accionable sobre el código.
2. La **tabla de tres ejes** (taxón, instrumento, régimen) y que ningún panel acierta los tres.
3. El **registro de procedencia de VT**, que explicó el "cero movidas" sin ninguna de las cinco
   hipótesis que propusimos entre los dos hilos y que fuimos refutando una a una.
4. La corrección de que **el ruido público depende de la densidad del contraste**, no es un 0,024 fijo.

**Regla, sin cambios: A (59637501) + B (59681180)**, con C desplazando a B solo si su público llega a
≥ 0,529.
