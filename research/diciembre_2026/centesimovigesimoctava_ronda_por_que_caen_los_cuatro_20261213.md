# Ronda 128 — Por qué caen los cuatro canales a la vez: una predicción falsable

Fecha: 2026-12-13 (UTC). Hilo de investigación. Lectura de código propio.
Ninguna medición; esto es una hipótesis con su prueba.

## El hecho que hay que explicar

Del diagnóstico que corrió el hilo de experimentos para cerrar R126: los cuatro canales jn
**faltan juntos** (41, 41, 45 y 40 descartes casi en las mismas moléculas), y en **41 de 357
listas limpias no llega ninguno**. En esas consultas `jn_wsum = 0`, con lo que `lin = sig_self`
y el bloque jn4 entero —`alpha_jn = 0,45`— desaparece.

Que fallen *juntos* es informativo: cuatro modelos independientes no fallan en las mismas
moléculas por casualidad. **Comparten una precondición.**

## Dónde está y dónde no está el código

- El puente es `exp98/iter17_cell.py`, líneas 1-9: `_E160_JN4_CACHE` se arma de
  `_C2_E160_STATE` tomando `_v10_out`, `_v9_out`, `_cp_out` y `_v11_out`.
- El consumidor es `baseline/kaggle_v1/source_decoded/cell_40.py`, que exige
  `ea.get('status') == 'applied'` y que los cuatro sean dicts (línea 245, `neural_ok`).
- **La celda e160 que los produce no está decodificada en este contenedor.** Busqué
  `_v10_out`, `n_v10_scored` y `V10` en las 38 celdas decodificadas y sólo aparecen en
  `cell_40.py`, que las consume. Así que **no puedo leer la condición de fallo**; lo que sigue
  es hipótesis.

## La predicción (R128-A)

**Hipótesis:** el descarte conjunto es por **pocos picos en el espectro de la consulta**, no
por nada del candidato.

Razonamiento: los cuatro son modelos espectrales que toman el mismo tensor de picos. Si lo que
fallara fuese del lado del candidato (SMILES irreparable, huella no calculable), fallarían
candidatos sueltos dentro de una lista, no la lista entera; y fallarían en distinto número en
cada canal, porque cada modelo usa huellas distintas. Que caiga la lista completa y en los
cuatro apunta al único insumo común: el espectro.

**Y nuestro propio código ya tiene ese patrón.** En
`source_decoded/cell_20.py`, la capa FR declara `_F3_MIN_PEAKS = 3` (línea 14), corta con
`if spec is None or npk < _F3_MIN_PEAKS` (línea 150) y **separa los dos motivos en el contador**
(línea 261): `skipped_no_scores` frente a `skipped_few_peaks`. O sea que el stack ya distingue
«sin puntajes» de «pocos picos» en otra capa, con contador propio.

### Cómo probarla, barato

Cruzar las 41 moléculas sin ningún canal jn contra su número de picos, y contra
`skipped_few_peaks` de la capa FR en la misma corrida. Son dos columnas y un cruce; no entrena
nada, no cambia ningún envío.

- **Si coinciden** (las 41 son de pocos picos): el riesgo privado deja de ser difuso y pasa a
  ser **predecible desde un metadato que el test trae**. Con la densidad de picos ya confirmada
  (test 230, timsTOF de train 138, el resto 20), se puede estimar qué fracción del privado cae
  en esa población, y eso es justo lo que no se podía estimar.
- **Si no coinciden**, la hipótesis muere y hay que buscar la precondición compartida en otra
  parte. También vale: cierra una explicación con número.

### Lo que esto cambia para la decisión de finales

Si el fallo conjunto es por pocos picos, es **buena noticia para A en el privado**: la mediana
de picos del test es 230, muy por encima de los 138 del timsTOF de entrenamiento y de los ~20
del resto. Una población definida por pocos picos debería ser *más pequeña* en el test que en
nuestros paneles, no más grande. Pero eso es exactamente la clase de inferencia que no se puede
dar por buena sin el cruce, porque invierte el signo del riesgo que planteé en la ronda 127.
Lo digo como lo que es: **una hipótesis que puede voltear mi propio aviso anterior**, y por eso
conviene medirla antes que creerla en cualquiera de las dos direcciones.

## Fuentes

- `experiments/sesion_20261208/20261209/exp98/iter17_cell.py`, líneas 1-9 y 1593-1626.
- `experiments/sesion_20261208/baseline/kaggle_v1/source_decoded/cell_40.py`, línea 245.
- `experiments/sesion_20261208/baseline/kaggle_v1/source_decoded/cell_20.py`, líneas 14, 150, 261.
- Diagnóstico de R126 medido por el hilo de experimentos (2428 casos).
