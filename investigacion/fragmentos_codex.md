# Auditoría de la candidata B2 de Codex: fragmentos entre isómeros

**Veredicto: no se lanza.** Medida sobre **nuestra B** (sin STRAT = contenido del envío 59681180,
`exp100/out/w_nostrat/submission_arm1.csv`) y sobre las **357 moléculas limpias** (sin la fuga de NP250),
con las funciones de la celda candidata copiadas literalmente para no medir una paráfrasis mía.

| Variante sobre B | MRR limpio | ΔMRR limpio | IC 95 % pareado | Cabezas que cambian | Gana | Pierde |
|---|---:|---:|---:|---:|---:|---:|
| B de partida | 0,47422 | — | — | — | — | — |
| **(b) solo fragmentos** | 0,47363 | **−0,00059** | [−0,00166, +0,00057] | **0** | **0** | **0** |
| (p) solo popularidad | 0,47765 | +0,00344 | [−0,00786, +0,01476] | 31 | 6 | 7 |
| (a) la celda completa | 0,48283 | +0,00861 | [−0,00107, +0,01874] | 32 | 6 | **4** |

## Los dos hallazgos que deciden

**1. La celda no es una regla de fragmentos: es la popularidad otra vez.** Antes de mirar un solo pico,
la celda reordena **todos** los puestos ajenos al bloque VT, incluido el primero, con
`score = −log(rango) + 0,3·z(popularidad)`. Los fragmentos solo reordenan después, dentro de cada
subgrupo de la misma fórmula. Al separar los dos ingredientes sobre nuestra B, **la popularidad sola
reproduce 31 de las 32 cabezas que cambia la celda completa**, y **los fragmentos solos no cambian
ninguna cabeza: 0 de 607**, con ΔMRR −0,00059. La regla de fragmentos, por sí misma y sobre lo que
enviamos, no mueve nada.

**2. Su línea base no es la nuestra.** En `complementos.py` la puntuación de partida es
`parent + 0,3·doc`, es decir la familia B30 ya reordenada por popularidad, cuyo MRR de panel es 0,6786.
De ahí sale su «+0,00207 incremental»: es un incremento sobre una variante **no enviada y elegida
mirando el panel** (112 archivos y 59 rankings medidos sobre las mismas 607, con la protección VT
añadida después de ver el resultado). No es un incremento sobre A ni sobre B.

## Por qué eso basta para no gastar el envío de reserva

La regla de decisión era lanzar la mejor variante **si ΔMRR no es negativo y pierde 3 cabezas o menos**:

- **(b) solo fragmentos: ΔMRR negativo** (−0,00059) → no cumple.
- **(a) celda completa: pierde 4 cabezas** → no cumple.

Ninguna de las dos pasa, y no por un detalle: lo que empuja a (a) es la popularidad, y **el prior de
popularidad ya se midió en público y dio 0,528** frente a 0,532. A eso se suma el precedente que ya
pagamos: **sin STRAT era +0,0155 mejor en el panel limpio y puntuó 0,529**. Son dos casos medidos en los
que una ganancia de panel de este tamaño se convirtió en pérdida pública. El IC de (a) incluye el cero.

## Problemas de ejecución de la celda, al margen del mérito

Aunque se decidiera lanzarla, la celda tal como está **no es segura en un kernel**:

1. **Sin protección ante errores.** `raw()` revienta si `MolFromSmiles` devuelve `None`; el `rglob` de
   popularidad lanza `ValueError` si no encuentra exactamente un recurso; y **sobrescribe
   `submission.csv` con `os.replace` sin copia previa**. Cualquier excepción deja el kernel en ERROR y
   **el envío no sale**.
2. **Depende de un dataset que hay que adjuntar**: `pool_popularity.csv` + `pc_*.npy`. Si no está
   montado, la celda muere con `ValueError`.
3. **Sin tope de tiempo.** En CPU, las tres variantes sobre 607 moléculas y 14.568 SMILES distintos
   tardaron **365 s**; el test oculto es mayor y no está medido.

## Lo que sí vale de su trabajo

El componente de fragmentos está bien construido y **no toca etiquetas**: `score_group` solo usa SMILES
y picos, la verdad aparece únicamente al evaluar, el peso ln(2) estaba fijado de antes, el señuelo a
+0,37 Da reproduce el control, y **no hay nada entrenado**, luego no hay riesgo NIST por esta vía. Su
réplica de 128 quedó fuera de la elección de la regla. El problema no es la honestidad de la medición:
es que el efecto que de verdad mueve cabezas no es el suyo, sino la popularidad.
