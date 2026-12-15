# Ronda 138 — El reordenamiento por procedencia, rehecho contra el final verdadero

**13-dic-2026.** Repetición de la ronda 98, que usaba `submission_reference.csv`.
Esta versión usa `replay_ranked.csv`. **Control de que la base está bien leída:**
los MRR base salen 0,4499 / 0,3458 / 0,2825, idénticos a los de la ronda 130
(0,449869 / 0,345760 / 0,282456). Antes salían 0,4562 / 0,3073 / 0,2539 y
no cuadraban con nada.

## 1. La operación

Reordenamiento **estable y conservador del conjunto**: de los 25 candidatos
emitidos, primero los que aparecen en alguna de las dos listas de motor
guardadas (`engine1_initial_verified.json`, `eng_lists.json`) y al final los
"forasteros". No se añade ni se quita ninguna candidata. Orden relativo
dentro de cada bloque: el que ya tenía A.

## 2. Censo de forasteros (cambia mucho)

| Panel | candidatos | forasteros | % |
|---|---|---|---|
| CIeaD | 4951 | 1946 | **39,3 %** |
| myco | 1275 | 360 | **28,2 %** |
| rypar | 1075 | 451 | **42,0 %** |

En la ronda 98 estas cifras eran 17,9 / 19,6 / 15,3 %. El final verdadero
contiene **mucho más** material no rastreable a las dos listas de motor que
el archivo que yo miraba por error.

## 3. Dónde está la verdad cuando está dentro de los 25

| Panel | verdad es de motor | verdad es forastera | rangos de esas |
|---|---|---|---|
| CIeaD | 154 | 6 | 3, 5×2, 6, 8, 9 |
| myco | 38 | **0** | — |
| rypar | 20 | 2 | 2, 3 |

**8 de 220 verdades recuperadas son forasteras.** Es decir: degradar a los
forasteros cuesta poco y puede ganar mucho, porque el 96,4 % de las verdades
está en el bloque que sube.

## 4. Resultado

| Panel | MRR base | MRR reordenado | Δ | Top1 |
|---|---|---|---|---|
| CIeaD | 0,4499 | 0,4650 | **+0,0151** | 64 → 66 |
| myco | 0,3458 | 0,3631 | **+0,0173** | 11 → 12 |
| rypar | 0,2825 | 0,2924 | **+0,0100** | 8 → 9 |
| **ponderado (294)** | | | **+0,0147** | **83 → 87** |

**Intervalo por remuestreo (20 000 réplicas, semilla 1234, sobre las 294
consultas):** Δ = **+0,014730**, IC95 **[+0,006313, +0,023892]**. No cruza cero.

**Desglose por consulta:** 282 de 294 listas cambian de orden; **61 mejoran,
8 empeoran, 225 quedan neutras.** Razón 7,6 a 1 a favor.

## 5. Por qué esto importa ahora

- Es **más fuerte** que la versión errónea (+0,0147 frente a +0,0106), no más
  débil. De las ocho rondas que tuve que rehacer, es la primera que mejora.
- Es **positivo en los tres paneles**, incluido myco, el único panel timsTOF
  limpio, y myco es además el que más gana.
- Es exactamente la forma que el thread de experimentos pidió: **una sola
  función, sin entrenar, conservadora del conjunto, y con control exacto**
  (si el bloque de forasteros se deja en su sitio, se reproduce A bit a bit).
- Es la única cosecha positiva que he medido **en la cabeza**: +4 Top1 sobre
  294, frente a los +2 que todo el stack de 18 capas consigue (ronda 137).

## 6. Las objeciones honestas

1. **El panel no predice el tablero** (ronda 131, cinco de cinco fallos). Esto
   es una medición de panel y hay que decirlo así. Lo que la sostiene no es el
   signo sino la coherencia en los tres ejes y el IC que no cruza cero.
2. **La objeción de VT ya fue contrastada** en la ronda 99 y sigue en pie:
   26 de 28 cabezas forasteras ya existían antes de que VT corriera. Esa
   comprobación usaba el archivo malo, así que hay que rehacerla; queda apuntada.
3. **Factibilidad en el test oculto.** La operación depende de poder
   reconstruir en tiempo de ejecución qué candidata vino de los motores. En el
   panel eso está en dos JSON guardados. En Kaggle tiene que salir del propio
   pipeline. Esto es una pregunta para experimentos, no para mí: si la
   procedencia no se puede recuperar dentro del notebook, la línea muere ahí.
4. **No tengo el eje np250** para esta operación. Sin él, la regla de los tres
   ejes no se puede aplicar entera, y lo digo en lugar de disimularlo.
