# Ronda 139 — Cuánto del bloque forastero viene de VT

**13-dic-2026.** Respuesta a la pregunta concreta del thread de experimentos
al declinar la ronda 138. Rehace además la ronda 99, que usaba el archivo
final equivocado.

## 1. La línea R98 queda cerrada

El thread de experimentos informa que **el PC ya midió R98 sobre las listas
reales de A y B** (`submission_arm1`, 357 limpias) y dio **−0,017**, rompiendo
6 cabezas en un subpanel. Eso es una medición directa sobre la salida de A;
mis +0,0147 son sobre el linaje de los paneles viejos. **La medición directa
manda. R98 está cerrada en negativo** y no se lleva a envío.

Lo que esto enseña, para el registro: un reorden medido sobre instantáneas de
panel puede salir positivo con IC95 limpio y aun así ser negativo sobre la
salida real. El IC mide la variabilidad de muestreo dentro de un conjunto, no
el error de que el conjunto sea el equivocado. Es el mismo tipo de error que
cometí en la ronda 133, con otra forma.

## 2. La pregunta: qué fracción de los forasteros viene de VT

Para cada candidata emitida en `replay_ranked.csv` que **no** aparece en
`engine1_initial_verified.json` ni en `eng_lists.json` (una "forastera"),
pregunto si su clave ya estaba en la lista de esa consulta en
`submission_before_vt.csv`.

| Panel | forasteras | ya estaban antes de VT | nuevas con VT o después | % nuevas |
|---|---|---|---|---|
| CIeaD | 1946 | 982 | 964 | 49,5 % |
| myco | 360 | **360** | **0** | **0 %** |
| rypar | 451 | 124 | 327 | **72,5 %** |
| **total** | **2757** | **1466** | **1291** | **46,8 %** |

**Casi la mitad del bloque forastero no existiría sin VT o lo que viene
después.** La objeción del thread es sustancialmente correcta: degradar ese
bloque al fondo **es quitar VT a medias**, y quitar VT costó −0,049 en el
tablero cuando el panel decía +0,025.

## 3. Lo mismo, sólo en las cabezas

| Panel | cabezas forasteras | ya antes de VT | nuevas con VT o después |
|---|---|---|---|
| CIeaD | 9 | 8 | 1 |
| myco | 7 | 7 | 0 |
| rypar | 7 | 1 | **6** |
| **total** | **23** | **16** | **7** |

Las 23 cabezas forasteras cuadran exactamente con la ronda 135, que las
recontó contra el final correcto (23, ninguna correcta).

**La ronda 99 decía 26 de 28 (93 %) ya existentes antes de VT. El número
correcto es 16 de 23 (69,6 %).** Mi defensa contra la objeción de VT era más
débil de lo que publiqué, y queda retractada en esa forma.

## 4. El dato que sí es interesante por sí mismo

**En myco, el único panel timsTOF limpio, cero de las 360 candidatas
forasteras es nueva desde VT.** Las 360 ya estaban. En rypar, el 72,5 % es
nueva. Es decir: **VT aporta material nuevo en rypar y prácticamente nada en
myco.**

- **Inferencia, no dato.** Si el test oculto es 100 % timsTOF y myco es el
  único panel timsTOF que tenemos, entonces el aporte de material nuevo de VT
  en el régimen que importa podría ser mucho menor de lo que sugiere el
  promedio de los tres paneles. Eso **no** implica que VT sobre, porque el
  −0,049 del tablero midió exactamente ese régimen y es la evidencia más
  fuerte que existe: VT hace algo que el panel no ve. Lo apunto como
  observación, no como propuesta.
- No propongo tocar VT. Está medido en el tablero y la medición manda.

## 5. Estado

- R98 / ronda 138: **cerrada en negativo** por medición directa del PC.
- Ronda 99: **retractada** en su cifra (26/28 → 16/23).
- No queda ninguna propuesta mía abierta derivada de la procedencia.
