# Ronda 96 — La fusión de motores: asimetría real, palanca que no lo es

Fecha: 13-dic-2026. Viene de la ronda 94: 10 de las 64 consultas del bloque 2-3 pierden el primer
puesto antes del primer archivo guardado, es decir en el reordenado físico, la expansión P5 o la
fusión entre el Motor 1 y el Motor 2.

## Dato 1 — los dos motores casi nunca coinciden en la cabeza

En CIeaD (200 consultas), comparando la cabeza del *shortlist* inicial del Motor 1, la del Motor 2
(`eng_lists.json`) y la de la lista final:

| Situación | Casos |
|---|---|
| Los dos motores coinciden en la cabeza | **53 de 200 (26,5 %)** |
| Coinciden **y** el Motor 1 acierta | 26, y la final conserva **25 (96 %)** |
| Discrepan **y** el Motor 1 acierta | 47, y la final conserva solo **30 (64 %)** |
| Discrepan y acierta solo el Motor 2 | 6, la final conserva 3 |
| La final acierta sin que ningún motor tuviera esa cabeza | 5 |

O sea: **cuando los motores discrepan, el pipeline pierde 17 de las 47 cabezas correctas del Motor
1**, y en cambio cuando coinciden casi nunca pierde nada. La asimetría es real y está medida.

## Dato 2 — pero la política obvia no funciona

Probé el contrafactual directo: «en caso de discrepancia, la cabeza es la del Motor 1, y el resto
baja un puesto».

| Panel | Discrepancias | Top-1 actual | Top-1 con la política | Δ MRR |
|---|---|---|---|---|
| CIeaD (200) | 147 | 63 | **73** | **+0,0138** |
| Myco (51, timsTOF) | 43 | 10 | 11 | **−0,0063** |
| Rypar (43) | 42 | 8 | 8 | **−0,0023** |
| Ponderado (294) | | | | +0,0080 |

Gana diez cabezas en CIeaD y **pierde MRR en los otros dos paneles**, incluido el único medido con
el instrumento del test. Por la regla de tres ejes, **no merece crédito**: es un efecto de CIeaD.

## Corrección de mi propia lectura

Al ver «17 cabezas correctas perdidas» pensé en +17. El contrafactual da +10 en CIeaD, porque
imponer la cabeza del Motor 1 también destruye las que la final acertaba por otras vías (las 6 del
Motor 2 y las 5 sin motor). La diferencia entre «cuántas se pierden» y «cuántas se ganarían al
cambiar la política» es justo el error que conviene no cometer.

## Lo que queda

1. El **diagnóstico** sí vale y es nuevo: acuerdo de cabeza entre motores del 26,5 %, y la pérdida
   concentrada en la discrepancia. Un indicador de acuerdo entre motores es, por construcción, una
   señal de confianza por consulta.
2. La **palanca** no vale: no se puede decidir la cabeza por motor sin romper los otros paneles.
3. Lo que sí sigue en pie de la ronda 94 es la petición barata: guardar un estado justo después de
   la fusión, para que esas 10 pérdidas dejen de ser invisibles.
