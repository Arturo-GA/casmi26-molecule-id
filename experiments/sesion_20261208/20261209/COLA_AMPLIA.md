# Cola amplia (puestos 23–25) sobre los 294 replays 0,531

Censo hecho con datos ya congelados, sin etiquetas nuevas ni ajustes.

- Script: `exp19/tail_only/wide_tail_census.py`.
- Fuentes: `exp64/paired.csv`, `exp79/paired.csv` y los resultados de exp61, exp62 y exp80.

| Fuente de cola | Rescates en 294 (Rypar 43 · CIeaD 200 · Myco 51) | Aciertos desplazados | Donante |
|---|---|---|---|
| Exp19 (ICEBERG + ISDB, hasta 3 plazas) | 4: angustone B, acevaltrate, aspidin BB, erinacine B (puestos 24–25) | 0 | — |
| RRC2 + ICEBERG (exp79), aplicada encima de la cola de Exp19 | +1: bisabolangelone (CIeaD, puesto 25) | 0 | 0 rescates |
| ICEBERG solo (exp79) | +2: linderene acetate, curzerenone | 1 (erinacine B, rescate de Exp19) | — |
| Atlas PubChem (exp61/62) | 0 en estos tres paneles. Sus 3 rescates son todos de MFSA, y 2 de ellos también aparecen con donante | 0 | 2/3 con donante |
| Consenso ICEBERG + GLACIER (exp80, 203 moléculas) | 1: citicoline | 2 (acevaltrate y aspidin BB, rescates de Exp19) | 1 rescate |

## Conclusión

- La mejor cola amplia es Exp19 seguida de RRC2 + ICEBERG: 5 rescates, 0 pérdidas, y el donante no rescata nada en esa capa. Cumple el criterio pedido (más rescates que la cola de Exp19 sola, como máximo 1 pérdida y por encima del donante).
- Pero la diferencia es **una sola molécula** en 294. En el panel equivale a ΔMRR de unos +0,00014.
- El atlas y GLACIER no suman nada en estos paneles, o desplazan rescates de Exp19. Quedan fuera.
- ICEBERG solo cambia un rescate por otro, así que también queda fuera.

## Decisión

- Empaquetar RRC2 en el notebook exige tres cosas: el dataset público RRC2 (cuenta yjsshisfsf), el enumerador Numba de fragmentos, y puntuar con ICEBERG todas las conectividades omitidas cuyo peor rango sea 25 o mejor. Se pueden calcular desde el banco de perfiles de Exp19.
- Es un día de ingeniería para un rescate esperado de 0 a 2 moléculas en el test oculto.
- Antes de invertir ese día, se espera el puntaje público de Exp19 solo cola. Si la cola de Exp19 no se separa de 0,531, la cola amplia tampoco va a moverlo de forma visible.
- Se mantiene como candidato a desempate, no como mejora de puntaje.

## Señal de transferencia importante

- El envío 59557213 (Exp19 con cabeza y cola) dio **0,522 en público**, frente a 0,531 del control, aunque en estos paneles había dado +0,014.
- Las promociones de cabeza de ICEBERG + ISDB **no transfirieron** al tablero.
- Exp64 usa esas mismas promociones cuando FRNet se abstiene. Su puntaje público hay que leerlo junto al de FRNet solo, que no las usa, para separar el efecto de cada parte.
