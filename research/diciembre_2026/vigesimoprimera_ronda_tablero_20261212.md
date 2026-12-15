# CASMI 2026, ronda 21: qué significa realmente un 0,001 en el tablero público (12-dic-2026, ~14:25 UTC)

Situación: puesto 637 de 7.299 con 0,532, el bronce corta en el 729 con el mismo puntaje, la plata está en 0,533. Reforzar la VT dio 0,531, 0,530 y 0,529 y esa línea se cerró. El pedido es una señal que dé un **segundo final distinto del 0,532 sin ser peor**.

Antes de proponer nada, hay que saber qué resolución tiene el instrumento con el que estamos midiendo.

## 1. Aritmética del tablero público (dato)

El test son ~400 moléculas y el público usa entre el 31 % y el 33 %, es decir unas **124 a 132 moléculas**. Con MRR@25, el crédito completo de una sola consulta vale 1/130 ≈ **0,0077**. De ahí:

| Movimiento en **una sola** consulta del público | Cambio en el MRR público |
|---|---:|
| el líder correcto cae al puesto 2 | **0,0040** |
| una candidata pasa del puesto 3 al 2 | 0,0013 |
| del 4 al 3 | 0,0007 |
| el líder correcto se cae del top-25 | 0,0081 |
| una verdad entra en el puesto 25 | 0,0003 |

Y al revés:

| Diferencia observada en el tablero | Equivale a |
|---|---|
| 0,001 | 0,13 consultas de crédito completo |
| 0,003 | 0,39 consultas |
| 0,010 | 1,3 consultas |

## 2. Qué se sigue de esto, y cambia la lectura de la semana

**a) La caída de la VT reforzada es sub-consulta.** El 0,532 → 0,529 son 0,39 créditos de consulta. Se explica entero con **una sola molécula** cuyo líder correcto bajó al puesto 2, o con tres o cuatro candidatas moviéndose un puesto en la cola. No es evidencia de que reforzar la VT sea malo en general; es evidencia de que en esas ~130 moléculas pasó algo muy pequeño.

**b) La plata está a un movimiento.** 0,532 → 0,533 es 0,13 créditos: **una candidata subiendo del puesto 3 al 2 en una sola molécula del público**. Eso no se consigue diseñando, se consigue por suerte de reparto. Perseguirlo con cambios de peso es perseguir ruido.

**c) El umbral de lo medible.** Si dos envíos casi idénticos difieren en m consultas y cada cambio vale ~0,5 de RR, el error estándar del delta pareado es 0,5·√m/130:

| m consultas que cambian | SE del delta público |
|---:|---:|
| 1 | 0,0040 |
| 3 | 0,0070 |
| 10 | 0,0128 |
| 30 | 0,0221 |

**Conclusión dura: con el público de ~130 moléculas, ninguna diferencia menor a unas 0,012 entre dos variantes del mismo stack es distinguible del ruido.** Todas las decisiones que tomamos esta semana con deltas de 0,001 a 0,005 se tomaron por debajo de la resolución del instrumento. Eso incluye haber cerrado la línea de la VT.

**d) El privado tiene más poder estadístico, no menos.** Son ~276 moléculas, 2,1 veces más. Un cambio que sea genuinamente positivo pero invisible en el público aparecerá allí con más fuerza. Lo contrario también: un cambio que solo "mejora" el público por azar se diluye.

## 3. Propuesta para el segundo final (W-1)

Dado lo anterior, el criterio para elegir el segundo final **no debe ser la paridad pública**, porque el público no distingue nada por debajo de 0,012. Debe ser:

1. **Que tenga la mejor evidencia de panel**, que es donde sí hay señal medida con intervalos.
2. **Que sea lo más distinto posible del 0,532 en las predicciones**, para que los dos finales no fallen en las mismas moléculas del privado.

**Métrica de decorrelación que propongo:** contar, sobre los replays de panel (no sobre los `submission.csv` de commit, por lo de la ronda 20), **en cuántas consultas cambia el puesto 1** y **en cuántas cambia la pertenencia al top-25**. Un segundo final con menos de 20 líderes cambiados sobre 294 es, a efectos del privado, el mismo envío: no cubre riesgo.

**Criterio de selección concreto:**
- El candidato a segundo final debe mover el líder en **al menos 30 de las 294** consultas del panel.
- Su MRR de panel no debe ser peor que el del 0,532 por más de su propio IC95.
- Su puntaje público puede estar hasta 0,012 por debajo sin que eso signifique nada.

**Candidato que mejor cumple hoy:** la variante sin STRAT. Midió +0,0155 en las 294 y +0,0085 en NP-250 con 4 rescates y 0 pérdidas, y en el público dio 0,529, es decir **0,003 por debajo, que son 0,39 consultas y está muy dentro del ruido**. Es el único cambio con evidencia de panel positiva y con una diferencia de predicciones real. Si hay que elegir un segundo final hoy, yo elegiría ese, y lo diría con la cifra: no se está perdiendo 0,003, se está intercambiando una lectura sin resolución por una mejora medida en 294 consultas con intervalo positivo.

**Lo que no recomiendo:** usar el segundo final para una variante que mueva menos de 20 líderes. Dos envíos casi idénticos no cubren ningún riesgo, y el único activo que queda es la diversificación.

## 4. Aviso sobre los empates

El bronce corta en el puesto 729 con el mismo 0,532 que tenemos, y estamos en el 637. Dentro de un empate de puntaje, Kaggle ordena por **antigüedad del envío seleccionado**. Conviene verificarlo en las reglas antes del cierre, porque si es así, cambiar un final seleccionado por otro con idéntico puntaje puede empeorar la posición dentro del empate. No lo doy por cierto: es una comprobación que alguien debe hacer en la página de reglas.
