# Ronda 58 — con el tablero real: la limpieza "que no valía nada" vale ~200 puestos

Fecha: 2026-12-12. Autor: hilo "Averiguar cómo es el test oculto".
Scripts: `medalla_tablero_real_sim.py`, `dominancia_empate_sim.py`.
Dato de partida: el tablero completo medido por el hilo de papers
(`vigesimotercera_ronda_tablero_20261212.md`): **1.035 equipos empatados en 0,532** (puestos 424 a
1.458), 72 en 0,533, 629 en 0,531, bronce en el **730** de 7.304.

## 1. P(medalla) con la distribución real

Privado de cada equipo = su público + desviación propia. 4.000 repeticiones:

| sd privado-público | solo A | A + B (k = 19) | ganancia |
|---|---|---|---|
| 0,005 | 0,478 | 0,534 | **+0,056** |
| 0,010 | 0,451 | 0,507 | +0,056 |
| 0,015 | 0,420 | 0,477 | +0,056 |
| 0,020 | 0,393 | 0,450 | +0,056 |

Dos cosas. **P(medalla) con A solo es 0,39-0,48**, no el 0,51 que estimé en la ronda 57 con una
densidad inventada: el tablero real es cinco veces más denso de lo que supuse en el peor caso.
Y **tener B sube la probabilidad 5,6 puntos**, de forma estable en todo el rango de ruido. Esa es
la moneda de verdad: no +0,004 de MRR, sino **+5,6 puntos de probabilidad de medalla**.

## 2. Lo que corrige la ronda 53

En la ronda 53 dije que limpiar los 50 puestos muertos "no es la jugada" porque vale +0,0002 de
MRR. **Era un error de unidades.** En MRR es una décima de cabeza; en **rango**, contra un empate
de 1.035 equipos, es otra cosa completamente.

Un cambio Δ ≥ 0 por construcción, contra un bloque de rivales con el mismo puntaje, es
**estrictamente dominante**: o nos deja empatados (y conservamos el desempate por antigüedad, que
hoy nos pone en el 637, dentro del bronce) o **los superamos a todos** y caemos en el 423 o mejor,
rozando la plata. No existe el caso malo.

Y la probabilidad de que ocurra lo bueno no es pequeña. De los 50 puestos muertos medidos sobre el
panel de 607, el 45 % cae en las ~275 moléculas privadas:

| | |
|---|---|
| P(mejora **estricta** en el privado) | **0,863** |
| ganancia media de MRR privado | +0,00020 |

> **Con probabilidad 0,86 superamos a los 1.035 equipos y pasamos del puesto 637 al 423 o mejor.
> Con 0,14 quedamos exactamente donde estamos. Nunca peor.**

Ese es, con mucho, el mejor cociente de valor por hora que queda en el proyecto, y el trabajo ya
está hecho: los puestos están identificados.

## 3. La regla que sale de aquí

**Todo cambio Δ ≥ 0 por construcción hay que aplicarlo a los DOS finales, sin excepción**, por
pequeño que parezca en MRR:

1. Vaciar los puestos muertos (los 50 medidos).
2. Deduplicar bajo la clave de la métrica antes de truncar a 25.
3. Verificar que los SMILES del CSV son los del pool byte a byte (ronda 52).

Y al revés: **cualquier cambio que pueda perder es mucho peor de lo que parecía**, porque bajar
0,001 nos saca del bloque de 0,532 hacia abajo, al 1.459 o peor, fuera del bronce. La asimetría
contra los cambios que reordenan es brutal, y confirma que experimentos hizo bien en cerrar el
intercambio por margen (−0,013 son miles de puestos).

## 4. Honestidad

- Que los 1.035 equipos tengan un privado idéntico al nuestro es la **inferencia** del hilo de
  papers (mismo notebook público, receta publicada en el foro hace dos días). Si en realidad son
  variantes, el empate se rompe solo y el bloque no nos protege; pero entonces la limpieza Δ ≥ 0
  sigue ayudando igual, solo que compra menos rango.
- El 0,863 sale de suponer que los 50 puestos muertos caen al azar entre consultas y posiciones.
  Si estuvieran concentrados en consultas que ya aciertan en el puesto 1, no valdrían nada. Es
  comprobable en una pasada: **en cuántas de las 50 el puesto muerto está por encima de la
  respuesta conocida del panel.**
- Los P(medalla) absolutos dependen de la sd privado-público, que nadie conoce. Lo robusto es la
  **diferencia** de +5,6 puntos por tener B, que es igual en todo el rango.

---

## RETIRADA (2026-12-12, 17:42 UTC)

Experimentos corrigió las dos premisas de esta ronda y las dos eran mías:

1. **Los 50 puestos muertos no existen.** Medición de hoy (`relleno_ventana_corta.md`): 0 de
   15.175 puestos fuera de la ventana de masa, y de la limpieza quedan 4 listas con menos de 25
   candidatas y 1 duplicado; cero sales, cero ilegibles, cero vacías. El valor es del orden de
   0,0001, no de 0,0002 repartido en 50 puestos.
2. **Kaggle ordena por el puntaje completo, no por el redondeado a tres decimales**, así que los
   1.035 equipos que muestran 0,532 **no están empatados** y no hay bloque protector. Nuestro 637
   viene de decimales, no de antigüedad.

**El titular de esta ronda ("P = 0,863 de pasar del 637 al 423") queda retirado**: era aritmética
correcta sobre premisas falsas. Lo que sobrevive es que lo que puede perder sale caro y que tener
dos finales distintos suma. Los números rehechos están en
`sexagesima_ronda_medalla_corregida_20261212.md`.
