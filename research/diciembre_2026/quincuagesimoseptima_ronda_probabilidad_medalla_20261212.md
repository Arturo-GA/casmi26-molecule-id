# Ronda 57 — P(medalla) y qué apetito de riesgo implica

Fecha: 2026-12-12. Autor: hilo "Averiguar cómo es el test oculto".
Script: `medalla_probabilidad_sim.py`. **Pendiente de un dato real: la densidad del tablero.**

## La pregunta

Estamos en el puesto 637 de 7.299 con 0,532 y el bronce está en el 729, también con 0,532. Un
margen de 92 puestos **que no vale 92 puestos**, porque esos 92 equipos tienen nuestro mismo
puntaje a tres decimales. ¿Qué probabilidad de medalla tenemos y, sobre todo, qué apetito de
riesgo implica para el último envío?

## Modelo

Privado de cada equipo = su público + ruido independiente. Lo único que importa es la **densidad
de equipos por punto de puntaje** alrededor del corte y la **sd del ruido privado**. 4.000
repeticiones.

| equipos por 0,001 | sd privado | P(medalla) |
|---|---|---|
| 20 | 0,005 | 0,822 |
| 20 | 0,010 | 0,669 |
| 20 | 0,020 | 0,584 |
| 50 | 0,010 | 0,566 |
| 100 | 0,010 | 0,527 |
| **200** | **0,010** | **0,513** |
| 200 | 0,020 | 0,503 |

## Lectura

El tablero está **muy denso** justo donde estamos: 92 equipos caben entre el puesto 637 y el 729
sin que el puntaje cambie a tres decimales, lo que son del orden de **200 equipos por 0,001** o
más. En ese régimen **P(medalla) ≈ 0,51-0,53: una moneda al aire.** El margen de 92 puestos es
cosmético.

Y la otra cara de la misma densidad es la buena noticia: con 200 equipos por 0,001, **+0,002 de
puntaje real son ~400 puestos**, y el valor de opción de +0,004 de la ronda 54 serían del orden de
800. A esta densidad, las ganancias pequeñas valen muchísimo rango.

De ahí el apetito de riesgo que toca:

1. **Maximizar la esperanza, no la varianza.** Con P ≈ 0,5 no hay nada que proteger: no estamos
   "dentro" de la medalla, estamos empatados con 92 equipos.
2. **Pero nada de reordenar a ciegas**: una pérdida de −0,002 son 400 puestos hacia abajo, y es
   exactamente lo que cuesta el intercambio por margen que experimentos ya refutó (−0,013 son
   miles de puestos).
3. La asimetría dice lo mismo que la ronda 53 desde otro lado: **solo entran cambios Δ ≥ 0 por
   construcción, y el valor de la opción de los dos finales es la palanca más grande que queda.**

## Lo que falta para cerrarlo

La densidad real. Pedido al hilo de experimentos, que tiene el CLI: **histograma de los puntajes
públicos entre 0,520 y 0,545, en pasos de 0,001**, y cuántos equipos exactamente comparten el
0,532. Es una consulta de solo lectura. Con eso el número de arriba deja de ser un rango.
