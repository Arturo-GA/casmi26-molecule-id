# Ronda 56 — cuánto cuesta no marcar los dos finales a mano

Fecha: 2026-12-12. Autor: hilo "Averiguar cómo es el test oculto".
Script: `automarcado_coste_sim.py`.

## La pregunta

Está pendiente que Arturo marque a mano los dos envíos finales antes del domingo. Si no los marca,
Kaggle elige los dos **de mejor puntaje público**. La ronda 50 midió que la sd de la diferencia
entre dos envíos en el público es **0,0231**, o sea que el público casi no distingue calidad. La
pregunta es qué se pierde dejándoselo a esa elección.

## Medido

Inventario simulado parecido al real: 12 envíos del linaje A (que difieren entre sí en 3 cabezas)
y 3 del linaje B (19 cabezas de diferencia frente a A), todos de la misma calidad verdadera, y
puntaje público = calidad + ruido de sd 0,0231. 6.000 repeticiones, 275 moléculas privadas.

| opción | E[privado] | frente a un solo envío |
|---|---|---|
| un solo envío | 0,4322 | — |
| **auto-elección por puntaje público** | 0,4347 | +0,00249 |
| **marcar a mano uno de cada linaje** | 0,4364 | +0,00413 |

**Coste de no marcar: −0,0016.** Y la razón está a la vista: la auto-elección escoge **dos envíos
del mismo linaje en el 65,6 % de los casos**, porque hay cuatro veces más envíos de A que de B y
el ruido público decide. Dos envíos del mismo linaje difieren en 3 cabezas en vez de 19, y tiran
casi todo el valor de la opción.

## Lectura

- **−0,0016 es una vez y media la distancia a la plata** (0,001). Marcar a mano es, hoy, uno de
  los movimientos más grandes que quedan, y no cuesta cómputo: son dos casillas.
- La regla es simple: **un envío de cada linaje**, no los dos de mejor público. El público no
  sabe cuál es mejor (0,0231 de ruido frente a diferencias de 0,003), pero sí sabemos cuáles
  difieren entre sí.
- Lo que la auto-elección **no** hace es elegir basura: al ordenar por público, las ablaciones
  malas (0,483 sin VT, 0,529, 0,530) se quedan fuera solas. El daño es únicamente la pérdida de
  diversidad, no el riesgo de marcar un envío roto.

## Supuestos

Los dos linajes tienen la misma calidad verdadera en la simulación. Si uno fuera claramente mejor,
marcar a mano gana todavía más, porque la auto-elección puede dejar fuera al bueno por ruido
público. El tamaño exacto depende del inventario real de envíos, que no veo desde aquí: con más
envíos de B la pérdida sería menor.
