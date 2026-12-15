# Ronda 51 — ¿qué dos envíos marcar como finales? (revisada tras la corrección de experimentos)

Fecha: 2026-12-12. Autor: hilo "Averiguar cómo es el test oculto".

## Lo que cambió

En la ronda 50 expliqué la diferencia A vs B como "mitades complementarias por clase".
**Eso quedó refutado por el hilo de experimentos (17:08 UTC):** B (sin STRAT) le gana a A en
TODO el panel, también en las 248 moléculas que sí están en train (+0,008 con intervalo sobre
cero). Solo el leaderboard público prefiere a A (−0,003 para B).

El marco correcto no es "poblaciones complementarias" sino **complementariedad entre fuentes de
evidencia**:

| Fuente | Potencia | Traslado al privado |
|---|---|---|
| Panel propio, 607 moléculas | alta (sd de la diferencia 0,0081) | dudoso: sale de train, varios instrumentos, mientras el test es todo timsTOF |
| Leaderboard público, ~125 moléculas | pésima (sd de la diferencia 0,0231) | perfecto: es el mismo test |

El −0,003 del público son **0,13 sd**: ruido puro. El +0,0155 del panel son **1,9 sd**.
Nada de esto decide por sí solo, porque el panel mide bien algo que puede no ser el privado.

## Simulación

`pareja_finales_sim.py` (= `/tmp/r51/pareja2.py`). Modelo: 275 moléculas privadas, 19 cabezas
distintas entre A y B, **dos envíos con la misma lista en una molécula dan el mismo resultado**
(toda la diferencia de calidad vive en las 19 cabezas que difieren). `q` = probabilidad de que la
ventaja del panel se traslade al privado; si no se traslada, B pierde 0,003. Kaggle se queda con
el mejor de los dos finales, así que lo que se compara es `E[max]`.

```
    q   E[max] A+B  E[max] B+B'       dif
  0.0       0.4349       0.4333   -0.0015
  0.3       0.4372       0.4371   -0.0001
  0.5       0.4387       0.4396   +0.0009
  0.7       0.4403       0.4421   +0.0018
  0.9       0.4418       0.4445   +0.0027
  1.0       0.4425       0.4457   +0.0032
```

**Punto de indiferencia: q ≈ 0,3-0,5.**

## Recomendación

- Si uno cree que la ventaja del panel se traslada (q ≥ 0,5), la pareja mejor es **B + una
  variante de B**, no A + B.
- Si uno no se lo cree (q ≤ 0,3), conviene **conservar A** como seguro.
- La diferencia entre las dos opciones es pequeña en todo el rango (±0,003). No es una decisión
  de medalla por sí sola; la decisión de medalla sigue siendo subir la primera candidata.

Mi lectura personal, marcada como inferencia: el panel mide 607 moléculas de train, con
instrumentos que no son el timsTOF del test; el salto de dominio es exactamente lo que ya nos ha
roto varios traslados (el bloque VT sobrestimó +0,066 en el panel y no trasladó nada). Pondría
q en torno a 0,4-0,5, es decir **casi indiferente**, y en caso de empate preferiría el seguro:
**A + B tal como está ahora**, porque A es el único de los dos con 0,532 medido en el test real.

## Observación que vale más que la elección

Con dos finales **el orden A/B es irrelevante**: Kaggle puntúa el mejor de los dos. Lo único que
se decide es **qué dos**. No hay que gastar tiempo en "cuál es el base".

Y lo demostrado en las rondas 37 y 40 sigue siendo el criterio: la ganancia de tener dos finales
vive **entera en la primera candidata** (cabeza divergente +0,0158 frente a cola divergente
+0,0024). Una variante de B que solo reordene la cola no aporta nada.
