# Ronda 71 — Dónde están los puntos que faltan

Fecha: 12-dic-2026. Datos del hilo de experimentos: reparto de la verdad en las **357 moléculas
limpias** del replay de A, que marca MRR 0,44106. Script: `reparto_verdad_techos.py`.

| grupo | n | % | 1/r medio | aporta hoy | techo si subiera al puesto 1 |
|---|---|---|---|---|---|
| puesto 1 | 111 | 31,1 % | 1,0000 | 0,31092 | — |
| puesto 2 | 54 | 15,1 % | 0,5000 | 0,07563 | +0,07563 |
| puestos 3-5 | 51 | 14,3 % | 0,2611 | 0,03730 | +0,10556 |
| puestos 6-25 | 56 | 15,7 % | 0,0766 | 0,01202 | +0,14484 |
| fuera de lista | 85 | 23,8 % | 0 | 0 | +0,23810 |

El MRR reconstruido suponiendo reparto uniforme de puestos dentro de cada rango da 0,43588 frente al
0,44106 observado (−0,00518), lo que dice que dentro de cada tramo la verdad está algo **más arriba**
de lo uniforme. No cambia las conclusiones.

## Los dos techos

- **Reordenar sin recuperar nada**: 272 de 357 = **0,76190**. Queda un margen de **+0,32084** sobre
  lo que marcamos hoy, todo él alcanzable sin añadir una sola candidata nueva.
- **Recuperar las 85 que faltan**: **+0,23810** adicionales, y eso sí exige mejor recuperación.

Dicho de otro modo: **tres cuartas partes de lo que nos falta ya está dentro de nuestras listas** y
el problema es el orden, no el catálogo. Eso encaja con todo lo medido en la campaña: R34 ganaba en
fórmula cerrada (MRR 0,649 con la respuesta presente) y se desplomaba en abierto (0,337), y R37 no
encontró ningún peso de fusión distinto de cero contra la base pública.

## Por qué eso no se traduce en una jugada para el lunes

El techo del puesto 2 son 75,6 milésimas, que a 1,3 puntos porcentuales de bronce por milésima
(ronda 70, válido solo para ganancias pequeñas) serían una barbaridad. Pero ese techo solo se cobra
si sabemos **cuáles** 54 de las 165 veces que la verdad está en los dos primeros puestos hay que
intercambiar, y eso está medido y es negativo:

- En el replay real de `b_fusion_k`, en el decil de margen más estrecho el puesto 1 acierta 0,39 y
  el puesto 2 acierta 0,13; el puesto 1 gana en 9 de 10 deciles, y 31 cabezas cambiadas costaron
  −0,013 (ronda 54, propuesta O-2 retirada).
- La discriminación de isómeros cercanos es justamente lo que R34 no consiguió fuera de la fórmula
  cerrada, y lo que los terpenoides (ronda 64) y los flavonoides (ronda 63) dicen que no se puede
  sacar del MS/MS sin tiempo de retención ni movilidad, que el test no da.

Así que el mapa dice **dónde** está el oro y la evidencia dice que **no tenemos la pala**. Para
ponerlo en escala: bastaría capturar una vigésima parte de la bolsa del puesto 2 (unas 3,8 milésimas,
tres cabezas de 54) para valer unos 5 puntos de bronce. Nada de lo medido en toda la campaña captura
ni eso de forma fiable.

## Lo que sí acota AD-3

AD-3 (cobertura de aductos del canal COV de 2 a 6) no toca el orden: ataca la bolsa de **fuera de
lista**, y solo la parte ciega de ella. Con 15 moléculas ciegas en el panel de 357, su techo
absoluto es 15/357 = 0,042 si recuperase y pusiese primeras **todas**, y hoy ese grupo ya marca
0,29569. La puerta de la ronda 70 (+0,0125 de MRR en el grupo ciego para valer una milésima total)
es una octava parte de ese techo, así que es una puerta exigente pero no imposible.

## Cierre de P-4

Experimentos cierra el riesgo P-4 del pre-mortem con datos: **97 de las 400 moléculas del test
tienen las dos polaridades** (24 %, mucho más de lo que suponía), y en el panel las listas mixtas
rinden **mejor** que las de solo positivo (0,480 frente a 0,412). Así que `mode = mean(mode) ≈ 0` no
está haciendo daño observable. Queda cerrado. Matiz honesto: la comparación está confundida con el
número de espectros, porque una molécula con las dos polaridades trae más espectros y por tanto más
información; lo que la medición descarta es que la polaridad mixta sea un lastre, no que el promedio
de polaridad sea la mejor codificación posible. Sin envío nuevo previsto, no vale la pena separarlo.

También anotan que **APRIOR es un prior de aductos** (bosque aleatorio de 300 árboles, KEEP1), no de
popularidad, y que puntúa a todas las candidatas, así que la regla `nanmin` no le afecta.
