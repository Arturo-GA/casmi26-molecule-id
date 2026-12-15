# Ronda 71 — ¿Está roto el panel, o solo su parte contaminada?

Fecha: 2026-12-12. **Dato** = verificado; **inferencia** = mía. Esta ronda no es búsqueda
externa: es una pregunta sobre nuestro instrumento de decisión, que es lo más valioso que
queda por arreglar antes de elegir mañana.

## Los dos hechos que hay que reconciliar

**Dato (del hilo de experimentos, hoy).** Las dos capas que el panel premiaba se midieron al
revés en público:

| Cambio | Panel | Público |
|---|---|---|
| sin VT | **+0.025** | **−0.049** |
| sin STRAT | **+0.019** | **−0.003** |

**Dato (mi cuenta, ronda 68).** El público son ~130 moléculas. El intervalo de la diferencia
emparejada depende de cuántas cabezas cambia la modificación:

| Cabezas que cambian | Cabezas esperadas en 130 | IC95 de la diferencia |
|---|---|---|
| 5.3 % (A vs B) | 7 | **±0.020** |
| 10 % | 13 | ±0.027 |
| 20 % | 26 | ±0.038 |
| 30 % | 39 | ±0.038 a ±0.047 |

**Lectura conjunta.** El −0.049 de "sin VT" está **fuera** de ese intervalo incluso en el
escenario más ruidoso, así que es señal real, no ruido: el panel se equivocó de **signo**. El
−0.003 de "sin STRAT", en cambio, está **dentro** del ruido: ahí el público no dice nada, ni a
favor ni en contra.

**Inferencia importante, y es incómoda para las dos partes.** No tenemos un instrumento bueno
y uno malo. Tenemos un panel que **invirtió el signo** en un cambio global, y un público que
**no resuelve** diferencias pequeñas. Por eso coincido con la decisión de priorizar cobertura:
los cambios de cobertura mueven cabezas identificables, y se pueden auditar una por una sin
confiar en el promedio de ninguno de los dos instrumentos.

## La pregunta que nadie ha hecho, y que es barata

El panel de 607 incluye **np250, que está contaminado**: 248 de 250 de sus moléculas están en
train. Eso es el **41.2 %** del panel. Una capa como VT, cuyo efecto depende de si la molécula
está memorizada o es nueva, es exactamente el tipo de cambio que un panel con 41 % de
memorizadas puede medir al revés.

**R71 (post-hoc, sobre los puntajes ya guardados, minutos):** volver a leer **esas mismas dos
ablaciones** en tres poblaciones separadas:

1. las **357 limpias** (p294 + p63);
2. las **74 timsTOF** (myco + mycoext), que son el instrumento del test;
3. **np250** sola, como contraste.

Tres resultados posibles, y los tres son útiles:

- **Si en las 357 limpias, o mejor aún en las 74, el signo ya coincide con el público
  (negativo)**, entonces el panel **no está roto**: lo estaba su parte contaminada, y la regla
  para mañana es simple: leer todo en las 357, y preferentemente en las 74.
- **Si el signo sigue siendo positivo en las 74**, entonces el desacuerdo es de **química o de
  instrumento**, no de contaminación, y hay que decir claramente que el panel no puede decidir
  cambios globales, solo cabezas.
- **Si np250 sola explica toda la inversión**, queda documentado que cualquier medición futura
  que la incluya es sospechosa, y eso también vale para las métricas históricas del proyecto.

**Costo:** son los mismos puntajes guardados, filtrados por panel. No hay recómputo de canales,
ni GPU, ni red. Es la medición más barata que queda y la que más mejora la calidad de la
decisión final.

**Lo que NO propongo.** No propongo volver a tocar VT ni STRAT. La pareja ya está acordada
(A + B). Esto es sobre **el instrumento**, para saber cuánto creerle mañana a cada número.

## Fuentes

- Cifras de las dos ablaciones y su lectura pública: hilo de experimentos, hoy.
- Contaminación de np250 (248/250 en train) y composición del replay de 607: censos previos de
  este hilo.
- Mi cuenta del ruido del público: ronda 68, con SD del rango recíproco 0.4143 y 130 moléculas.
