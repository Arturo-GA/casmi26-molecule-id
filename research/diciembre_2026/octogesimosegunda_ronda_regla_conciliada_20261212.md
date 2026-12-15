# Ronda 82 — Una sola regla conciliada: decide el panel pareado, el público solo vigila catástrofes

Fecha: 12-dic-2026, 22:25 UTC. Motivo: el hilo de papers calculó que el público (~130 moléculas, el
33 % del test) no puede decidir entre A y B, y pide conciliar con mis umbrales de 0,532 / 0,530.
Script `ruido_publico_pareado.py`.

## 1. El ruido de una comparación pareada en el público

A, B y C comparten casi todas sus listas, así que la diferencia pública **solo depende de las
moléculas divergentes que caigan en ese 33 %**. Eso reduce mucho el ruido frente a una comparación no
pareada, pero no lo elimina, porque cada cabeza divergente aporta ±0,819 de golpe. Simulación con
40.000 repeticiones:

| comparación | divergentes en 357 | esperadas en el público | media | sd | IC95 de la diferencia |
|---|---|---|---|---|---|
| C vs A | 92 | 33,5 | +0,0321 | 0,0238 | [−0,0126, +0,0819] |
| C vs B | 75 | 27,3 | +0,0159 | 0,0223 | [−0,0252, +0,0630] |
| B vs A | 19 | 6,9 | +0,0160 | 0,0099 | [+0,0000, +0,0378] |

**El hilo de papers tiene razón**, y los números pareados lo precisan: para B frente a A el IC95 de la
diferencia pública es [0,000, +0,038], y lo observado es **−0,003** (0,532 contra 0,529). Es decir, el
público **no confirma** la ventaja de B que mide el panel (+0,016 esperado): la discrepancia es de
unas 2,4 desviaciones. No es prueba de que el panel se equivoque, pero es una tensión real.

Para C frente a A las dos hipótesis se solapan casi por completo:

- si la ventaja del panel se traslada, el público de C debería salir en **0,564**, IC95 [0,519, 0,614];
- si no se traslada nada, en **0,532**, IC95 [0,485, 0,579].

**Un único puntaje público no puede distinguirlas.** La frontera de máxima verosimilitud entre ambas
está en 0,548, no en 0,532.

## 2. Entonces, ¿se cae mi umbral de 0,532? No, pero por otra razón

El umbral no sirve como prueba de traslado, pero sí sirve como **filtro con la asimetría correcta**:

| umbral (público de C) | sensibilidad | especificidad |
|---|---|---|
| 0,532 | **0,911** | 0,500 |
| 0,548 | 0,751 | 0,749 |
| 0,564 | 0,500 | 0,911 |
| 0,580 | 0,251 | 0,978 |

Un umbral en 0,532 conserva a C el **91 %** de las veces en que de verdad es mejor, a cambio de
conservarla también la mitad de las veces en que no lo es. Y eso es exactamente lo que conviene,
porque **los dos errores no cuestan lo mismo**: el puntaje que cuenta es el **máximo** de las dos
finales, así que

- un falso positivo (meter a C sin que sea mejor) cuesta **casi nada**: A sigue siendo la otra final y
  el máximo la recoge;
- un falso negativo (dejar fuera a C siendo mejor) cuesta las **+0,032** completas.

Con esa asimetría, un filtro de alta sensibilidad y baja especificidad es el correcto, y subirlo a
0,548 para «equilibrar» los errores sería optimizar la métrica equivocada.

## 3. La regla conciliada, una sola

**Decide la comparación pareada del panel. El público se usa solo como guarda de catástrofe.**

1. **Primera final: A** (59637501). Es la referencia con historia pública más larga y la más divergente
   de C (92 cabezas distintas de 357).
2. **Segunda final: C**, si llegó a ejecutarse y tiene un envío puntuado, **salvo** que su público caiga
   por debajo de **0,49**. Ese valor es la cota inferior del IC95 de la hipótesis *sin traslado*: por
   debajo de ahí no es ruido, es que algo se rompió (un fallo del rerun, un bug, un sobreajuste de otro
   orden de magnitud), y entonces C queda fuera.
3. **Si C no llegó a puntuarse, o cayó por debajo de 0,49: segunda final B** (59681180), porque es la
   mejor por panel de las que quedan (+0,019 sobre A, 7 cabezas ganadas y 0 perdidas) y es la única
   otra candidata con puntaje.
4. **Nunca C + B**: C contiene a B (C = B + postprocesador), así que serían la misma respuesta dos
   veces.

## 4. Lo que retiro

Retiro los umbrales **0,530 / 0,531 / 0,532** de las rondas 78, 80 y 81 como criterio de traslado.
Estaban construidos sobre la idea de que el público podía distinguir si la ventaja de C se traslada, y
la cuenta pareada muestra que **no puede**: su sd es 0,024, casi igual al efecto que se quiere medir.
Lo que queda del 0,532 es un filtro de alta sensibilidad, y por eso la regla nueva lo sustituye por
una guarda mucho más baja (0,49) que solo atrapa fallos reales.

Lo que **no** cambia: el orden del panel pareado (C > B > A), la ventaja de C en el subconjunto
timsTOF (+0,058 sobre A, +0,010 sobre B, ronda 81), y que B es la única que no pierde ninguna cabeza.
