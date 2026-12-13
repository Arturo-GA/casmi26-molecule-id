# np250 no predice el público: lo predice **al revés**, y el orden es una inversión exacta

Medido el 2026-12-13 con `exp102/np250_tabla.py` → `exp102/np250_tabla.log`. 4000 repeticiones de
bootstrap pareado contra A, semilla 20261213.

La afirmación externa que se quería contrastar es que np250 (`enveda-np-examples`) sería el único
split que predice el orden del público.

## MRR en np250 (n = 250)

| candidata | público | MRR np250 | Δ vs A | IC 95 % pareado | cabezas | gana | pierde |
|---|---|---|---|---|---|---|---|
| A `59637501` | **0,532** | 0,94003 | — | — | — | — | — |
| tail_only `59637508` | **0,532** | **0,93603** | −0,00400 | [−0,01000, +0,00000] | 3 | 0 | 2 |
| B `59681180` | 0,529 | 0,94370 | +0,00367 | [−0,00067, +0,01000] | 3 | 2 | 0 |
| sin VT ≈`59704742` | **0,483** | **0,94565** | **+0,00562** | **[+0,00051, +0,01246]** | 3 | 2 | 0 |
| C `59780274` | sin puntaje | 0,94141 | +0,00138 | [−0,01366, +0,01634] | 17 | 7 | 7 |

## El orden

```
por np250, de peor a mejor:   tail_only  <  A  <  B  <  sin VT
por público, de peor a mejor: sin VT     <  B  <  A  <  tail_only
```

**Es la inversión exacta.** Los cuatro puestos están al revés, uno por uno; la correlación de rangos
es **−1**. La afirmación externa no solo no se sostiene: np250 es, de todos los paneles que tenemos,
**el peor predictor posible del público**, y lo es de forma sistemática, no ruidosa.

El caso extremo lo dice todo: **«sin VT» es la mejor de las cuatro en np250, con el único intervalo
de confianza que no cruza el cero (+0,00562), y es la que se hundió a 0,483 en público** — 0,049 por
debajo de A. Y a la inversa, tail_only es la peor en np250 y empata con A en el primer puesto público.

## Por qué, que es lo que lo hace útil

np250 está en **0,940 de MRR**, o sea prácticamente resuelto. Son moléculas memorizadas: las verdades
ya están en el primer puesto antes de que ninguna capa toque nada. En un panel así **solo se puede
perder**, y por tanto la única cosa que mide es cuánto estorba cada capa a lo que ya estaba bien.
Las capas que ayudan en lo difícil (VT, la cola) molestan algo aquí, y eso las hace parecer peores.

Es el mismo mecanismo que acabó con B4 unas horas antes (ver `b4_negativos.md`): en np250 **inyectar
cualquier cosa degrada**, porque no queda nada que ganar.

## Consecuencia práctica

**np250 se usa solo como control de no-regresión, nunca como criterio de selección**, y una mejora en
np250 **no es evidencia a favor** de una candidata. La regla que ya veníamos aplicando —«si np250
pierde cabezas, no se envía»— sigue siendo correcta, porque usa np250 para lo único que sabe hacer:
detectar daño. Lo que queda prohibido es lo contrario: elegir entre candidatas por su np250.

Dato de paso sobre C: es la única que mueve np250 de verdad (**17 cabezas, 7 ganadas y 7 perdidas**),
contra 3 cabezas de las demás. Mucho movimiento y saldo neutro.
