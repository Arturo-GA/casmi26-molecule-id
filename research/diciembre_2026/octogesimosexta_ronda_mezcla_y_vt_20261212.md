# Ronda 86 — La inversión de VT no la explica la mezcla de clases, y qué pasa con B sobre A

Fecha: 2026-12-12, 18:15 hora de Perú (23:15 UTC). Hilo: "Averiguar cómo es el test oculto".
Pedido del coordinador (23:08 UTC). Scripts: `mezcla_no_explica_vt.py`, `valor_segundo_puesto.py`.

## 1. La hipótesis del hilo de papers no cierra aritméticamente

Hipótesis: la inversión de VT (panel +0,025, público −0,049) la explica el 41 % memorizado (np250).

Quitar VT **sube en los dos regímenes**: +0,036 en np250 (memorizadas) y +0,025 en las 357 limpias
(ninguna en train). Si el efecto transfiere por régimen, el público predicho es
`w1·0,036 + (1−w1)·0,025`, y eso es positivo para **cualquier** w1:

| Peso de la clase 1 (w1) | Predicho | z del observado (−0,049) |
|---|---|---|
| 0,00 | +0,0250 | −3,08 |
| 0,16 | +0,0268 | −3,16 |
| 0,41 (el del panel) | +0,0295 | −3,27 |
| 1,00 | +0,0360 | −3,54 |

Usando el subpanel timsTOF para la clase 2 (+0,010), el mínimo sobre todo el rango es **+0,0100**.
**Ninguna mezcla de clases 1 y 2 produce un número negativo.** En el escenario más favorable a la
hipótesis queda un residuo de **−0,059, o sea 2,5 sd de ruido público**, sin explicar.

¿Y la clase 3? Para cerrar la cuenta con clase 3 haría falta que quitar VT costara entre
**−0,11 y −0,72 de MRR por molécula** de clase 3 según su proporción. Imposible: nuestras sondas de
generación pura dieron MRR **0,007 y 0,000** en ese régimen (ronda 76). No hay ahí 0,1 de MRR que
perder. **La clase 3 queda descartada como causa.**

## 2. Entonces, ¿qué dice la discrepancia sobre la mezcla real del test?

**Casi nada, y eso es el hallazgo.** El efecto tiene el **mismo signo** en memorizadas y en no
memorizadas, así que la inversión no discrimina entre composiciones: es casi invariante a la mezcla.
La divergencia vive en una dimensión que el panel **no abarca**: la población de moléculas (nuestras
librerías son extractos comunes; el test es la colección de Enveda) y, en menor medida, el
instrumento. Mover la estimación de clases con este dato sería leer la señal equivocada.

La única inferencia que sí permite, y es débil: VT es una capa de **prior de población**, y su
remoción perjudica en el test mientras ayuda en nuestras librerías. Eso sugiere que el prior de VT
**encaja mejor con la población del test que con la nuestra**. Es un indicio suave y favorable sobre
qué clase de población es la colección de Enveda; no es una medida.

## 3. ¿Queda tocada la ventaja de B sobre A medida en las 74 timsTOF?

**Sí, y hay que dejar de citarla.** No porque la calibración la contradiga de forma indirecta, sino
por algo más simple: **B tiene su propio puntaje público**, medido en el test real, y dice −0,003,
no +0,0335. Cuando existe una medición directa sobre la población objetivo, el panel no aporta nada
a esa comparación concreta. El +0,0335 de las 74 timsTOF **no es la base de la pareja** y no debería
presentarse como tal.

Lo que sí sostiene a B, calculado solo con públicos. Con máximo de dos finales, el segundo puesto
vale `E[(X − A)⁺]`:

| Candidata | Público | P(> A) | Valor del segundo puesto |
|---|---|---|---|
| 508 `tail_only` | 0,532 | 0,500 | +0,00957 |
| "VT en todas" (59724575) | 0,531 | 0,483 | +0,00908 |
| **B (59681180)** | 0,529 | 0,450 | **+0,00815** |
| C, si saliera 0,540 | 0,540 | 0,631 | +0,01410 |

Las tres primeras caben en **0,0014** de diferencia: el público **no las separa**. Así que el
desempate lo da el panel con sus cuentas de cabezas (B 7-0 y 2-0 en timsTOF; el 508, 4-13), que es
exactamente lo que hizo experimentos. La regla no cambia.

**Corrección a mi ronda anterior:** dije que el 508 era "un casi duplicado de A" y que por eso no
aportaba nada al segundo puesto. Lo retiro: su número de divergencias es comparable al de B, así que
no es un casi duplicado en el sentido que importa. El motivo válido para descartarlo es el que dio
experimentos (4-13 en cabezas, y le falta la cabeza FRNet), no el mío.

## 4. Conclusión para la pareja

Sin cambios: **A + B**, con C desplazando a B solo si su público es ≥ 0,529. Lo que cambia es la
**justificación** de B, y conviene que quede así en el expediente:

- A: el mejor público.
- B: su público está **a la par de A dentro del ruido** (−0,003 con sd 0,024), con valor esperado de
  segundo puesto +0,008, y el panel la respalda con la única evidencia que no vimos evaporarse, la de
  "no pierde ninguna cabeza".
- **No citar el +0,0335 del panel timsTOF.** El propio público de B lo contradice.

## 5. Lo que esta ronda no es

- No es una nueva estimación de la mezcla de clases; es un argumento de por qué este dato **no sirve**
  para estimarla.
- El modelo "el efecto transfiere por régimen" es el de la propia hipótesis que se pone a prueba; si
  el efecto no transfiere por régimen, la hipótesis se cae igual, por otro motivo.
- Las cifras de panel y los públicos son del hilo de experimentos; yo solo hice la aritmética.
