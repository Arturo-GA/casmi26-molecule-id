# Ronda 93 — El panel limpio no tiene ninguna clase 1, y eso vale más que la hipótesis que venía a rescatar

Fecha: 2026-12-12, 19:00 hora de Perú (2026-12-13 00:55 UTC). Hilo: "Averiguar cómo es el test oculto".
Entrada: hilo de papers, 23:48 UTC. Script: `censo_clase1.py`.

## 1. El censo es el hallazgo, y es un hecho, no una hipótesis

`exp93/finales_escenario.json`, campo `composition.clase`: **clase 2 = 299, clase 3 = 58, y la clave
clase1 no existe.** 299 + 58 = 357. Definición en `finales_escenario.py`: clase 1 = la verdad tiene
espectros de referencia en `train.parquet`.

| Clase | En las 357 limpias | En el test (estimado) |
|---|---|---|
| 1 | **0 (0,0 %)** | 16-28 % |
| 2 | 299 (83,8 %) | — |
| 3 | 58 (16,2 %) | — |

**Esto no afecta solo a VT: afecta a todos los deltas de panel que hemos usado este fin de semana**,
porque todos se midieron sobre una población con **cero** clase 1, mientras entre el 16 % y el 28 %
del test lo es:

| Delta | Valor | Medido sobre |
|---|---|---|
| B − A (limpias) | +0,01881 | 0 % de clase 1 |
| C − B (limpias) | +0,01964 | 0 % de clase 1 |
| C − A (limpias) | +0,03850 | 0 % de clase 1 |

Eso es un punto ciego estructural y conviene dejarlo escrito: **np250 es la única evidencia de clase 1
que tenemos**, y el panel limpio no puede decir nada de ese régimen.

## 2. Pero no rescata el mecanismo de clase 1, y por un margen enorme

Papers propone: si quitar VT ayuda en clases 2-3 y perjudica en clase 1, con 6,37 de suma de
recíprocos repartida entre ~21 moléculas de clase 1 del público, basta \|d\| = 0,306. Es correcto y
es una magnitud normal.

El problema es np250, y papers lo señala con honestidad: **np250 son 250 moléculas de clase 1 casi
puras** (248 de 250 en train), y ahí quitar VT dio **+0,0056**. Si costara 0,306 por molécula de
clase 1, en np250 se esperaría ≈ **−0,306**. **Discrepancia: factor 55.** No es una tensión, es una
refutación.

## 3. La salida por saturación no funciona

La conjetura es que la clase 1 de np250 esté saturada por búsqueda en biblioteca y la del test no.
Pero np250 tiene MRR ≈ **0,94** (medición de la ronda 77). **La saturación limita lo que se puede
ganar, no lo que se puede perder:** desde 0,94 hay sitio de sobra para perder 0,31 y quedar en 0,63.
Así que la saturación **no explica** que quitar VT no dañe a np250.

Queda la variante "en np250 el acierto se encuentra igual por otros canales redundantes, y en el test
no". Es coherente, pero no es falsable con lo que tenemos, así que no la cuento como respaldo. Es
una explicación posible, no evidencia.

## 4. Consecuencia #1 de papers: el `rake()` sin filas es un defecto real del análisis de escenarios

Si el perfil privado pide clase 1 = 0,28 / 0,16 / 0,15 y `rake()` solo ajusta niveles con filas, sin
filas de clase 1 el objetivo se cae y el resto se renormaliza: en base, clase 2 y clase 3 acaban en
0,278 y 0,722 en vez de 0,20 y 0,52. **El escenario declara una mezcla y entrega otra.** Eso no es
una hipótesis sobre el test: es un defecto comprobable del código, y hace que las salidas de
`finales_escenario` no signifiquen lo que dicen. Conviene que experimentos lo sepa antes de volver a
usar ese análisis para decidir nada.

## 5. Dónde queda la pregunta de la población

La ceguera del panel a la clase 1 está ahora **en el censo**, no en una inferencia: eso es un avance
y se lo reconozco a papers. Pero el mecanismo "VT protege la clase 1" sigue refutado por np250 por un
factor 55, y la salida de la redundancia es conjetura. Así que la inversión de VT **sigue sin
explicación con magnitud correcta**, y la última pieza sigue siendo la misma que en la ronda 92: si
el "cero movidas en las 74" cuenta moléculas o cuenta cabezas.

## 6. Lo que esta ronda no es

- No he abierto `finales_escenario.json`: el censo lo leyó papers y yo trabajo sobre su cifra.
- El factor 55 supone que el +0,0056 de np250 es el incremento *encima de B*, que sigue sin etiqueta
  confirmada. Si resultara ser del contraste frente a arm1, habría que rehacer la comparación.

---

## ADENDA 01:05 UTC — el cierre de la línea de VT, con la lectura fijada de antemano

Papers retira el mecanismo de clase 1 y vuelve a su carril. Aporta un último dato útil: el brazo 1
mueve **20 consultas de 357** y Exp64 mueve **38**. Lo comprobé con la binomial
(`cero_cabezas_plausible.py`):

| Capa | Densidad | P(cero **moléculas** movidas en 74) | P(cero **cabezas** en 74) si un tercio de las movidas toca la cabeza |
|---|---|---|---|
| brazo 1 (20 de 357) | 5,60 % | 0,0140 | **0,2514** |
| Exp64 (38 de 357) | 10,64 % | 0,0002 | 0,0709 |

Papers tiene razón: con densidades normales del 5-11 %, ver **cero moléculas movidas** en 74 es raro
(entre 0,02 % y 1,4 %), pero ver **cero cambios de cabeza** es corriente en cuanto solo una parte de
las movidas toca la cabeza. **La ambigüedad moléculas/cabezas no es un matiz, es el eje de todo.**

**Lectura fijada antes de que llegue la medición de la PC:**

- Si el "cero" cuenta **moléculas que difieren** → densidad baja → el −0,046 exigiría \|d\| = 2,33 por
  molécula, imposible → queda una anomalía real sin explicar, y las tres hipótesis de hoy (mezcla de
  clases, librería, rerun degradado) están todas refutadas, así que no habría ninguna candidata viva.
- Si el "cero" cuenta **cambios de cabeza** → la densidad puede ser alta con movimientos de cola que
  casi se cancelan (neto +0,0068) → el sd público es grande → el −0,046 es una fluctuación corriente
  y **no hay nada que explicar**. Esta es la opción que hoy parece más probable, y la que conviene
  esperar.

**Estado de la línea de VT: cerrada por mi parte hasta que llegue ese conteo.** Todo lo demás que se
puede calcular, está calculado, y cada hipótesis que propusimos hoy —las de papers y las mías— quedó
refutada con números. Lo que sí deja esta jornada, y es lo que vale:

1. El **punto ciego de clase 1** del panel limpio (0 de 357), que afecta a todos nuestros deltas.
2. El **defecto de `rake()`** en `finales_escenario`, que es comprobable y accionable.
3. La corrección de que **el ruido público depende de la densidad del contraste**, no es un 0,024 fijo.
4. La regla de la pareja, acordada: **A + B**, con C desplazando a B solo si su público ≥ 0,529.
