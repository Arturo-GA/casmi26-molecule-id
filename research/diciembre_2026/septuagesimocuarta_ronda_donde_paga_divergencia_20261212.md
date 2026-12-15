# Ronda 74 — Cuántas cabezas divergentes y en qué subconjuntos pagan

Fecha: 12-dic-2026. Encargo del coordinador: cuántos puestos 1 divergentes conviene tener entre A y
B, y en qué subconjuntos del test privado es más probable que A y B difieran **con ganancia**.
Script: `donde_paga_la_divergencia.py`. La línea de las 21 queda cerrada (ronda 73).

## El resultado exacto, sin simular

En una molécula donde las cabezas difieren hay tres casos y solo uno paga:

| caso | probabilidad | RR de A | RR de B | ganancia de la pareja |
|---|---|---|---|---|
| acierta la cabeza de A | a | 1 | ≤ 1/2 | **0** (el máximo ya lo daba A) |
| acierta la cabeza de B | b | ≤ 1/2 | 1 | **1 − E[RR·A·\|·no cabeza] = 0,819** |
| no acierta ninguna | 1−a−b | parecido | parecido | ≈ 0 |

Con E[RR | la verdad no es la cabeza] = 0,18133 medido sobre el reparto de las 357 limpias. O sea:
**la divergencia no vale por ser divergencia; vale exactamente en la fracción `b` de los casos en que
la cabeza de B acierta y la de A no.** Esto es lo que mi modelo de la ronda 54 tenía mal, y es lo que
hace que la pregunta "cuántas cabezas divergentes conviene" no tenga una respuesta numérica sin
conocer `b`.

Cota superior por molécula (oráculo, inalcanzable porque el máximo se toma sobre el **total** de la
submission, no molécula a molécula):

| b | k = 5 | k = 19 | k = 40 | k = 80 | k = 150 |
|---|---|---|---|---|---|
| 0,100 | 0,00149 | 0,00566 | 0,01191 | 0,02382 | 0,04465 |
| 0,200 | 0,00298 | 0,01131 | 0,02382 | 0,04763 | 0,08931 |
| 0,311 | 0,00463 | 0,01759 | 0,03703 | 0,07407 | 0,13888 |
| 0,400 | 0,00595 | 0,02262 | 0,04763 | 0,09526 | 0,17862 |

La simulación de la ronda 72.2 da +0,00433 para b = 0,311 y k = 19, es decir **el 25 % de la cota**.
Esa pérdida de tres cuartas partes es el precio de tener que elegir una submission entera y no la
mejor molécula de cada una.

## Respuesta a la primera pregunta

**Cuántas conviene: todas las que se consigan sin bajar `b`, y la restricción no es el número sino la
calidad.** Con b ≈ a la ganancia crece sin techo en el tramo medido (k = 150 → +0,0123 de MRR,
+0,194 de bronce). Con b por debajo de a la ganancia es diminuta y **decrece** al crecer k, porque el
déficit de B se acumula y B deja de ganar nunca; en ese cuadrante el óptimo está entre k = 19 y
k = 40, justo donde ya estamos.

Las 19 actuales no son una elección sino lo que producen dos tuberías reales. Fabricar más
divergencia poniendo la segunda candidata de cabeza es O-2, retirada en la ronda 54: eso fabrica
divergencia con b ≈ 0,13 contra a ≈ 0,39, el peor cuadrante de la tabla.

## Respuesta a la segunda pregunta: dónde puede pagar

Tres condiciones, y la divergencia útil vive solo en su intersección:

1. **La cabeza no puede estar bloqueada.** La guarda `_LIB_GUARD = 0,825` fija el puesto 1 cuando hay
   acierto fuerte de biblioteca, así que ahí A y B coinciden por construcción: cero divergencia
   posible. La divergencia vive por definición en la banda `lib_max < 0,825`.
2. **La verdad tiene que estar en la lista.** En las 85 de 357 (23,8 %) donde no está, las dos listas
   valen casi cero y el máximo no rescata nada. Queda el 76,2 %.
3. **La verdad tiene que estar arriba.** Como el pago es `1 − RR_A`, la ganancia es máxima cuando la
   cabeza de B es la verdad, y se desvanece si la verdad está en el puesto 15 de las dos listas. Es
   decir, paga en el subconjunto donde la verdad está en los dos o tres primeros puestos de alguna de
   las dos: el 46,2 % del panel (111 + 54 de 357) tiene la verdad en los dos primeros.

Y hay un cuarto rasgo, inferido del dato de hoy: **STRAT reordena 351 de 607 listas y no cambia
ninguna cabeza**, así que las 19 divergencias las producen capas de más abajo que leen posiciones de
los puestos 2 a 25. Las moléculas candidatas a divergir son entonces las que STRAT reordena **y**
cuyo reordenamiento cruza alguno de los umbrales de esas capas. Eso acota el subconjunto a algo
bastante concreto: listas reordenadas por STRAT, con `lib_max < 0,825`, y con la verdad arriba.

**Esto sigue siendo inferencia.** Las dos mediciones que la cerrarían, las dos pedidas ya a la PC:

- el reparto de las 19 cabezas divergentes (acierta A / acierta B / ninguna), que da `b` directo;
- la fracción del panel con `lib_max < 0,825` y, dentro de esa banda, la tasa de verdad-en-los-dos-
  primeros. Con esos dos números el subconjunto queda dimensionado en vez de descrito.

## Lo que esto no cambia

La acción sigue siendo la misma y es la de siempre: **marcar a mano 59637501 y 59681180**. Lo que la
ronda añade es por qué la pareja está bien elegida: B gana donde A no mira (los puestos 2 a 25, de
donde viene su +0,0155 en limpio) y sus 19 cabezas distintas son incidentales, no peores, así que
estamos probablemente en el cuadrante bueno de la tabla.
