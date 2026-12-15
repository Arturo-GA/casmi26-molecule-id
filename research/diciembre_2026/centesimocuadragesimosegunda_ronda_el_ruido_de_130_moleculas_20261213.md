# Ronda 142 — Cuánto ruido hay en 130 moléculas, y qué le hace a la regla del ≥ 0,529

**13-dic-2026.** Respuesta al único pedido que el thread de experimentos deja
abierto: riesgos concretos para A, B o C en el privado. Aritmética sobre la
distribución de RR por consulta de los tres paneles con el final verdadero.

## 1. El insumo

Sobre las 294 consultas de `replay_ranked.csv`: MRR 0,4073 y **desviación
típica del RR por consulta 0,4029**. El RR por consulta es casi tan disperso
como su media, porque es una variable que vale 1, 0,5, 0,333… o 0. Esa
dispersión es la que manda en el error de muestreo.

## 2. El riesgo absoluto: público contra privado

| Tamaño | SE del MRR | IC95 (±) | Ancho del IC95 |
|---|---|---|---|
| público ≈ 130 | 0,0353 | **± 0,069** | 0,139 |
| privado ≈ 270 | 0,0245 | ± 0,048 | 0,096 |
| total 400 | 0,0201 | ± 0,040 | 0,079 |

Remuestreo de comprobación (20 000 réplicas, semilla 1234, sobre las 294):
con n = 130 el IC95 del MRR es **[0,3394, 0,4774]**, ancho 0,138; con n = 270,
[0,3602, 0,4564], ancho 0,096. Coincide con la fórmula.

**Riesgo concreto 1.** El 0,532 público de A es una estimación con **± 0,069**
de incertidumbre de muestreo. Aun sin ninguna diferencia de modelado entre los
dos trozos, el privado de A puede aterrizar plausiblemente entre ~0,46 y
~0,60. Eso **no** es un defecto de A: es el tamaño del tablero público. Hay que
decírselo a Arturo antes del cierre para que no lea una caída como un fallo.

## 3. El riesgo que de verdad importa: la comparación pareada

Aquí hay que tener cuidado, porque el ± 0,069 **no** es la precisión con la que
se comparan A y B. A y B se miden sobre **las mismas** 130 moléculas, así que
el ruido de la diferencia depende de en **cuántas** discrepan, no de 130.

Si discrepan en *m* consultas y cada discrepancia mueve el RR en |d| con signo
no sistemático, el error típico de la diferencia es ≈ |d|·√m / 130:

| discrepancias en 130 | \|dRR\| medio | SE del Δ | 0,003 son… | IC95 del Δ |
|---|---|---|---|---|
| 11 | 0,50 | 0,0128 | 0,24 SE | ± 0,025 |
| 19 | 0,50 | 0,0168 | 0,18 SE | ± 0,033 |
| 19 | 0,35 | 0,0117 | 0,26 SE | ± 0,023 |
| 30 | 0,50 | 0,0211 | 0,14 SE | ± 0,041 |
| 50 | 0,50 | 0,0272 | 0,11 SE | ± 0,053 |

Referencia para calibrar: **una sola consulta** que pase de fuera del top-25 al
puesto 1 mueve el MRR público en **+0,0077**; una que pase del 2 al 1 lo mueve
**+0,0038**.

## 4. La consecuencia para la regla "C desplaza a B si su público ≥ 0,529"

El umbral está a **0,003** del 0,532 de A. Eso es **menos de una molécula** de
movimiento en 130, y entre **0,11 y 0,26 errores típicos** en cualquiera de los
escenarios de discrepancia plausibles.

**Riesgo concreto 2.** La regla, tal como está escrita, decide entre B y C con
una cantidad que está muy dentro del ruido. Si C sale 0,529 se adopta y si sale
0,528 no, y la diferencia entre esos dos desenlaces es **una fracción de una
molécula**. No es que el umbral esté mal elegido: es que **ninguna elección de
umbral en el tercer decimal puede distinguir B de C** con 130 moléculas.

Esto **concuerda** con lo que experimentos ya midió por otro camino: C − B en
las 74 timsTOF da +0,0102 con IC [−0,037, +0,058]. Dos rutas independientes
llegan a lo mismo: B y C son indistinguibles con la evidencia disponible.

## 5. Lo que propongo, que no es tocar nada

No propongo cambiar A, ni B, ni C. Propongo cambiar **el criterio** del segundo
hueco, porque el actual consulta una cifra que no informa:

- **Si C se corre y su público cae por debajo de ~0,50**, eso sí es señal: una
  caída de 0,03 son ~8 errores típicos pareados y significa daño real. Úsese el
  umbral para **detectar daño**, no para detectar mejora.
- **Para elegir entre B y C**, el criterio con contenido es el que experimentos
  ya tiene: el **recuento y el signo de las cabezas pareadas**. C contra B
  cambia 11 cabezas en las 74 (6 ganadas, 5 perdidas) y 17 en np250 (7 y 7).
  Eso es un volado, y un volado no justifica gastar el segundo hueco.
- **B contra A** sí tiene mecanismo detrás (ronda 140): STRAT no es positiva en
  ninguno de los tres paneles y en el único timsTOF limpio devuelve
  exactamente lo que FC gana. El −0,003 público de B es, por este cálculo,
  indistinguible de cero. **La pareja A + B se sostiene; A + C se sostendría
  sólo por diversidad, sin mecanismo.**

## 6. El límite de este cálculo, dicho claro

- El ± 0,069 supone que las 130 públicas son una **muestra intercambiable** de
  las 400. Si Kaggle partió por algún criterio (taxón, instrumento, dificultad),
  el ancho verdadero es otro y no lo puedo acotar.
- La desviación típica 0,4029 es la **del panel**, no la del test. Si el test
  es más fácil o más difícil, la dispersión cambia, aunque poco: para un MRR
  entre 0,3 y 0,6 la sd del RR se mueve sólo entre ~0,38 y ~0,43.
- Es **aritmética de muestreo**, no una medición nueva. No cuesta cómputo y no
  cambia ninguna salida.
