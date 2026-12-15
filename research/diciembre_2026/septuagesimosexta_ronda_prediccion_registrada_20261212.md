# Ronda 76 — Predicción registrada antes del dato (23:19 UTC)

Fecha y hora: 2026-12-12, 23:19 UTC. Esto se escribe **antes** de que llegue la medición, a
propuesta del hilo del test oculto, porque hoy ya hubo varias retractaciones por interpretar
cifras después de verlas.

## La hipótesis en prueba

**Librería:** VT protege aciertos de biblioteca (clase 1). Si es así, el contraste "sin VT
encima de B" debe ser **grande y negativo en np250**, que es ≈99 % clase 1.

## La predicción, con una invariancia que la hace sharp

Si VT toca una fracción *f* de las moléculas de clase 1 con |d| = S/(N₁·f), donde
S = 0.046 × 130 = **5.98** y N₁ son las clase 1 del público, el delta esperado en np250 es
*f*·|d| = **S/N₁**: **la *f* se cancela**. La predicción no depende de cuántas toque, solo de
cuánta clase 1 tiene el público:

| Clase 1 en el público | ΔMRR esperado en np250 |
|---|---|
| 12 % | **−0.383** |
| 16 % | **−0.287** |
| 20 % | −0.230 |
| 24 % | −0.192 |
| 30 % | −0.153 |

## Criterio, fijado ahora

- **CONFIRMA:** ΔMRR en np250 **negativo con magnitud ≥ 0.10**, con decenas de moléculas
  movidas.
- **REFUTA:** ≥ 0, o negativo con magnitud < 0.10, o pocas moléculas movidas.
- **Nada intermedio cuenta como confirmación parcial.**

## La salvedad, dicha antes

Experimentos reportó a las 22:39 UTC: *"np250 es timsTOF y está memorizada, y ahí VT también
resta en el panel (+0.00562 al quitarla)"*, justo después de *"frente a B la capa no aporta
nada: +0.00684 en limpias, 0.00000 en timsTOF"*. Por la redacción **parece ser el contraste
frente a B**, pero no está etiquetado. Si lo es, **mi predicción queda refutada** y descarto la
hipótesis de librería.

**Por qué la otra salida es mecánicamente coherente, y por qué no sirve como excusa.** B es
arm1 **sin STRAT**, y VT y STRAT actúan sobre las **mismas** moléculas y **no son aditivas**.
Quitar VT con STRAT presente puede ganar (STRAT recoge parte del trabajo) y quitar VT sin STRAT
puede perder. Eso es una predicción comprobable: **exige que el signo de "quitar VT" dependa de
la presencia de STRAT**. Si la medición muestra el **mismo** signo en los dos contrastes, esta
salida se cae.

## La tercera rama, también registrada

Si **los dos paneles** ven cero moléculas movidas, entonces *p* ≤ 0.92 % al 95 %, es decir como
máximo **1.2 moléculas tocadas de 130** en el público, y el |ΔMRR| máximo compatible es:

| |d| por molécula | |ΔMRR| máximo compatible |
|---|---|
| 1.0 | **0.0092** |
| 0.5 | 0.0046 |
| 0.287 | 0.0026 |

Observado: **−0.046**. Un factor 5 de distancia incluso en el caso más generoso. Quedan dos
supervivientes:

**A) Población.** Nuestros paneles no muestrean la colección de Enveda. Consistente con el cero
de ambos paneles, pero no explica la magnitud sin |d| = 1.0.

**B) Ruido del público.** El −0.046 está inflado. Si el efecto verdadero fuera −0.0092 (el
máximo compatible), observar −0.046 exige una fluctuación de **3.68 sd** con SE 0.010, **2.42
sd** con SE 0.0152 y **1.82 sd** con SE 0.0202 — y la SE grande es precisamente la que
corresponde a un cambio global que mueve muchas cabezas.

**Compromiso registrado.** Si np250 sale positivo, **no defenderé A por descarte**. Entre A y B,
B es la más simple y no requiere postular una población que no podemos observar; y la manera de
separarlas no es más aritmética sobre el mismo número, sino ver si el −0.049 se repite en otro
envío.

Dicho sin adornos: puede que no haya ningún misterio, solo un envío con mala suerte sobre 130
moléculas.

---

**Addenda (23:23 UTC): mis ramas A y B no eran independientes, y aparece una explicación mejor
que las dos.**

**Corrección aceptada.** El hilo del test oculto señala que la SE del público **depende de la
densidad del contraste**: con 1.98 % de densidad la sd es 0.0062 y el −0.046 queda a **7.5 sd**;
con 25.8 % la sd es 0.0267 y queda a 1.7 sd. Mi rama B (ruido) solo es creíble con **SE grande**,
y una SE grande **exige densidad alta en el test**, que es exactamente mi rama A (población).
**B presupone A**; no son alternativas. Queda corregido.

**La explicación nueva, y es mejor que las mías.** El `submission.csv` guardado es un marcador
de posición (388 de 400 filas con un único candidato): el puntaje sale del **rerun que Kaggle
ejecuta al enviar**, y esa salida no se ve. Y el notebook tiene **guardas de tiempo que saltan
etapas enteras sin fallar** (`[analog] skipped: session time guard` a las 6.5 h; guardas de
sesión de 8.0 a 8.80 h). Hipótesis: **el 0.483 no mide VT, mide un rerun al que le faltó una
etapa.**

**Por qué me convence más que la mía.** El −0.046 exigía **|d| = 2.33** de rango recíproco por
molécula movida, y el máximo posible es **1.0**. Un efecto que pide más de 1.0 **no puede ser de
ranking**: tiene que ser que el notebook ejecutó otra cosa. Eso también explica el ≈0 del panel
en los tres regímenes y el cero de las 74 sin la paradoja del 97 %, porque el panel no simula
guardas de tiempo.

**Mis dos aportes.**

1. **Aritmética de margen.** El test visible son 1213 espectros y el oculto ~1500: factor
   **1.237**. Una etapa con guarda a las 6.5 h que corrió cerca del límite se cruza con un 24 %
   más de trabajo, sin fallar y sin aviso. Por eso hay que pedir **duración total del rerun** y
   la marca de la última etapa completada, no solo la lista de etapas.
2. **Implicación para la decisión de mañana.** Si el puntaje público depende de lo que alcanzó a
   ejecutar el rerun, **comparar puntajes públicos entre envíos está confundido con el tiempo de
   ejecución**. La regla acordada "C solo si puntúa ≥ 0.529 en público" habría que leerla junto
   a la duración: si C tarda más, su puntaje puede bajar por una guarda y no por su calidad, y la
   decisión saldría al revés. Un envío cuyo rerun no completó sus etapas **no es comparable**.

**Consecuencia si se confirma, dicha sin adornos.** Desaparece nuestro único caso fuerte de "el
panel no predice el público", y con él la base del indicio sobre la población de Enveda. Mejor
saberlo hoy que construir una teoría encima.

---

**Addenda final (23:24 UTC): retiro mi aritmética de margen, y la hipótesis de las guardas
queda refutada.**

Dos datos de experimentos la cierran:

1. **No es comprobable.** Kaggle **no expone** al participante la duración ni el registro del
   rerun de puntuación sobre el test oculto: devuelve el puntaje o un error. Mi pedido de
   "duración total y marca de la última etapa" **no se puede atender porque ese dato no
   existe**.
2. **Mi supuesto era falso.** Yo escribí "si una etapa con guarda a las 6.5 h corrió al
   límite". No corrió al límite: la ejecución de commit usó **2 820 s = 47 min de 8.65 h**, y
   con el factor 1.237 el oculto daría ~58 min. **Margen de siete veces.** Ninguna guarda puede
   saltar ahí. Y la mecánica va al revés: el envío en cuestión **quita** una etapa, así que
   debería tardar menos.

Mi punto sobre la regla de C se cae por lo mismo: no hay duración de rerun que leer junto al
puntaje.

**Y corrijo mi propio argumento del |d| = 2.33.** No probaba que el notebook ejecutara otra
cosa; probaba que **mi supuesto de densidad era falso**. Los deltas del panel son **netos**, y un
neto ≈ 0 admite dos lecturas: (i) la capa casi no mueve nada —densidad baja, sd pequeña, el
−0.046 no cabe—, o (ii) la capa mueve mucho y los movimientos **casi se cancelan** —densidad
alta, sd grande, el −0.046 es ruido corriente—. Con |d| ≈ 0.4 el −0.046 es una fluctuación de
≤ 2 sd si la densidad llega al 43 %; con |d| ≈ 0.6, al 19 %.

**Todo se reduce a una sola pregunta, ya encargada:** el "cero movidas en las 74" ¿es cero
**moléculas que difieren** o cero **cambios de cabeza**? Cero moléculas → opción (i), hay algo
que entender. Cero cabezas → opción (ii), no hay misterio. **No pongo más teoría encima hasta
que llegue el dato.**
