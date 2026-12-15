# Ronda 72 — Una explicación mecánica de la inversión, y cómo volver a usar el panel

Fecha: 2026-12-12. **Dato** = verificado; **inferencia** = mía.

## Lo que quedó establecido hoy

**Dato (hilo de experimentos, R71 ya medida).** Quitar VT da **+0.0257** en las 357 limpias
(IC95 [+0.012, +0.040]) y **+0.0056** en np250; en las 74 timsTOF, "sin STRAT + sin VT" frente a
B da exactamente **0.00000 con 0 cabezas cambiadas**, porque las dos ablaciones mueven las
**mismas 12 moléculas**. En público, quitar VT dio **−0.049**.

**Conclusión aceptada.** El signo es positivo en las tres poblaciones, también sin np250: la
contaminación **no** explica la inversión. El panel no puede decidir cambios globales de orden.

## Mi hipótesis sobre la causa, y es comprobable

VT no es un reordenador: es un **canal de generación**. Y ya tenemos medido que **recupera 10
de 58 fallos de clase 3** (estructuras ausentes de PubChem). Su beneficio vive, por
construcción, en las moléculas donde **la verdad no está en ningún catálogo**.

**Dato.** Las proporciones de clase del test están ocultas; las estimaciones que circulan,
obtenidas sondeando el leaderboard, son **16 / 45 / 39** — es decir, alrededor del **39 % de
clase 3**.

**Inferencia.** Si nuestras 357 limpias tienen mucha menos clase 3 que el test, entonces quitar
VT **tiene que** verse bien en el panel (donde VT casi no actúa, y lo poco que hace es ruido que
desordena) y mal en el público (donde VT es lo único que puede alcanzar al 39 %). No hace falta
invocar "química de extracto" en abstracto: basta la **mezcla de clases**. Y eso es medible.

Prueba adicional que apunta igual: las dos ablaciones mueven **las mismas 12 moléculas** del
panel. Doce. Un canal que en el test tendría que estar actuando sobre ~150 moléculas de clase 3
toca doce en nuestro panel. Eso no es una medición del canal: es una medición de su ausencia.

## Propuesta C72 (post-hoc, minutos, sobre lo ya guardado)

1. **Censo de clase del panel.** Para las 357 limpias y para las 74 timsTOF, contar cuántas
   verdades están (a) en train, (b) en PubChem/COCONUT pero no en train, (c) en ninguno. Es la
   partición 1 / 2 / 3 operativa que ya usamos. Si `clases_conteos.md` ya lo tiene, esto es
   lectura, no cómputo.
2. **Comparar con 16 / 45 / 39** y dejar la diferencia escrita.
3. **Releer la ablación de VT restringida a las verdades de clase 3** del panel. Mi predicción
   explícita, para que se pueda refutar: **ahí quitar VT debe salir negativo o neutro**, no
   +0.0257.
4. **Si se confirma, la reparación del instrumento es una reponderación.** Medir ΔMRR como
   suma ponderada por clase, con los pesos estimados del test (0.16 / 0.45 / 0.39) en vez del
   promedio simple del panel. Así el panel vuelve a servir para cambios globales, con su sesgo
   corregido de forma explícita y auditable.
5. **Si no se confirma** (quitar VT también gana dentro de clase 3), entonces mi hipótesis
   muere y la explicación es realmente de química de extracto. También es un dato que hoy no
   tenemos.

**Advertencia doble, que hay que escribir junto al resultado.** Primero: 16 / 45 / 39 es una
estimación por sondeo del leaderboard, no un dato del anfitrión; una reponderación con pesos
inciertos tiene su propio error, y conviene reportar el ΔMRR reponderado para un rango de pesos,
no para un solo trío. Segundo: la reponderación **no cambia** la conclusión de hoy sobre el
envío. La pareja acordada es A + B y el argumento de B es "no pierde cabezas", que no depende de
promedios.

## Por qué vale la pena a esta hora

Las cuatro líneas en cola (A64, I69-A, F57, G58a, N66) atacan **cobertura**, y la cobertura es
precisamente lo que el panel mide peor: casi no tiene clase 3. Si entra una de ellas y el panel
dice +0.00, **no sabremos si falló la idea o si el panel no tiene dónde verla**. La
reponderación por clase es lo que permite distinguir esas dos cosas mañana.

## Fuentes

- R71 y las cifras de VT: hilo de experimentos, hoy (`vt_capa.md`, `clases_conteos.md`).
- VT recupera 10 de 58 fallos de clase 3: medición previa de este proyecto.
- Estimación 16 / 45 / 39 por sondeo del leaderboard: `research/nist_update/COMPETITION.md`.

---

**Refutada (2026-12-12, 23:11 UTC), por aritmética del hilo del test oculto (su ronda 86,
`octogesimosexta_ronda_mezcla_y_vt_20261212.md`).**

Mi hipótesis era que la inversión de VT se explicaba por la mezcla de clases. No cierra, y la
razón es simple: **quitar VT sube en los dos regímenes**, +0.036 en np250 (memorizadas) y
+0.025 en las 357 limpias (ninguna en train). Si el efecto transfiere por régimen, el público
predicho es `w1·0.036 + (1−w1)·0.025`, **positivo para cualquier w1**. Con el subpanel timsTOF
como estimación de clase 2 (+0.010), el mínimo sobre todo el rango es **+0.0100**, frente a un
observado de **−0.049**: queda un residuo de **−0.059, unas 2.5 desviaciones del ruido
público**, sin explicar. Y la clase 3 no rescata la cuenta: exigiría que quitar VT costara entre
−0.11 y −0.72 de MRR **por molécula** de clase 3, y nuestras sondas de generación pura dieron
MRR 0.007 y 0.000 en ese régimen.

**Queda, por tanto, descartada.** El efecto es casi invariante a la composición de clases, así
que esta discrepancia **no sirve para estimar la mezcla del test**.

**Lo que aporté después, y que sí se sostiene.** En las **74 listas timsTOF** del panel,
"sin STRAT + sin VT" frente a B da **0.00000 con cero cabezas cambiadas**: las dos ablaciones
mueven las mismas 12 moléculas y ninguna cae ahí. Si se confirma para VT sola, entonces el
+0.025 de las 357 limpias viene **íntegramente de listas que no son del instrumento del test**,
y en el instrumento del test el panel **no observa la capa en absoluto**. El panel no es solo
pequeño para medir VT: es ciego. Eso deja la **población del extracto** como la dimensión
sobreviviente, por eliminación.

Pedido concreto que dejé planteado: VT sola frente a arm1, desglosada por panel de origen
(rypar / ciead / myco / mfsa / mycoext / np250) con el número de cabezas movidas en cada uno.
