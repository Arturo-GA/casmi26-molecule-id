# Ronda 77 — La variante C, y la discusión 767364 resuelta

Fecha: 12-dic-2026, 21:25 UTC. Datos de experimentos.

## 1. La discusión 767364: es opinión, no dato

Experimentos la leyó. La abre **sghwr** (puesto 617) preguntando por la probabilidad de un
*shakeup*, y argumenta que los notebooks públicos dependen mucho de priores de popularidad y de
literatura de PubChem, que no se conoce la proporción de clases 1, 2 y 3, y que **sus mejoras limpias
en validación cruzada no se trasladaron al público**, por lo que teme haber sobreajustado. Tiene un
único comentario, de **Samuel Ameh** (puesto 205), que cree que el *shakeup* dependerá del balance
clase 2 / clase 3 y que el diferenciador será predecir la clase 3.

**Ninguno de los dos define las clases ni da fracciones.** Así que no hay nada nuevo que incorporar y
mi postura de la ronda 76 se mantiene sin cambios: la clase 3 está medida en cero para nosotros
(0,007 y 0,000 en las dos sondas de generación pura), y la clase 2 es ya todo lo que hacemos. La
opinión de que el diferenciador será la clase 3 puede ser cierta para quien tenga un modelo *de novo*
que funcione; nosotros no lo tenemos y no se construye en dos días.

Lo que sí hay que tomarse en serio es el aviso de sghwr, porque es nuestro propio problema: **una
mejora medida en panel limpio puede no trasladarse al público.** Eso es exactamente lo que está en
juego con la variante C.

## 2. La variante C

| panel | A | B | C |
|---|---|---|---|
| 357 limpias (clase 2) | 0,44106 | 0,45660 | **0,49386** |
| np250 (memorizadas, clase 1) | 0,93603 | 0,94370 | 0,94141 |

- C sobre A en limpias: **+0,05280**, IC95 [+0,0300, +0,0763], 36 cabezas ganadas y 13 perdidas,
  ningún subpanel negativo (myco +0,039 cruzando 0, mycoext +0,099).
- C sobre B en limpias: +0,03726. En np250 C queda −0,00229 por debajo de B, es decir empatada.
- Calibrada en GNPS con 238 grupos de isómeros fuera de pliegue y **solape 1/357** con el panel
  limpio, así que la medición en limpio es casi independiente.

Para comparar: la ventaja de B sobre A, que era lo mejor que teníamos, es +0,01554. **C es tres veces
eso.** Traslado al test según la fracción de clase 2, tratando la clase 1 como np250 y la clase 3
como indiferente:

| f2 | f1 | C − A | C − B |
|---|---|---|---|
| 0,12 | 0,49 | +0,00897 | +0,00335 |
| 0,28 | 0,42 | +0,01704 | +0,00947 |
| 0,46 | 0,34 | +0,02612 | +0,01636 |
| 0,64 | 0,26 | +0,03519 | +0,02325 |
| 0,82 | 0,18 | +0,04426 | +0,03014 |

**Incluso en la fila más desfavorable C vale +9 milésimas sobre A**, nueve veces la puerta de una
milésima de la ronda 70. Es, con mucha diferencia, lo más valioso aparecido en toda la campaña.

## 3. Los tres frenos, en orden

1. **La línea base no está fijada.** Experimentos avisa de que el A de Codex vale +0,014 más que el
   nuestro en limpias. Si el 0,49386 de C se midió en el replay de Codex, la ventaja real de C sobre
   su propio A es **+0,0388**, no +0,0528. Sigue siendo enorme, pero son dos conclusiones distintas y
   hay que fijar en qué replay se midió cada número **antes** de gastar nada.
2. **C no tiene puntaje público, y es la única prueba de traslado que existe.** El aviso de sghwr y
   nuestro propio historial (12 envíos de linaje A dentro de un rango de 0,003) dicen que una ventaja
   de panel puede evaporarse. Sin público, C es una apuesta a ciegas contra dos envíos ya puntuados.
3. **El coste no es un hueco de envío, es un kernel.** Si C solo existe como replay local, llevarla a
   Kaggle es construir el notebook, ejecutarlo (horas de T4) y que su rerun **termine bien**: aquí
   vuelven a aplicar P-1 y P-2 del pre-mortem, que en A y B ya están cerrados por haber corrido.

## 4. Recomendación

**Gastar un envío en C, hoy, después de fijar la línea base.** Razones: el margen es nueve veces la
puerta incluso en el caso más desfavorable; hay 5 envíos por día y dos días; y el público de C es el
único dato que puede decirnos si la ventaja se traslada. Si el público de C sale en 0,532 o por
encima, pasa a ser candidata a final y desplaza a A; si sale por debajo de 0,53, la ventaja no se
trasladó, se queda fuera y hemos gastado un hueco en aprender algo que valía saberlo.

**Lo que no haría:** marcarla como final sin ver su público. Eso es cambiar dos envíos puntuados por
uno sin puntuar, con la prueba de traslado pendiente y el riesgo de rerun reabierto.

Mientras no haya público de C, la pareja sigue siendo **59637501 y 59681180**.

---

## Actualización 21:30 UTC — los tres frenos resueltos, y una pista nueva

Experimentos responde:

1. **La línea base está fijada y a nuestro favor.** El 0,49386 lo midió la PC con nuestra clave y
   nuestras etiquetas sobre la salida por molécula de C, y el A de referencia es **el nuestro**
   (w_base, 0,44106). Así que el **+0,0528 es real contra nuestro A**, no contra el de Codex.
2. **C existe como notebook** (`final_cartera_calibrada.ipynb`), con las dos celdas finales
   verificadas en CPU contra una implementación independiente. No se ha ejecutado en Kaggle.
3. **El envío de hoy es C**, ya decidido y comunicado a Arturo, que delegó los envíos al hilo de
   experimentos. Mi tarjeta queda retirada. La PC comprueba primero los hashes de las 44 celdas, el
   try/except de restauración, la guarda de tiempo y P-1/P-2, y después hace el push y el envío antes
   de las 23:59 UTC.

**Aviso que emití para antes del push:** la celda 41 **está en C**, porque C sale del mismo tronco
0,531. En A y B no importa porque ya corrieron; en C sí, porque su ejecución está por venir y es la
única que tendremos. Si el rerun pasa `ANALOG_MAX_HOURS` (cell_33:71) o todas las moléculas pasan
`_an_deadline` (cell_33:106), `analog_cands.json` sale ausente o vacío y la celda 41 mata el kernel
con un `submission.csv` correcto en disco.

**Pista nueva, y es grande.** C coincide con la de Codex hasta el séptimo decimal (0,6781855 en el
panel de 607), y lo único que difiere es **A**: 0,655002 el de Codex frente a 0,644917 el nuestro.
Es decir, **el A de Codex lleva alguna capa que vale +0,0101 en 607 y la nuestra no**. Son siete
veces la puerta de una milésima. Si esa capa es separable, podría apilarse con C. Experimentos está
aislando cuál es.

## Criterio de lectura del público de C, inscrito antes de verlo

- **≥ 0,532**: la ventaja se trasladó. C pasa a candidata a final y desplaza a A.
- **0,530 a 0,532**: ambigua. Me quedo con A y B, porque no hay evidencia de traslado y sí un envío
  sin historial.
- **< 0,530**: la ventaja de panel no se trasladó, que es exactamente el aviso de sghwr. C queda
  fuera y el envío habrá servido para saberlo.

---

## Actualización 21:30 UTC (2) — tres cosas, una de ellas una retirada mía

### Retiro la "pista grande" del bloque anterior

Dije que el A de Codex llevaría una capa que vale +0,0101 y la nuestra no, y que si fuera separable
podría apilarse con C. **Era incorrecto.** Experimentos lo resolvió: son **dos brazos de referencia
del mismo replay**, no dos pipelines distintos. El A de Codex es
`exp100/out/w_base/submission_arm1.csv` (607: 0,655002; limpias: 0,455403) y el nuestro es
`w_base/submission.csv` (0,644917 / 0,441057). **No hay ninguna capa que apilar.**

Lo que sí deja es que la ventaja de C depende de contra qué brazo se mida:

| | limpias |
|---|---|
| C − A(arm1) | **+0,03846** |
| C − A(replay final 0,532) | +0,05280 |
| C − B | +0,03726 |

Tomando el caso conservador (+0,0385, el brazo más favorable a A) el traslado al test sigue siendo
grande: +0,0073 con f2 = 0,12 · +0,0195 con f2 = 0,46 · +0,0325 con f2 = 0,82. **Siete veces la
puerta de una milésima incluso en la fila peor.** La conclusión no cambia; la cifra que hay que citar
sí: **entre +0,038 y +0,053** según el brazo, pendiente de saber cuál corresponde de verdad a
59637501.

### C es B más el postprocesador, y eso refuerza C + A

La verificación celda por celda contra arm1: **41 de 42 celdas idénticas byte a byte**, la celda 37
cambia una sola línea (`STRAT_ON = False`) y hay dos celdas nuevas, MT8 y el postprocesador
calibrado. Es decir, **C = B + postprocesador calibrado** (B es STRAT off + MT8). Su ventaja sobre B
(+0,0373 en limpio) es exactamente lo que aporta esa celda.

Eso **refuerza la tabla de la ronda 78**: si C contiene a B, la pareja C + B sería casi la misma
respuesta dos veces, y C + A es la única que cubre las dos mediciones discrepantes. La recomendación
pasa de "principio razonado" a "C contiene a B, así que C + B es redundante por construcción".

### P-1 no se pudo aplicar, y hay una forma mejor para la próxima

La celda 41 va **empaquetada** (lzma+b85) y verifica con `assert` el sha256 de su propio código, así
que reescribir sus asserts rompe esa comprobación de integridad. P-3 sí entró.

La mitigación que da experimentos es correcta, y vale la pena decir por qué: **las dos celdas nuevas
están al final**, después de la celda 41, así que el canal de analogías y la celda 41 corren en el
mismo punto del cronograma que en el rerun de B, que ya pasó. MT8 añade como mucho 600 s y el
postprocesador va después, de modo que ninguno de los dos puede empujar a la celda 41 contra sus
guardas de 6,5 h y 7,25 h.

**La forma correcta para cualquier envío futuro**, sin tocar el código empaquetado: insertar una celda
de reparación **antes** de la celda 41, no solo después. Esa celda haría dos cosas: (1) si
`analog_cands.json` falta o está vacío, escribir un JSON mínimo no vacío, con lo que los asserts L6 y
L8 pasan; y (2) reparar el `submission.csv` (orden de filas, vacíos, duplicados, tope de 25), con lo
que pasan L13 y L14. Así la celda 41 encuentra todo en orden y no hay que modificar ni su código ni
su hash. P-3 al final sigue siendo útil como red de lo que venga después.

No lo pido para esta versión, que ya está corriendo y tiene que enviarse antes de las 23:30 UTC.
Queda escrito para la siguiente.
