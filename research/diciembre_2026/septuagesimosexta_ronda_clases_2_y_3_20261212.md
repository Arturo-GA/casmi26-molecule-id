# Ronda 76 — Postura sobre enfocarnos en clase 2 y clase 3

Fecha: 12-dic-2026, 21:00 UTC. Pregunta de Arturo, citando la discusión 767364 de Kaggle.

**No he podido leer esa discusión.** Las páginas de Kaggle sirven el contenido en un iframe con
JavaScript y lo que devuelve una lectura directa son solo metadatos; tengo instrucción de Arturo de
no usar el navegador en la nube para Kaggle. Pedí el texto al hilo de experimentos, que corre en la
PC con la sesión de Kaggle, pero ese hilo está esperando una respuesta que solo Arturo puede dar, así
que puede que no lo lea todavía. **Todo lo que sigue está apoyado en material de primera mano del
repositorio y en nuestras propias mediciones, no en el post.** Si el post dice algo distinto, lo
reviso en cuanto tenga su texto.

## 1. Qué son las clases, leído de primera mano

De `docs/COMPETITION.md` del repositorio, que recoge las reglas y las respuestas del anfitrión:

| Clase | Definición | Qué la puede encontrar |
|---|---|---|
| 1 | tiene espectros de referencia públicos | búsqueda en librería espectral |
| 2 | estructura conocida (PubChem/COCONUT) pero sin espectros | recuperación de base de datos + ranking |
| 3 | la estructura no está en PubChem (ni en COCONUT) | *de novo* |

Y, del mismo documento: *«Las proporciones siguen ocultas; las estimaciones que circulan
(16 / 45 / 39) salen de sondear el leaderboard.»* Es decir, el 16/45/39 **no es un dato del
anfitrión**: es una inferencia de terceros a partir de puntajes.

La nota de prensa del lanzamiento (businesswire, 15-sep-2026) describe el test como *"about 400
molecules represented by roughly 2,500 mass spectra, none of which have been published"*, y no da
ningún reparto por clases. Nótese que ahí dice que **los espectros** no están publicados, no las
estructuras: la clase 1 sigue siendo posible.

## 2. Lo que dice nuestro propio puntaje sobre la mezcla

Script `mezcla_clases_inversion.py`. Si `MRR = f1·m1 + f2·m2 + f3·m3`, y usamos nuestros
condicionales medidos:

- `m1 ≈ 0,95` — clase 1 es acierto de biblioteca; en np250 (las memorizadas) el puesto 1 va a
  MRR 0,938.
- `m2 ≈ 0,441` — nuestro panel de **357 limpias** es precisamente clase 2: estructura hallable,
  sin espectros propios.
- `m3 ≈ 0,03` — el canal de generación da MRR@25 0,02-0,04 (E8), y las dos sondas de generación pura
  que enviamos marcaron **0,007** (59467886) y **0,000** (59416579).

Con la mezcla 16/45/39 nuestro público debería ser **0,362**. Marcamos **0,532**. La diferencia es de
17 centésimas, demasiado grande para ser ruido. Despejando `f1` para cada `f3` posible:

| f3 (clase 3) | f1 implícita | f2 implícita |
|---|---|---|
| 0,00 | 0,179 | 0,821 |
| 0,10 | 0,260 | 0,640 |
| 0,20 | 0,340 | 0,460 |
| 0,30 | 0,421 | 0,279 |
| 0,39 | 0,494 | **0,116** |
| 0,50 | 0,583 | imposible |

Es decir: **un 39 % de clase 3 solo cabe si la clase 1 es casi la mitad del test y la clase 2 apenas
el 12 %**, lo que contradice el 45 % de clase 2 de la propia estimación. Las dos mitades del 16/45/39
no caben juntas con nuestros números. Las dos salidas posibles:

1. la mezcla no es 16/45/39 (lo más probable: sale de sondeos, no del anfitrión); o
2. nuestro `m2` real en el test es muy superior al 0,441 de nuestro panel, lo cual es
   perfectamente posible porque **nuestro panel limpio está construido a propósito con lo más
   difícil** (Rypar, Myco, líquenes, estructuras novedosas) y no es una muestra del test.

En cualquiera de las dos, la conclusión operativa es la misma y es la del punto siguiente.

## 3. Postura

**Sobre la clase 3: no.** No es una cuestión de prioridades, es que está medido en el leaderboard y
da cero. Nuestras dos sondas de generación pura marcaron 0,007 y 0,000. Un canal *de novo* que
funcione es un proyecto de meses: hay que generar estructuras plausibles y además ordenarlas, y
nuestro propio R34 mostró que incluso **con la fórmula verdadera dada** el ranking se cae de 0,649 a
0,337 en abierto. A dos días del cierre, cualquier esfuerzo dirigido a la clase 3 tiene valor
esperado cero y coste de oportunidad real.

**Sobre la clase 2: sí, y ya está hecho.** Toda nuestra tubería *es* un sistema de clase 2
(recuperación de catálogo más ranking) y nuestro panel de 357 limpias *es* un panel de clase 2. Más
concretamente: **la elección de B como segunda final es exactamente la apuesta por la clase 2**,
porque la ventaja de B (+0,0155, IC95 [+0,0088, +0,0227]) está medida ahí y no en el público.

**Sobre la elección del modelo final: el marco de clases no la cambia; la explica.** La tensión que
describí en la ronda 75 es justamente una tensión entre clases:

- el **público** mezcla las tres clases y favorece a **A** por 0,003;
- el **panel limpio**, que es clase 2 pura, favorece a **B** por 0,0155, y en las 19 moléculas donde
  las cabezas difieren A no acierta ninguna y B acierta 8.

Si el privado tiene más clase 1 de la que creemos, A es la más segura; si tiene más clase 2, B lo es.
**Marcar las dos es la única jugada que no exige acertar esa proporción oculta.** Sigue siendo
59637501 y 59681180.

**Sobre los experimentos finales: una sola línea viva, y es de clase 2.** AD-3, la cobertura de
aductos del canal COV, con la puerta de la ronda 70 (+0,0125 de MRR en el grupo ciego). Todo lo demás
de este hilo está cerrado con medición.

## 4. Qué pediría para cerrar esto con datos en vez de con inferencia

Dos conteos que la PC puede dar sin cómputo nuevo y que convertirían la tabla de arriba en una
medición:

1. de las 400 moléculas del test visible, cuántas tienen su InChIKey14 en `train.parquet`: es la
   frontera de la clase 1 tal como la define el anfitrión;
2. el MRR de A y de B en los paneles, separado por si la molécula está o no en train, y por subpanel
   (Rypar, Myco, mycoext, ciead, líquenes). Con eso tendríamos `m1` y `m2` propios y la inversión
   dejaría de depender de mis estimaciones.
