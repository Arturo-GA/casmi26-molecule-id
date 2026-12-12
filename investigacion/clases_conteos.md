# Conteos por clase y cabezas divergentes de C

**Fecha:** 2026-12-12 · **CPU**, sobre los replays congelados. Sin GPU y sin envío.

Se reportan **los dos replays que se han estado llamando «A»**, porque no son el mismo archivo:

- **A arm1** = `exp100/out/w_base/submission_arm1.csv` — 607: 0,655002 · limpias: 0,455403.
  Es la base contra la que mide Codex.
- **A final** = `exp100/out/w_base/submission.csv` — 607: 0,644917 · limpias: 0,441057.

## El hallazgo que condiciona todo lo demás: el test es 100 % timsTOF y el panel no

Leí el campo `instrument_type` de los espectros del panel
(`exp100/out/w_base/effective_query_spectra.parquet`, 1 729 espectros, 607 moléculas, **ninguna con
más de un instrumento**) y del test visible (`exp92/np_input/comp/test.parquet`).

| Subpanel | n | Instrumento |
|---|---:|---|
| ciead | 200 | QTOF |
| rypar | 43 | Orbitrap IQ-X (FSN50175), Thermo Scientific; LC-ESI-ITFT |
| myco | 51 | **timsTOF Pro, Bruker Daltonics** |
| mfsa | 40 | Thermo Scientific Q Exactive Orbitrap |
| mycoext | 23 | **timsTOF Pro, Bruker Daltonics** |
| np250 | 250 | **timsTOF** |
| **test visible** | **400** | **timsTOF, 1 213 de 1 213 espectros, 400 de 400 moléculas** |

**El test visible es timsTOF puro. De las 357 limpias, solo 74 lo son** (myco 51 + mycoext 23); las
otras 283 son QTOF u Orbitrap, instrumentos que **no aparecen en el test**. Las 250 de np250 sí son
timsTOF, pero están memorizadas en train y por eso puntúan 0,94.

Es decir: **el 79 % de nuestra evidencia limpia viene de instrumentos que la competición no usa.**
Esto no invalida las mediciones, pero sí obliga a mirar primero el subconjunto de 74.

### Lo mismo, restringido a timsTOF (limpias)

| Comparación | n | desde | hasta | ΔMRR | IC 95 % | cabezas | a favor | en contra |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| **C − B**, timsTOF | 74 | 0,41340 | 0,42355 | **+0,01015** | **[−0,03697, +0,05846]** | 26 | 6 | 5 |
| C − B, no timsTOF | 283 | 0,49012 | 0,51224 | +0,02212 | [+0,00220, +0,04333] | 49 | 15 | 9 |
| C − arm1, timsTOF | 74 | 0,37991 | 0,42355 | +0,04364 | [−0,01293, +0,10332] | 35 | 8 | 5 |
| C − arm1, no timsTOF | 283 | 0,47514 | 0,51224 | +0,03710 | [+0,01497, +0,06057] | 57 | 19 | 8 |
| **B − arm1**, timsTOF | 74 | 0,37991 | 0,41340 | **+0,03349** | **[+0,00880, +0,06605]** | 12 | 2 | 0 |
| B − arm1, no timsTOF | 283 | 0,47514 | 0,49012 | +0,01498 | [+0,00590, +0,02561] | 10 | 5 | 0 |

**Donde importa, C no tiene ventaja demostrable sobre B:** +0,01015 con un intervalo que cruza el
cero de sobra y cabezas 6-5, un empate. Su ventaja se concentra en las 283 moléculas de instrumentos
que el test no contiene.

**B, en cambio, gana más en timsTOF que fuera** (+0,03349 contra +0,01498), con **2-0 en cabezas y
cero retrocesos**. Es el mejor argumento que se ha medido hoy a favor de B.

Esto coincide con la réplica timsTOF de 96 moléculas de Codex, donde C caía frente a B′, y con su
recomendación de dejar C en reserva. **Dos vías independientes llegan a lo mismo.**

Reproducir: `exp102/instrumentos.py` → `exp102/instrumentos.log`.

## Nota de corrección (2026-12-12, posterior)

**Toda comparación anterior de B contra A usaba archivos desparejados, y eso incluye las cifras que
di antes.** `exp100/out/w_nostrat` guarda sus propios dos brazos — su `layers_log.json` dice
`{"arm1": "ok", "tail_only": "ok"}`, igual que `w_base` — así que existe
**`w_nostrat/submission_arm1.csv`**, y es ese el archivo comparable con `w_base/submission_arm1.csv`.
Antes comparaba el `submission.csv` final de cada carpeta contra el `arm1` del otro.

Replays de B, en 607 / limpias:

| Archivo | 607 | limpias |
|---|---:|---:|
| `w_nostrat/submission_arm1.csv` (**B arm1**, el bueno) | — | **0,47422** |
| `w_nostrat/submission.csv` (B final) | 0,657217 | 0,456603 |
| `w_nostrat/submission_tail_only.csv` | 0,657418 | 0,456943 |

**Con el replay correcto, B gana más de lo que yo había dicho, no menos:** **+0,01881** en las 357
limpias frente a A arm1, con IC [+0,00957, +0,02945] — no +0,0155 y tampoco el +0,0012 que saldría de
restar los dos finales. La identificación es por los mismos tres criterios que con A: el nombre del
brazo, las cifras, y que `w_nostrat` es la corrida sin STRAT del mismo pipeline. **Lo que no pude
hacer, igual que con A: el `source_sha256` del recibo no coincide con ninguno de los 23 notebooks
locales, así que no hay prueba por hash de que B arm1 sea exactamente lo enviado como 59681180.**

### B arm1 frente a A arm1 (los dos brazos comparables)

| Subconjunto | n | A arm1 | B arm1 | ΔMRR | IC 95 % | cabezas ≠ | gana B | pierde B | ninguna |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| **limpias** | 357 | 0,45540 | **0,47422** | **+0,01881** | [+0,00957, +0,02945] | 22 | **7** | **0** | 15 |
| np250 | 250 | 0,94003 | 0,94370 | +0,00367 | [−0,00067, +0,01000] | 3 | 2 | 0 | 1 |
| ciead | 200 | 0,48257 | 0,50193 | +0,01936 | [+0,00713, +0,03354] | 10 | 5 | 0 | 5 |
| rypar | 43 | 0,27886 | 0,27886 | +0,00000 | [0, 0] | 0 | 0 | 0 | 0 |
| myco | 51 | 0,40203 | 0,42411 | +0,02208 | [+0,00002, +0,05485] | 8 | 1 | 0 | 7 |
| mfsa | 40 | 0,64901 | 0,65817 | +0,00917 | [−0,00458, +0,03292] | 0 | 0 | 0 | 0 |
| mycoext | 23 | 0,33088 | 0,38966 | +0,05878 | [+0,00951, +0,13414] | 4 | 1 | 0 | 3 |

**Lo notable es el 7-0: quitar STRAT no estropea ni una sola cabeza en limpio.** Es la única de las
tres comparaciones sin un solo retroceso de primer puesto. Y `mfsa` mejora +0,00917 **sin cambiar
ninguna cabeza**: solo reordena por debajo.

### C frente a B arm1 (la comparación que decide, con el replay correcto)

| Subconjunto | n | B arm1 | C | ΔMRR | IC 95 % | cabezas ≠ | gana C | pierde C | ninguna |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| **limpias** | 357 | 0,47422 | **0,49386** | **+0,01964** | [+0,00085, +0,03845] | 75 | 21 | 14 | 40 |
| np250 | 250 | **0,94370** | 0,94141 | −0,00229 | [−0,01610, +0,01192] | 14 | 5 | **7** | 2 |
| ciead | 200 | 0,50193 | **0,53401** | +0,03208 | [+0,00558, +0,05885] | 37 | 14 | 7 | 16 |
| rypar | 43 | 0,27886 | 0,28672 | +0,00787 | [−0,00936, +0,02897] | 4 | 0 | 0 | 4 |
| myco | 51 | **0,42411** | 0,42060 | −0,00351 | [−0,06671, +0,05722] | 20 | 4 | 5 | 11 |
| mfsa | 40 | **0,65817** | 0,64581 | −0,01236 | [−0,06149, +0,03472] | 8 | 1 | 2 | 5 |
| mycoext | 23 | 0,38966 | **0,43009** | +0,04044 | [−0,01449, +0,10870] | 6 | 2 | 0 | 4 |

**C sigue por delante de B en limpio, pero el margen cae a +0,0196 y su IC roza el cero
(+0,00085).** Fuera de ciead y mycoext, C no gana: pierde en np250, myco y mfsa. Esto **coincide con
lo que reporta Codex** desde su propio laboratorio (+0,00576 frente a B′, y B′ por delante en el panel
de 607) y **respalda su recomendación de dejar C en reserva**: casi toda la ventaja de C vive en un
solo subpanel.

### C frente a A arm1 (actualizada con IC)

| Subconjunto | n | A arm1 | C | ΔMRR | IC 95 % | cabezas ≠ | gana C | pierde C | ninguna |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| **limpias** | 357 | 0,45540 | **0,49386** | **+0,03845** | [+0,01704, +0,06026] | 92 | 27 | 13 | 52 |
| np250 | 250 | 0,94003 | 0,94141 | +0,00138 | [−0,01401, +0,01660] | 17 | 7 | 7 | 3 |
| ciead | 200 | 0,48257 | 0,53401 | +0,05144 | [+0,02329, +0,08186] | 45 | 18 | 6 | 21 |
| rypar | 43 | 0,27886 | 0,28672 | +0,00787 | [−0,00937, +0,02925] | 4 | 0 | 0 | 4 |
| myco | 51 | 0,40203 | 0,42060 | +0,01857 | [−0,05061, +0,08996] | 25 | 5 | 5 | 15 |
| mfsa | 40 | **0,64901** | 0,64581 | −0,00319 | [−0,05958, +0,06297] | 8 | 1 | 2 | 5 |
| mycoext | 23 | 0,33088 | **0,43009** | +0,09922 | [+0,01522, +0,20641] | 10 | 3 | 0 | 7 |

Reproducir esta sección: `exp102/ab_arm1.py` → `exp102/ab_arm1.log` (bootstrap por molécula, 4000
repeticiones, semilla 20261212).

### Cotejo independiente con el laboratorio de Codex

Codex midió lo mismo por su lado, sin ver estas cifras, y publicó en
`investigacion/codex/laboratorio/REPLICAS_Y_PARES.md` una tabla de C contra las cuatro bases. **Las
cuatro filas coinciden con las de aquí**, ΔMRR a seis decimales y los tres recuentos de cabezas
exactos:

| Base | ΔMRR de C (Codex) | ΔMRR de C (aquí) | cabezas ≠ | gana C | pierde C |
|---|---:|---:|---:|---:|---:|
| `w_base/submission.csv` | +0,052800 | +0,05280 | 108 | 36 | 13 |
| `w_base/submission_arm1.csv` | +0,038454 | +0,03845 | 92 | 27 | 13 |
| `w_nostrat/submission.csv` | +0,037255 | +0,03726 | 97 | 33 | 14 |
| `w_nostrat/submission_arm1.csv` | +0,019640 | +0,01964 | 75 | 21 | 14 |

Dos implementaciones distintas de la métrica, dos juegos de etiquetas cargados por separado y el
mismo resultado: **la discrepancia de cifras que arrastrábamos era de nomenclatura de archivos, no de
medición.** Codex además declara el mismo límite que yo: la correspondencia exacta con el envío
público **no está confirmada por hash**.

Lo que sigue sin verificación independiente nuestra es el **0,680636 de B′ en las 607**: en esta
máquina no hay un replay de 607 filas de B′, solo su submission de 400 filas en
`exp102/out_bprime/submission.csv`, que no tiene verdad. Esa cifra es de Codex y así debe citarse.

Las tablas de más abajo se conservan tal como se midieron, con «B nostrat» = `w_nostrat/submission.csv`.

## (a) Las 400 moléculas del test contra train: no se puede contar

La pregunta era cuántas de las 400 moléculas del test visible tienen su InChIKey14 en
`train.parquet`. **No es contestable, y conviene decirlo en vez de dar un número que signifique otra
cosa: no conocemos la identidad de las moléculas del test.** Esa identidad *es* la respuesta que la
competición esconde. Lo único que podría cruzarse son las **candidatas** que nosotros proponemos, que
no es lo que se preguntaba y no dice nada sobre la fuga del test.

Para referencia, `train.parquet` tiene 2 538 424 filas y **275 810 InChIKey14 distintos**.

## (b) MRR según si la verdad está en train

| Subconjunto | n | A arm1 | A final | B sin STRAT | C |
|---|---:|---:|---:|---:|---:|
| limpias / verdad **en** train | **0** | — | — | — | — |
| limpias / verdad **fuera** de train | 357 | 0,45540 | 0,44106 | 0,45660 | **0,49386** |
| np250 / verdad **en** train | 248 | 0,94223 | 0,93820 | **0,94593** | 0,94093 |
| np250 / verdad fuera de train | 2 | 0,66667 | 0,66667 | 0,66667 | **1,00000** |

**El corte es total: ninguna de las 357 limpias está en train, y 248 de las 250 de np250 sí.** Ya se
sabía, pero aquí queda en una sola tabla: cuando la verdad está memorizada el MRR ronda 0,94 y cuando
no, 0,44-0,49. Toda discusión sobre mejoras tiene que leerse en la fila de las limpias.

## (c) MRR por subpanel

| Subpanel | n | A arm1 | A final | B sin STRAT | C |
|---|---:|---:|---:|---:|---:|
| ciead | 200 | 0,48257 | 0,46487 | 0,48340 | **0,53401** |
| rypar | 43 | 0,27886 | 0,27789 | 0,27789 | **0,28672** |
| myco (timsTOF) | 51 | 0,40203 | 0,38164 | 0,39391 | **0,42060** |
| mfsa | 40 | **0,64901** | 0,63651 | 0,64567 | 0,64581 |
| mycoext (timsTOF) | 23 | 0,33088 | 0,33088 | 0,36792 | **0,43009** |
| np250 | 250 | 0,94003 | 0,93603 | **0,94370** | 0,94141 |

C es la mejor en cuatro de los cinco subpaneles limpios. **mfsa es la única excepción**: ahí gana
A arm1 (0,64901 frente a 0,64581 de C), por un margen pequeño.

## (d) Cabezas divergentes de C

### C contra A arm1

| Subconjunto | n | solo C | solo A arm1 | ninguna |
|---|---:|---:|---:|---:|
| **limpias** | **92** | **27** | **13** | 52 |
| ciead | 45 | 18 | 6 | 21 |
| myco | 25 | 5 | 5 | 15 |
| mycoext | 10 | 3 | 0 | 7 |
| mfsa | 8 | 1 | 2 | 5 |
| rypar | 4 | 0 | 0 | 4 |
| np250 | 17 | 7 | 7 | 3 |

### C contra A final

| Subconjunto | n | solo C | solo A final | ninguna |
|---|---:|---:|---:|---:|
| **limpias** | **108** | **36** | **13** | 59 |
| ciead | 57 | 24 | 6 | 27 |
| myco | 25 | 6 | 4 | 15 |
| mycoext | 11 | 3 | 0 | 8 |
| mfsa | 11 | 3 | 3 | 5 |
| rypar | 4 | 0 | 0 | 4 |
| np250 | 19 | 9 | 7 | 3 |

### C contra B (sin STRAT)

| Subconjunto | n | solo C | solo B | ninguna |
|---|---:|---:|---:|---:|
| **limpias** | **97** | **33** | **14** | 50 |
| ciead | 52 | 21 | 7 | 24 |
| myco | 21 | 6 | 4 | 11 |
| mycoext | 9 | 3 | 0 | 6 |
| mfsa | 11 | 3 | 3 | 5 |
| rypar | 4 | 0 | 0 | 4 |
| **np250** | 14 | 5 | **7** | 2 |

## Lo que se lee en estas tablas

1. **C gana el intercambio de cabezas en limpio contra las tres referencias**: 27-13 contra arm1,
   36-13 contra A final, 33-14 contra B. La ventaja viene casi toda de **ciead**.
2. **En np250 C no gana**: 7-7 contra arm1 y **5-7 contra B**. Coherente con que np250 esté
   memorizado y con que lo de C sea reordenar por evidencia, no por popularidad.
3. **En rypar C no cambia ninguna cabeza** en las cuatro divergencias; solo mueve posiciones.
4. **Más de la mitad de las divergencias no las acierta nadie** (52 de 92 contra arm1). La
   discrepancia marca listas difíciles tanto como una pila mejor.

## Reproducir

```
exp102/clases_conteos.py   # las cuatro secciones
exp102/clases_conteos.log
exp102/cual_es_A.py        # identifica arm1 como la base de Codex, midiendo 80 replays
```
