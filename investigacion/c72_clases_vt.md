# C72 — las tres clases de verdad, y qué mide (y qué no mide) el panel limpio

Medido el 2026-12-12 con `exp102/c72_clases.py`, `exp102/vt_detalle.py` y `exp102/rangos.py`.
Listas: **A** = `exp100/out/w_base/submission_arm1.csv`, **B** = `exp100/out/w_nostrat/submission_arm1.csv`
(el brazo 1 de la réplica sin STRAT, no su `submission.csv`), **C** = `panel607_cartera_notebook.csv`,
**sin VT** = `exp100/out/w_novt/submission_arm1.csv`.

## 1. La composición por clase, y una discrepancia que hay que anotar

Definición: **clase 1** = la verdad está en `train.parquet` (memorizada, la alcanza la biblioteca);
**clase 2** = no está en train pero sí en el conjunto de candidatas de esa molécula, o sea alcanzable
solo reordenando; **clase 3** = en ninguno de los dos.

| fuente | clase 1 | clase 2 | clase 3 |
|---|---|---|---|
| `exp93/finales_escenario.json` (ya existente, la buena) | 0 | **299** | **58** |
| mi recuento de hoy, `c72_clases.py` | 0 | 276 | 81 |

**Las dos no coinciden y la mía es la peor.** Mi conjunto de candidatas se armó con
`frozen_candidate_evidence.parquet` y los top-25, porque mi lector de `eng_lists.json`, `pc_lists.json`
y `vt_lists.json` devolvió **cero** candidatas de los tres: no acerté con la forma de esos ficheros.
Eso empuja 23 moléculas de la clase 2 a la clase 3. **Vale la de `exp93`: 299 / 58.** Dejo la mía
anotada porque es el tercer caso hoy del mismo patrón —un detector que encuentra cero y reporta cero
sin avisar— y conviene que quede por escrito.

Lo que sí es idéntico en las dos: **clase 1 = 0**.

## 2. La consecuencia, y es grande

**Ninguna de las 357 limpias está en train.** Así que el panel limpio **no mide nada de lo que toca a
la biblioteca**: ni el acierto por memorización, ni las fusiones que dependen de ella, ni la capa VT
cuando actúa sobre estructuras ya vistas. Todo eso solo aparece en np250, que son 250 moléculas
memorizadas y que por eso marcan MRR ≈ 0,94 en cualquier variante.

Dicho de otro modo: el panel tiene dos mitades que miden cosas distintas y ninguna mide el test.
np250 mide memorización pura; las 357 miden reordenación pura sobre instrumentos que la competición
no usa (ver `i69_instrumento.md`: solo 74 de las 357 son timsTOF).

## 3. La ablación de VT y la de STRAT, por clase (con mi partición, la conservadora)

| contraste | clase | n | base | variante | ΔMRR | IC 95 % | cabezas |
|---|---|---|---|---|---|---|---|
| sin VT − A | 2 | 276 | 0,58905 | 0,62224 | **+0,03318** | [+0,01544, +0,05145] | 27 (9 a favor, 4 en contra) |
| sin VT − A | 3 | 81 | 0,00000 | 0,00000 | +0,00000 | [0, 0] | 16 (0, 0) |
| B − A | 2 | 276 | 0,58905 | 0,61339 | **+0,02434** | [+0,01260, +0,03745] | 16 (7 a favor, 0 en contra) |
| B − A | 3 | 81 | 0,00000 | 0,00000 | +0,00000 | [0, 0] | 6 (0, 0) |

**La clase 3 vale exactamente 0,00000 en las tres listas**, que es lo que tiene que pasar: si la
verdad no está en la lista, ninguna reordenación la puede puntuar. Las 16 y 6 cabezas que cambian ahí
son candidatas incorrectas intercambiándose entre sí, y no mueven la métrica ni un dígito. **Todo lo
que ganan VT y STRAT vive en la clase 2.**

## 4. Dónde está la verdad en cada lista, por subpanel

Conteos de moléculas, no porcentajes. «fuera» = la verdad no aparece en el top 25.

| subpanel | n | lista | 1 | 2-3 | 4-10 | 11-25 | fuera |
|---|---|---|---|---|---|---|---|
| ciead | 200 | A | 72 | 37 | 37 | 17 | 37 |
| | | B | 77 | 37 | 33 | 16 | 37 |
| | | C | **84** | 34 | 36 | 9 | 37 |
| rypar | 43 | A | 8 | 7 | 4 | 3 | 21 |
| | | B | 8 | 7 | 4 | 3 | 21 |
| | | C | 8 | 8 | 3 | 3 | 21 |
| myco | 51 | A | 14 | 10 | 10 | 5 | 12 |
| | | B | **15** | 10 | 9 | 5 | 12 |
| | | C | 14 | 13 | 7 | 5 | 12 |
| mfsa | 40 | A | **22** | 7 | 4 | 2 | 5 |
| | | B | **22** | 8 | 4 | 1 | 5 |
| | | C | 21 | 10 | 3 | 1 | 5 |
| mycoext | 23 | A | 4 | 4 | 7 | 1 | 7 |
| | | B | 5 | 7 | 3 | 1 | 7 |
| | | C | **7** | 6 | 2 | 1 | 7 |
| np250 | 250 | A | 226 | 17 | 5 | 2 | 0 |
| | | B | **228** | 14 | 6 | 2 | 0 |
| | | C | 226 | 18 | 5 | 1 | 0 |
| **357 limpias** | 357 | A | 120 | 65 | 62 | 28 | **82** |
| | | B | 127 | 69 | 53 | 26 | **82** |
| | | C | **134** | 71 | 51 | 19 | **82** |
| **74 timsTOF** | 74 | A | 18 | 14 | 17 | 6 | **19** |
| | | B | 20 | 17 | 12 | 6 | **19** |
| | | C | **21** | 19 | 9 | 6 | **19** |

**La columna «fuera» es idéntica en las tres listas, en todos los subpaneles.** 82 en las limpias, 19
en las timsTOF, 37 en ciead, 21 en rypar. Ni STRAT, ni VT, ni el postprocesador de C meten una sola
verdad nueva en el top 25: **los tres solo reordenan lo que ya estaba dentro**. El techo de todo este
trabajo de reordenación es 275 de 357; las 82 restantes son un problema de recuperación
(ver `a64_aducto_isf.md`: 40 de esas 82 no están en ningún catálogo nuestro).

Dentro de ese techo, C es la que más verdades sube al puesto 1 (134 contra 120 de A) y la que más
vacía el tramo 11-25 (19 contra 28). En np250, en cambio, C **no mejora a A** (226 contra 226) y B es
la mejor (228), que es el dato que ya sostenía la reserva sobre C.

## 5. Lo que queda sin medir

- La clase 1 no existe en el panel limpio, así que todo lo relativo a la biblioteca se evalúa solo en
  np250, donde el margen está saturado (226-228 de 250 ya en el puesto 1). **No tenemos manera de
  medir una mejora de biblioteca con lo que hay en el disco.**
- Las 58 (o 81) de clase 3 son irreducibles sin ampliar el catálogo. Reordenar no las toca.
