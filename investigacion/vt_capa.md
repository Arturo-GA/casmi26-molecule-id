# La capa VT: el panel dice una cosa y el público dijo la contraria

**Fecha:** 2026-12-12 · CPU, sobre replays congelados. **Conclusión: la línea se cierra. No se prepara
B4 con «sin VT».**

## Qué es exactamente «sin VT»

Leído de `exp100/build_novt.py`, no supuesto: `run100.ipynb` con **una** celda insertada justo después
de la celda «VT × ANALOG AGREEMENT» (celda de código 34), que copia `submission_before_vt.csv` encima
de `submission.csv`. Eso **deshace la fusión** del nivel virtual de productos naturales y **deja sus
archivos auxiliares** (`vt_lists.json`, `analog_cands.json`) en su sitio, así que todas las etapas
posteriores —overlay, e160, C2, Iter17, las capas— siguen corriendo y siguen viéndolos.

El propio docstring del script registra que la etapa VT costaba −0,030 de MRR en las 294 y −0,012 en
las 250 NP a primer orden, y que e160 recupera parte, «por lo que solo un replay dice el neto».

Replay: `exp100/out/w_novt/submission_arm1.csv` (STRAT encendido, fusión VT deshecha).

## Lo que mide el panel

| Comparación | n | ΔMRR | IC 95 % | cabezas | a favor | en contra |
|---|---:|---:|---|---:|---:|---:|
| sin VT − arm1, 357 limpias | 357 | **+0,02565** | [+0,01149, +0,04024] | 43 | 9 | 4 |
| sin VT − arm1, **timsTOF** | 74 | **+0,03349** | [+0,00876, +0,06497] | 12 | 2 | 0 |
| sin VT − arm1, no timsTOF | 283 | +0,02361 | [+0,00789, +0,03984] | 31 | 7 | 4 |
| sin VT − arm1, **np250** | 250 | **+0,00562** | [+0,00042, +0,01248] | 3 | 2 | 0 |
| sin VT − arm1, 607 | 607 | +0,01740 | [+0,00882, +0,02619] | 46 | 11 | 4 |

Y frente a B (sin STRAT), «sin VT» **no aporta nada**:

| Comparación | n | ΔMRR | IC 95 % | cabezas |
|---|---:|---:|---|---|
| sin VT − B, 357 limpias | 357 | +0,00684 | [−0,00362, +0,01696] | 21 (2 a favor, 4 en contra) |
| **sin VT − B, timsTOF** | 74 | **+0,00000** | [0, 0] | **0 cambios** |
| sin VT − B, np250 | 250 | +0,00195 | [−0,00005, +0,00451] | 0 |

En timsTOF, quitar VT y quitar STRAT producen **exactamente el mismo resultado**, con las mismas 12
cabezas: actúan sobre las mismas moléculas.

## El contraste que cierra la línea

**Esa capa ya se envió.** `59704742`, 11 de diciembre:

> «0.532 + FRNet + cola, sin STRAT + sin VT (fusión VT deshecha); réplica 607: +0.025/+0.010/+0.036»

**Público: 0,483.** Partiendo de 0,532, es **−0,049**. La descripción del propio envío cita las
ganancias del panel (+0,025 / +0,010 / +0,036) que yo acabo de reproducir — **el panel predijo +0,025
y el público perdió 0,049**. El envío hermano con un prior de popularidad encima (`59704752`) cayó a
0,478.

**Es la misma capa**: «fusión VT deshecha» es literalmente lo que hace `build_novt.py`.

## Lo que esto significa, más allá de VT

1. **Para la capa VT, el panel no solo no predice: predice al revés.** Signo contrario y un orden de
   magnitud. Cualquier decisión sobre VT tomada en el panel es inválida.
2. **La hipótesis de que VT rescata moléculas memorizadas no se sostiene con estos datos.** np250 es
   timsTOF y está memorizada, y ahí VT **también** resta en el panel (+0,00562 al quitarla). Si VT
   ayudara por esa vía, np250 debería mostrarlo y no lo hace. La explicación tiene que estar en que
   las 400 del test son otra población —extractos comunes, productos naturales de clase 2 y 3— que
   nuestro panel limpio casi no contiene.
3. **Calibración general, y me afecta a mí:** `59681180` (solo sin STRAT) midió **+0,019** en el panel
   y en público hizo **0,529**, es decir **−0,003** frente a 0,532. El panel exageró también ahí,
   aunque suavemente. Conviene leer toda ganancia de panel como una cota optimista, **incluido el
   +0,0196 de C sobre B** que medí hoy.

## Decisión

**Línea cerrada.** No se prepara B4 a partir de «sin VT», y tampoco tiene sentido: frente a B no
aporta nada medible ni en limpio ni en timsTOF, y en público esa combinación ya costó 0,049.

Reproducir: `exp102/vt_capa.py` → `exp102/vt_capa.log`.

---

# Anexo — los tres conteos separados, y una corrección de vocabulario

Medido con `exp102/vt_detalle.py` → `exp102/vt_detalle.log`.

**Primero, lo que dije mal.** Escribí que VT y STRAT «mueven las mismas 12 moléculas». Ese 12 eran
**cambios de cabeza** (puesto 1), no moléculas movidas, y la población eran **las 74 timsTOF**. Las
tres cosas son distintas y conviene no volver a mezclarlas:

- **mov** = moléculas cuya verdad cambia de posición (aunque sea del puesto 7 al 9).
- **cab** = moléculas cuyo puesto 1 cambia (la candidata de cabeza es otra, acierte o no).
- **ΔMRR** = la diferencia de métrica.

| contraste | población | n | mov | cab | ΔMRR |
|---|---|---|---|---|---|
| sin VT − A | 357 limpias | 357 | 98 | 43 | +0,02565 |
| | 74 timsTOF | 74 | 20 | **12** | +0,03349 |
| | 283 no timsTOF | 283 | 78 | 31 | +0,02361 |
| | np250 | 250 | 10 | 3 | +0,00562 |
| | 607 completo | 607 | 108 | 46 | +0,01740 |
| B − A | 357 limpias | 357 | 41 | 22 | +0,01881 |
| | 74 timsTOF | 74 | 20 | **12** | +0,03349 |
| | 283 no timsTOF | 283 | 21 | 10 | +0,01498 |
| | np250 | 250 | 3 | 3 | +0,00367 |
| | 607 completo | 607 | 44 | 25 | +0,01258 |
| C − B | 74 timsTOF | 74 | **35** | **26** | +0,01015 |
| | 357 limpias | 357 | 132 | 75 | +0,01964 |
| | np250 | 250 | 19 | 14 | −0,00229 |
| C − A | 74 timsTOF | 74 | **34** | **35** | +0,04364 |
| | 357 limpias | 357 | 133 | 92 | +0,03845 |
| | np250 | 250 | 21 | 17 | +0,00138 |

**En timsTOF, «sin VT» y B son la misma lista exacta:** mov 20 y cab 12 coinciden hasta el último
dígito, y el contraste directo sin VT − B da **mov 0, cab 0, ΔMRR +0,00000** en esas 74. Esto sí
sostiene lo que quería decir: sobre el instrumento del test, **quitar VT y quitar STRAT producen el
mismo resultado**, así que no son dos palancas, es una.

En C − A sobre timsTOF hay **35 cabezas cambiadas pero solo 34 moléculas movidas**: no es un error.
Una cabeza puede cambiar sin que la verdad se mueva, si las dos candidatas intercambiadas son ambas
incorrectas. Es la prueba de que contar cabezas sobrestima el trabajo útil.

## El trío +0,025 / +0,010 / +0,036 de la descripción de 59704742

Barrí los replays de 607 filas buscando cuál reproduce ese trío contra B o contra A: **ninguno**.
Contra A, «sin VT» da:

| población | n | Δ frente a A |
|---|---|---|
| p294 | 294 | **+0,02166** |
| np250 | 250 | **+0,00562** |
| p63 | 63 | **+0,04431** |

Es el único reparto de tres poblaciones que se parece al trío en orden y magnitud, y los tamaños
cuadran (294 + 250 + 63 = 607). **Mi lectura es que el trío son p294 / np250 / p63 frente a A**, pero
los valores no coinciden al tercer decimal (+0,0217 contra +0,025; +0,0056 contra +0,010; +0,0443
contra +0,036), así que **no está confirmado**: el envío real llevaba además el cambio de STRAT, y su
réplica exacta no está en el disco. Contra B el reparto es +0,00466 / +0,00195 / +0,01703, que no se
parece al trío en absoluto.

**Lo que no puedo dar:** el contraste «sin STRAT + sin VT» frente a B en np250 y en limpias. Esa
combinación es la que se envió como 59704742, y **no existe su réplica local**: `w_novt` parte de A
(con STRAT), y `w_nostrat/submission_before_vt.csv` es un punto anterior del pipeline, no la
contrafactual. Para darlo habría que correr una réplica nueva de 607 con los dos cambios juntos.

## Magnitud del movimiento por subpanel

Suma de |Δ rango recíproco| y media por molécula efectivamente movida. Dice si el cambio es un
empujón de un puesto o un salto grande.

**sin VT frente a A:**

| subpanel | n | movidas | suma \|Δ\| | media por movida |
|---|---|---|---|---|
| ciead | 200 | 58 | 10,22237 | 0,17625 |
| rypar | 43 | 12 | 2,35909 | 0,19659 |
| myco | 51 | 13 | 1,64549 | 0,12658 |
| mfsa | 40 | 8 | 1,60635 | 0,20079 |
| mycoext | 23 | 7 | 1,35198 | 0,19314 |
| np250 | 250 | 10 | 1,75110 | 0,17511 |

**B frente a A:**

| subpanel | n | movidas | suma \|Δ\| | media por movida |
|---|---|---|---|---|
| ciead | 200 | 18 | 3,99047 | 0,22169 |
| rypar | 43 | **0** | 0,00000 | — |
| myco | 51 | 13 | 1,64549 | 0,12658 |
| mfsa | 40 | 3 | 0,53333 | 0,17778 |
| mycoext | 23 | 7 | 1,35198 | 0,19314 |
| np250 | 250 | 3 | 1,08333 | 0,36111 |

Dos cosas que se leen aquí y no en el ΔMRR:

- **B no toca rypar en absoluto** (0 movidas de 43), mientras «sin VT» mueve 12. La ganancia de B es
  más estrecha de lo que parecía: se concentra en ciead, myco y mycoext.
- **En myco y mycoext las dos columnas son idénticas** (13 movidas / 1,64549 y 7 / 1,35198). Son
  justamente los dos subpaneles timsTOF del panel limpio, y es la misma evidencia que el anexo de
  arriba: sobre timsTOF, VT y STRAT son la misma palanca.
- La media por movida ronda 0,13-0,22 en casi todo, o sea **saltos de unos pocos puestos**, no
  rescates desde fuera del top 25. Lo confirma `c72_clases_vt.md`: la columna «fuera» es idéntica en
  A, B y C en todos los subpaneles.

