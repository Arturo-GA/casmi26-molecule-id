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
