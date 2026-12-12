# Las 21 verdades limpias que están en el pool por debajo del puesto 25

**Fecha:** 2026-12-12 · **Medido en CPU** sobre el replay de A (`exp100/out/w_base`), sin GPU.

## De dónde salen

En las **357 limpias** (el panel sin np250), la verdad cae **fuera del top 25 en 85 moléculas** —
el bloque más grande y el único que ningún reordenador puede tocar. Cruzando esas 85 contra el pool
recuperado, el bloque VT y las listas de ingeniería:

- **21 (24,7 %)** sí están entre nuestras candidatas, por debajo del corte.
- **64 (75,3 %)** no aparecen en ninguna de las tres fuentes. Para esas no sirve ningún
  reordenamiento ni ninguna ventana más ancha: solo generar mejores candidatas.

Y un control que confirma la fuga una vez más: **np250 tiene 0 verdades fuera del top 25**, las 250.

## Cuánto valen de verdad

Corrijo mi propia cifra, que presenté con demasiado optimismo. **+0,059 es el techo solo si las 21
llegaran al puesto 1.** Si únicamente entran en el top 25, el aporte real es del orden de
**+0,0024**. Sigue por encima del margen de 0,001 en el que decidimos, pero es marginal.

## Las 21, una por una

| Panel | Molécula | Aducto(s) | m/z precursor | Canal de origen | Puesto en el canal |
|---|---|---|---|---|---|
| ciead | BT_17c65282240585abea88 | [M+H]+ | 113,0597 | eng — **sin puntaje** | 32/40 |
| ciead | BT_4dd1f132d3f8f47e8892 | [M+H]+ | 273,1485 | eng — **sin puntaje** | 34/40 |
| ciead | BT_52f2192df435d3a1f17a | [M+H]+, [M-H]- | 418,1628 | pc (con `pc_fz`) | 1/25 |
| ciead | BT_5c334ba823268f73f53e | [M+H]+, [M-H]- | 168,0423 | eng — **sin puntaje** | 20/40 |
| ciead | BT_72b77311f6a8a562b7e5 | [M+H]+ | 245,1172 | eng — **sin puntaje** | 27/40 |
| ciead | BT_90186d04d3d0189bccb1 | [M+H]+, [M-H]- | 460,2097 | eng — **sin puntaje** | 9/40 |
| ciead | BT_d46d7eac7c887908d754 | [M+H]+, [M-H]- | 194,0943 | eng — **sin puntaje** | 33/40 |
| ciead | BT_f5bfc569607cdbf1fbf6 | [M+H]+ | 489,1146 | pc (con `pc_fz`) | 2/25 |
| mfsa | BT_17539533d713f940b235 | [M+H]+, [M-H]- | 548,2987 | pc (con `pc_fz`) | 4/25 |
| mfsa | BT_2d216956f80b2d6d1245 | [M+H]+, [M-H]- | 519,2953 | pc (con `pc_fz`) | 6/25 |
| mfsa | BT_5154a15c818a20223dea | [M+H]+, [M-H]- | 548,2982 | pc (con `pc_fz`) | 6/25 |
| myco | BT_10d191430219d04e28c7 | [M+H]+ | 455,2064 | eng — **sin puntaje** | 12/40 |
| myco | BT_13154d9e7d77be44bb87 | [M+H]+ | 480,2745 | eng — **sin puntaje** | 17/30 |
| myco | BT_26edffed576dbfc2e4c0 | [M+H]+ | 307,1540 | eng — **sin puntaje** | 12/40 |
| myco | BT_441e2af13518f9113d75 | [M+H]+ | 927,4162 | vt (con puntaje `s`) | 9/50 |
| mycoext | BT_4fa679ef7aa9463cc822 | [M+H]+ | 415,1024 | vt (con puntaje `s`) | 15/50 |
| rypar | BT_100ee0c0bbbc21960c5f | [M+H]+, [M-H]- | 420,1573 | eng — **sin puntaje** | 15/40 |
| rypar | BT_553666942bcbcb48cf1d | [M-H]- | 423,1813 | eng — **sin puntaje** | 26/40 |
| rypar | BT_87372d6a67c71e43480c | [M-H]- | 439,1762 | vt (con puntaje `s`) | 16/50 |
| rypar | BT_940cdffef0e39fa9ce31 | [M+H]+, [M-H]- | 328,0947 | eng — **sin puntaje** | 21/40 |
| rypar | BT_b88904df43598d5cb115 | [M+H]+, [M-H]- | 452,1835 | vt (con puntaje `s`) | 10/50 |

Una nota de honestidad sobre la columna «canal de origen»: el replay guarda **en qué lista está** la
candidata (`vt_lists`, `pc_lists`, `eng_lists`), no su procedencia bibliográfica. **No puedo decir si
viene de train, PubChemLite, COCONUT, ExtLib o de una analogía**, porque esa trazabilidad no se
almacena. Lo que sí se puede afirmar, y es lo que decide el asunto, es cuál lleva puntaje y cuál no.

Solo **1 de las 21** comparte fórmula con el puesto 1 actual. Es decir, **esto no es un problema de
isómeros**: en 20 de 21 casos la candidata correcta ni compite con la cabeza por la misma fórmula,
simplemente está sepultada.

## El barrido de profundidad, y por qué la línea se cierra

Barrido con el reordenador existente, sin ajustar ningún parámetro al panel, profundidad
D ∈ {25, 40, 60, 100, pool completo}, quedándose con los 25 primeros:

| D | de las 21 entran | puesto | top-1 perdidos | ΔMRR | IC95 |
|---|---:|---|---:|---:|---|
| 25 | 0 | — | 0 | +0,00000 | [+0,00000, +0,00000] |
| 40 | 0 | — | 0 | +0,00000 | [+0,00000, +0,00000] |
| 60 | 0 | — | 0 | +0,00000 | [+0,00000, +0,00000] |
| 100 | 0 | — | 0 | +0,00000 | [+0,00000, +0,00000] |
| pool completo | 0 | — | 0 | +0,00000 | [+0,00000, +0,00000] |

**La causa no es la profundidad.** De las 21, **solo 4 tienen un puntaje almacenado** con el que un
reordenador pueda colocarlas (las de `vt`, que guarda `s`), y 5 más están en `pc`, que guarda
`pc_fz`. **12 están únicamente en `eng_lists`, que almacena solo SMILES y claves — ningún puntaje de
ningún tipo.** Una candidata sin puntaje no la coloca ningún reordenador a ninguna profundidad, y
ampliar D no inventa el número que falta.

**Criterio de cierre: cumplido para cerrar.** Ninguna de las que podrían entrar lo hace, ΔMRR es
exactamente 0 en todas las profundidades y no se pierde ningún top-1 — pero el motivo es que el
experimento no tiene nada que mover. **La línea se cierra como estaba definida.** Lo que quedaría
abierto es otra cosa, con otro coste: **puntuar esas 12 candidatas**, que es trabajo de generación de
señal, no un parámetro que barrer.

## Reproducir

```
exp102/fuera85.py          # el reparto de las 85 entre pool / VT / ninguna parte
exp102/pool21.py           # en qué fuente y en qué puesto está cada una de las 21
exp102/pool21_detalle.py   # aductos, m/z del precursor y canal
exp102/barrido_d.py        # el barrido de profundidad con IC bootstrap
```
