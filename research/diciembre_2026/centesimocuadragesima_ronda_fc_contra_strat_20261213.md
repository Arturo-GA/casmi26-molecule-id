# Ronda 140 — Qué capa hace qué: FC es el mayor positivo, STRAT devuelve un tercio

**13-dic-2026.** Dos hallazgos. Primero, una **corrección de etiqueta** en mi
propio libro mayor de la ronda 130. Segundo, qué capas son inertes en cada panel.

## 1. Corrección: el gran positivo es FC (e160), no STRAT

En las rondas 130 y 137 etiqueté la transición `pre_e160 → pre_strat` como
STRAT. Por la convención de nombres (`submission_pre_X` = estado **antes** de
que corra X), esa transición es el efecto de **e160/FC**, y STRAT es la
siguiente.

**Prueba independiente.** El recibo `e160_0524_strat_k1_6p_h1n1_audit.json`
trae dos contadores de cabezas movidas:

| Panel | `fc_r1_moved` | `n_5p_r1_moved` (STRAT) | `n_5p_reranked` |
|---|---|---|---|
| CIeaD | **21** | **0** | 199 |
| myco | **5** | **0** | 49 |
| rypar | **6** | **0** | 43 |

Mi tabla de la ronda 137 da exactamente **21 / 5 / 6** cabezas movidas en
`pre_e160 → pre_strat`, en los tres paneles. Coincidencia exacta en tres
paneles: la transición es FC. Queda corregido.

## 2. El libro mayor de las dos capas, con el final correcto

**FC (e160), `pre_e160 → pre_strat`:**

| Panel | MRR antes | MRR después | Δ | Top1 |
|---|---|---|---|---|
| CIeaD | 0,408792 | 0,464986 | **+0,056194** | 60 → **67** |
| myco | 0,345760 | 0,367801 | **+0,022041** | 11 → 11 |
| rypar | 0,250288 | 0,282456 | **+0,032168** | 8 → 8 |
| **ponderado** | | | **+0,046756** | |

**STRAT + la fusión ±, `pre_strat → pre_c2probe` (en myco, → final):**

| Panel | Δ | Top1 |
|---|---|---|
| CIeaD | **−0,016950** | 67 → **63** |
| myco | **−0,022041** | 11 → 11 |
| rypar | 0,000000 | 8 → 8 |
| **ponderado** | **−0,015354** | |

- **FC es, con diferencia, la capa más positiva de todo el stack** (+0,0468 de
  un total neto de +0,0075), y la única que mueve cabezas con ganancia: +7 en
  CIeaD.
- **STRAT devuelve un tercio de lo que FC gana.** En myco, el **único panel
  timsTOF limpio**, devuelve **exactamente todo**: +0,022041 seguido de
  −0,022041, y el MRR final es idéntico al de antes de FC.

## 3. Un matiz que no hay que saltarse

`n_5p_r1_moved = 0` en los tres paneles: el rerank 5p de STRAT **no mueve
ninguna cabeza en ninguna parte**, pese a reordenar 199 / 49 / 43 listas. Pero
el Top1 de CIeaD cae de 67 a 63 en esa misma transición. Esas **4 cabezas
perdidas no son de STRAT**: salen de la fusión ± que corre después (recibo:
`n_pos_fused` 190, `n_neg_fused` 10 en CIeaD). La instantánea no separa las dos.

**Consecuencia para B.** Quitar STRAT no quita esas 4 pérdidas de cabeza. Lo
que quitar STRAT sí recupera es el MRR de cola, que es donde está el −0,0220
de myco. No se puede prometer Top1 con esto.

## 4. Qué capas son inertes, por panel

Cambios de conjunto / cambios de sólo orden, por capa:

| Capa | CIeaD | myco | rypar |
|---|---|---|---|
| dualsync | 0/21 | **0/0** | 0/14 |
| APEX_EXTLIB | 2/8 | **0/0** | **0/0** |
| **VT** | **127/0** | **0/0** | **42/0** |
| AGREE | 14/0 | **0/0** | 2/0 |
| overlay | **0/0** | **0/0** | **0/0** |
| FC (e160) | 1/199 | 1/50 | 1/42 |

- **overlay no hace absolutamente nada en ninguno de los tres paneles**: ni un
  cambio de conjunto ni uno de orden en 294 consultas.
- **VT es completamente inerte en myco**: cambia el conjunto de candidatas en
  127 de 200 consultas de CIeaD y en 42 de 43 de rypar, y en **0 de 51** de
  myco. No es saturación: las 51 listas de myco y las 43 de rypar están llenas
  a 25, y en rypar VT sigue intercambiando miembros.

## 5. Lectura

- **Dato.** En el único panel timsTOF que tenemos, dos de las capas que más
  mueven el conjunto en los otros paneles (VT y AGREE) no hacen nada, y STRAT
  anula exactamente lo que FC gana.
- **Inferencia.** myco es **ciego a VT por construcción**, no por azar. Eso
  explica por qué el panel y el tablero discrepan sobre VT (panel +0,025,
  tablero −0,049): el panel que debería hablar del régimen timsTOF no tiene
  nada que decir sobre esa capa.
- **Lo que el tablero ya dijo sobre STRAT:** quitarla costó **−0,003** en
  público (ronda 131). Es un negativo diminuto, del orden de una molécula
  sobre ~130, mientras que los tres paneles coinciden en que STRAT no es
  positiva en ninguno. **Eso refuerza a B como segundo final**, ahora con
  mecanismo y no sólo con diversidad estructural: B conserva la ganancia de FC
  en el eje timsTOF en lugar de devolverla.
- No propongo tocar nada del stack. Lo que esto cambia es el **argumento** de
  la elección del par, que es lo único que queda vivo a estas horas.
