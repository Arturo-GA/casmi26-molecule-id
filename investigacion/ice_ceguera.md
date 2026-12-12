# Ceguera a ICEBERG/GLACIER: no es un fallo de nombres, es una lista de dos entradas escrita a mano

**El hallazgo: el runner solo acepta dos aductos — `COV = ('[M+H]+', '[M+Na]+')`, línea 34 de
`ice_runner.py` — mientras que los pesos 2.1 que carga tienen índice para `[M-H]-`, `[M+Cl]-`,
`[M+CHO2]-` y `[M+NH4]+`. El modelo puede puntuarlos; el envoltorio se niega a pedírselo.** Eso deja
ciegas al 19 % de los espectros del test visible y 29 de sus 400 moléculas, y no cuesta ni un segundo de
GPU arreglarlo.

## 1. Cuántas listas quedan ciegas, y por qué

| Panel 607 | |
|---|---:|
| Cubiertas por la regla ICE/GL | 558 |
| **Ciegas** | **49** |
| — solo modo negativo | 33 |
| — positivas con aducto no admitido (`[M+NH4]+`) | 16 |

El 558 reproduce exactamente el `n_ice_scored: 558` del `replay_audit.json`, y el 33 coincide con su
`n_neg_fused: 33`, así que la regla reconstruida es la que de verdad se aplicó. GLACIER llega a 571 porque
su política H1N1 añade sustitutos: `h_only` 54, `na_dropped` 71, `proxy_mols` 19, `proxy_spectra` 57.

**El presupuesto de tiempo no explica ni una sola lista ciega.** En la corrida de commit, GLACIER cargó y
puntuó las 11 moléculas cubiertas de 11 en **23,2 s** (543 trabajos, ~77/s, `n_pred_fail: 0`), y el
notebook completo terminó en **2.820 s de un tope de 8,65 h** — el 9 %. Los parámetros que lo controlarían
son `budget_s` del runner (`--budget`, recomendado 2.700 s) y el `top_n` de candidatas; ninguno está
cerca de su límite. No hay nada que ganar tocándolos.

## 2. Lo que cuesta, en las 357 limpias

| Grupo | n | MRR@25 | top-1 |
|---|---:|---:|---:|
| **Ciegas** | 15 | **0,29569** | 3/15 = 0,200 |
| Con simulador | 342 | **0,44743** | 108/342 = 0,316 |

Las listas ciegas rinden **un tercio menos de MRR**. Con n = 15 el intervalo es ancho y parte de la
diferencia será que esas moléculas son intrínsecamente más difíciles (modo negativo, menos biblioteca),
no solo que les falte el simulador. Pero marca el tamaño del hueco.

## 3. El test visible: 1.213 espectros, 400 moléculas

| Aducto | Espectros | Fracción |
|---|---:|---:|
| `[M+H]+` | 959 | 0,7906 |
| `[M-H]-` | 193 | 0,1591 |
| `[M+CH2O2-H]-` | 31 | 0,0256 |
| `[M+Na]+` | 22 | 0,0181 |
| `[M+NH4]+` | 4 | 0,0033 |
| `[M+K]+` | 2 | 0,0016 |
| `[M+Cl]-` | 2 | 0,0016 |

Modo negativo: **226 de 1.213 espectros (18,6 %)**; 124 moléculas tienen algún espectro negativo y **27
solo tienen negativos**. Cubiertas por la regla: 371 de 400; **29 ciegas**.

**`[M-2H2O+H]+` no aparece: 0 espectros.** Esa parte de la hipótesis no aplica a este test.

## 4. Los tres puntos que se pidieron comprobar

**(a) ¿Traduce los nombres?** No hace falta para la mayoría, y por eso el diagnóstico de «problema de
nombre» no es el correcto. El mapa `ion2onehot_pos` que viaja en el dataset **ya acepta las dos
grafías** de cada aducto que le importa (`[M-H2O+H]+` y `[M+H-H2O]+` → 3; `[M+H3N+H]+` y `[M+NH4]+` → 4;
`[M-H4O2+H]+` y `[M+H-2H2O]+` → 6). El que **sí** necesitaría traducción es `[M+CH2O2-H]-` del test
frente a `[M+CHO2]-` del mapa (índice 9) — 31 espectros. Pero es irrelevante hoy, porque **el filtro
`COV` corta antes de llegar al mapa**: ni `[M-H]-`, que sí está en el mapa con su nombre exacto e índice
10, llega a consultarse.

**(b) ¿El mapa corresponde a la 2.1?** **Sí, verificado.** El archivo lleva los índices 2.1 activos
(`[M+CHO2]-` 9, `[M-H]-` 10, `[M+Cl]-` 11, `[M-H2O-H]-` 12, `[M-H-CO2]-` 13) y los de la 2.0 comentados
con su propia advertencia: «uncomment the following if you need compatibility with the ICEBERG 2.0
weights». Ese desplazamiento de los índices negativos está contemplado y resuelto del lado correcto.

**(c) ¿Dónde se calculan las puntuaciones del test oculto?** **Corrijo lo que dije antes: se calculan
dentro del propio kernel, no fuera.** La celda 43 lee `query = comp / 'test.parquet'` y lanza
`ice_runner.py` en subproceso, con el archivo **fijado por hash**:
`dc0d5d1e14053e2e7d9088817c620d6615372abc3afdd02be2fc7ff9ee0b2802`, idéntico al que declara el MANIFEST
del dataset. El «nothing is recomputed» de la celda 40 se refiere a que la auditoría relee resultados ya
producidos **en esa misma corrida**, no a que vengan precalculados de otra parte.

Eso es la buena y la mala noticia a la vez: **la corrección se aplicaría sobre el test oculto en el mismo
envío**, sin necesidad de pesos ni datasets nuevos; pero `COV` vive dentro de un archivo fijado por
hash, así que ampliarlo exige o publicar un dataset con el runner modificado, o parchear `COV` en memoria
tras cargar el módulo y asumir que la comprobación de hash ya pasó. Lo segundo es una línea, y es
auditable.

## Qué propondría medir, en este orden

1. Ampliar `COV` a `[M-H]-` (193 espectros, el 16 % del test) y traducir `[M+CH2O2-H]- → [M+CHO2]-`.
   Coste: ~20 % más de predicciones sobre una corrida que usa el 9 % de su presupuesto.
2. Medir en las 357 limpias si las 15 listas ciegas mejoran, antes de tocar un envío.
3. `[M+NH4]+` (índice 4) y `[M+Cl]-` (11) después: 6 espectros entre los dos, casi nada que ganar.
