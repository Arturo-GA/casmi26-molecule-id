# Ronda 26 — Implementación CPU de Z-1 y Z-2 (especificación medida)

Fecha: 2026-12-12. Autor: hilo de investigación. Todo lo que sigue se corrió en este
contenedor, CPU, sin GPU, sin red, sin tocar el repo ni lanzar nada en Kaggle.
Código de referencia: `/tmp/r26/frag_ext.py` (no está en el repo; se reproduce abajo
pieza por pieza para que experimentos o Codex lo copien).

## 0. Qué es dato y qué es inferencia

- **Dato**: todos los números de las secciones 3 y 4 son mediciones hechas aquí sobre
  `experiments/sesion_20261208/exp03/base531/results/baseline_submission.csv`
  (43 consultas, 1075 candidatas reales) y sobre espectros sintéticos de control.
- **Inferencia**: que esto suba el LB. No está medido y no lo puedo medir: `test.parquet`
  y `train.parquet` no están en este contenedor.

## 1. Columnas exactas del test

Verificadas en el código del baseline (`source_decoded/cell_09.py`, `cell_12.py`, `cell_05.py`):

| Columna | Uso | Cuidado |
|---|---|---|
| `ms2_mzs` | array de m/z | `np.asarray(...,float).ravel()`; puede venir más corta/larga que las intensidades, recortar al mínimo |
| `ms2_normalized_intensities` | array de intensidades | filtrar `isfinite & >0` |
| `precursor_mz` | masa del precursor | puede faltar; el baseline usa `float(mz.max())` como respaldo |
| `adduct` | polaridad/aducto | 10 aductos; por defecto `[M+H]+` |
| `ionization_mode` | signo | texto `positive`/`negative`, **no** número |
| `collision_energy_ev` | energía | **puede ser un array (rampa)**: el baseline la reduce con `np.nanmean` (`mean_ce` en `cell_05.py`) |
| `molecule_id` | agrupar espectros | ~400 moléculas, ~1500 espectros |

Reutilizar `select_spectra` de `cell_09.py` (bucket `(adduct, round(ce/10))`, 2 por bucket,
máximo 12, top-120 picos) en lugar de escribir otra selección: ya está validado en el stack.

## 2. Z-1 — castigo por intensidad no explicada

### 2.1 Fragmentos (una vez por candidata, cacheado)

1. `m = Chem.MolFromSmiles(s)`; si `None`, la candidata no se puntúa (nunca se descarta de la lista).
2. Cortes de **1 y 2 enlaces** no en anillo y en anillo, con
   `Chem.FragmentOnBonds(m, idxs, addDummies=False)` + `Chem.GetMolFrags(..., asMols=True)`.
3. Para cada fragmento: masa neutra exacta `ExactMolWt`, y coste de ruptura
   `coste = Σ BDE(enlace cortado)` en kcal/mol.
4. Se guarda, por masa redondeada a 2 decimales, **el coste mínimo** (la ruptura más barata
   que explica esa masa). Resultado: tupla `[(masa, coste)]`.

BDE aproximadas suficientes para ordenar (kcal/mol), por `(elemento, elemento, orden)`,
con 1.5 para aromático y 80 como respaldo:

```
C-C 83, C=C 146, C~C 120, C-O 85, C=O 177, C~O 110, C-N 73, C=N 147, C~N 100,
C-S 65, O-O 35, N-N 39, C-Cl 81, C-Br 68, C-F 116, N-O 53, O-S 80, C-P 63, C-I 51
```

### 2.2 Emparejar picos

Para cada pico `(mz_i, it_i)` de cada espectro seleccionado:

- descartar si `it_i < 0.01` o `|mz_i − precursor_mz| ≤ 0.5` (el precursor no informa);
- tolerancia `tol_i = max(mz_i · 10e−6, 0.005 Da)`;
- se considera explicado si existe un fragmento con
  `|masa + pol·1.00727646 + k·1.00782503 − mz_i| ≤ tol_i`
  con `pol = +1` si `ionization_mode` empieza por `pos`, `−1` si no, y `k ∈ {−2,−1,0,1,2}`
  (reordenamientos de hidrógeno);
- si hay varios, se queda el **coste mínimo**.

### 2.3 Puntaje

Pesos de MetFrag (ronda 24), `alpha = 1.84`, `beta = 0.59`:

```
w_i   = (mz_i / precursor_mz)^alpha · it_i^beta
Z1(s) = ( Σ_{i explicados} w_i − lambda · Σ_{i no explicados} w_i ) / Σ_i w_i
```

con `lambda = 1.0` como punto de partida. `Z1 ∈ [−1, +1]`. Se promedia sobre los espectros
seleccionados de la molécula. El denominador normaliza, así que Z1 es comparable entre
consultas con número de picos distinto; eso es lo que faltaba en la celda de Codex.

## 3. Z-2 — tendencia del coste de ruptura con la energía de colisión

Idea: un pico que exige romper enlaces caros debe **aparecer más tarde** (a CE más alta).

1. Agrupar los picos de todos los espectros de la molécula por `round(mz, 2)`.
2. Para cada masa agrupada con ≥3 CEs distintas: `onset` = la CE más baja donde la
   intensidad llega al 5 % del máximo de ese pico en la serie.
3. `Z2(s) = Spearman(coste_de_ruptura, onset)` sobre las masas **explicadas**, exigiendo
   ≥6 masas y ≥2 valores distintos en cada vector; si no, `NaN` y la consulta no se toca.

Spearman sin scipy (Kaggle no debe ganar una dependencia por esto): rangos con promedio en
empates vía `np.argsort(kind='mergesort')` y recorrido de bloques iguales, y después Pearson
sobre los rangos centrados. Implementado y verificado.

**Precaución que descubrí al probarlo**: Z-2 **no puede usar el umbral de intensidad de Z-1**.
El filtro `it ≥ 0.01` borra justamente los picos todavía ausentes a CE baja, que son los que
definen la aparición; con el umbral puesto, `Z2` devolvía `NaN` siempre. En la implementación
`z2_score` lleva su propio `int_floor=0.0`.

Control sintético (5 picos, CE 10/20/30/40): con los onsets ordenados por coste,
`Z2 = +1.000`; con los onsets invertidos, `Z2 = −1.000`. El signo y la dirección funcionan.

## 4. Coste y techo de discriminación (medido sobre 1075 candidatas reales)

| Medición | Valor |
|---|---|
| Fragmentación (1+2 cortes) | 7.7 ms/molécula en 21 moléculas diversas; **31.8 ms/candidata** en el panel real (NPs grandes) |
| Z-1 con fragmentos ya en caché | 12.3 ms/molécula sobre 4 espectros |
| Firma de fragmentos | mediana 102 masas por candidata (p10 65, p90 141) |
| Firmas distintas en las 25 candidatas | **24.40 de 25** de media; 0 consultas con todas iguales |
| Jaccard de la firma top-1 vs rival | mediana 0.308, media 0.376, p10 0.081 |
| Pares top-1/rival con ≤2 masas de diferencia | 13 de 1032 (1.3 %) |
| m/z aleatorio explicado por azar (con desplazamientos H) | **0.7 %** mediana, 2.2 % máximo |
| m/z aleatorio explicado sin desplazamientos H | 0.3 % mediana |

Lectura: la explicación **no está saturada**. Me preocupaba que con ~102 masas candidatas
cualquier pico quedara explicado por casualidad y Z-1 no discriminara; medido, la tasa de
explicación por azar es 0.7 %, así que un pico explicado sí es evidencia. Y las firmas de las
25 candidatas casi nunca coinciden (24.4/25 distintas). Z-1 está bien condicionado.

Presupuesto: reordenar las 25 candidatas de 400 consultas son 10 000 candidatas ≈ **5.3 min**
en un hilo. Si el reordenamiento se hace sobre el pool ampliado (mediana ~180 por consulta,
72 000 candidatas) son ~38 min. Ambos caben en las 9 h, pero el pool ampliado hay que medirlo
antes de meterlo en la celda final.

## 5. El contraejemplo que hay que tener presente

Con isorramnetina `COc1cc(-c2oc3cc(O)cc(O)c3c(=O)c2O)ccc1O` y su isómero con el metoxilo
desplazado `COc1ccc(-c2oc3cc(O)cc(O)c3c(=O)c2O)cc1O`, `Z1` dio **exactamente el mismo valor**
(−0.990488 con el mismo espectro de prueba). Para isómeros de posición en el mismo anillo
aromático, los cortes de 1 y 2 enlaces generan el mismo multiconjunto de masas: Z-1 es
**ciego** a esa clase de diferencia. Separa esqueletos y fórmulas, no posiciones de
sustituyente en un mismo anillo. Esto es coherente con lo que ya se midió: la celda de Codex
no cambió ningún top-1 por fragmentos solos. No esperar de Z-1 lo que no puede dar.

## 6. Puertas que experimentos debe comprobar antes de gastar una corrida

- **G0**: `test.parquet.collision_energy_ev` — ¿es un escalar o un array (rampa)? Si es rampa,
  Z-2 no tiene sentido tal como está escrito y hay que abandonarlo. Una línea:
  `print(te.collision_energy_ev.map(lambda v: np.atleast_1d(np.asarray(v,float)).size).value_counts())`.
- **G1**: cuántas moléculas tienen ≥3 CEs distintas con el mismo aducto. Con ~3.75 espectros
  por molécula, sospecho que son pocas y que la cobertura de Z-2 será baja. Una línea:
  `te.groupby(['molecule_id','adduct']).collision_energy_ev.nunique().ge(3).groupby('molecule_id').any().mean()`.
- **G2**: Z-1 solo se evalúa sobre candidatas de la **misma fórmula** que el líder, como ya
  hacen `cell_09`/`cell_12`. Entre fórmulas distintas el término de masa ya decide.
- **G3**: conservar los guardas existentes del stack: `library_max ≥ .87/.90` protege al líder,
  y la protección de slots de entrenamiento se mantiene intacta.

## 7. Qué pasar a experimentos

Prioridad, por relación coste/evidencia:

1. **G0 y G1 primero** (segundos). Si G0 dice rampa, Z-2 muere ahí y no se gasta nada más.
2. **Z-1 como término normalizado** dentro del reordenador que ya existe en `cell_09`,
   sustituyendo el margen sin normalizar por `Z1(j) − Z1(0)`, con los mismos umbrales de votos
   por energía. Medir en los paneles 294/357, no en NP-250.
3. **Z-2 solo si G1 da cobertura ≥30 %**, y como voto de desempate, nunca como término principal.

Criterio de éxito honesto: cualquier cosa por debajo de ~0.012 de diferencia en el LB público
no se distingue del ruido (ronda 21). Con 19 top-1 cambiados el valor esperado de una segunda
final es 0.0031 (ronda 22). Así que esto se juzga en los paneles locales con IC95, no en el LB.

## 8. Qué quedó sin hacer aquí

- No pude medir Z-1 ni Z-2 sobre espectros reales: no hay `train.parquet` ni `test.parquet` en
  este contenedor. Todo lo de la sección 4 es estructural (independiente de los espectros) o
  sintético.
- `lambda`, `alpha`, `beta` y el 5 % del onset están puestos por la literatura de MetFrag
  (ronda 24), no calibrados aquí.
