# Ronda 67 — los diez aductos del test, etapa por etapa, con el arreglo exacto

Fecha: 2026-12-12. Autor: hilo "Averiguar cómo es el test oculto".
**Todo lo de abajo está verificado leyendo el código**, no inferido. Fuentes exactas, rama
`origin/exp/sesion-8-dic`:

- `experiments/sesion_20261208/20261209/exp98/iter17_cell.py` (la celda iter17 del notebook 0,532,
  que lleva empotrados `pv.py` y `pv_fp.py`)
- `experiments/sesion_20261208/baseline/kaggle_v1/source_decoded/cell_18.py` (overlay ExtLib)
- `experiments/sesion_20261208/baseline/kaggle_v1/source_decoded/cell_31.py` (**simulación**, no
  producción: `_sim_extlib_adduct`, "Figure 10")
- `experiments/sesion_20261208/20261209/exp91/prepare_lite.py` y `exp91/build_runner_in.py`
  (mapeo a ms-pred)
- `investigacion/ice_ceguera.md` para `COV` de ICEBERG/GLACIER

Los diez aductos del test, según `docs/COMPETITION.md`: `[M+H]+`, `[M+NH4]+`, `[M-H2O+H]+`,
`[M-2H2O+H]+`, `[M+Na]+`, `[M+K]+`, `[M-H]-`, `[M-H2O-H]-`, `[M+CH2O2-H]-`, `[M+Cl]-`.

## La tabla

✅ reconocido · ⚠️ reconocido pero sin emparejamiento cruzado · ❌ no reconocido

| Aducto del test | `pv.ADDUCTS` (masa neutra) | `pv_fp.ADDUCT_LIST` (FPNet) | `pv.CARRIERS` (MetFrag-lite) | `ADDUCT_DELTA` de cell_18 (overlay ExtLib) | compat. cruzada cell_18 | ICEBERG/GLACIER (`COV`) |
|---|---|---|---|---|---|---|
| `[M+H]+` | ✅ `PROTON` | ✅ ix 0 | ✅ | ✅ 1,007276 | ✅ POS_COMPAT | ✅ |
| `[M+NH4]+` | ✅ `NH4−E` | ✅ ix 1 | ✅ | ✅ 18,033823 | ✅ POS_COMPAT | ❌ (los pesos sí lo indexan) |
| `[M-H2O+H]+` | ✅ `PROTON−H2O` | ✅ ix 4 | ✅ | ✅ −17,003289 | ✅ POS_COMPAT | ❌ (ms-pred no lo tiene) |
| **`[M-2H2O+H]+`** | ✅ `PROTON−2·H2O` | ✅ ix 5 | ✅ | **❌ AUSENTE** | ⚠️ solo consigo mismo | ❌ |
| `[M+Na]+` | ✅ `Na−E` | ✅ ix 2 | ✅ | ✅ 22,989218 | ⚠️ solo consigo mismo | ✅ |
| `[M+K]+` | ✅ `K−E` | ✅ ix 3 | ✅ | ✅ 38,963158 | ⚠️ solo consigo mismo | ❌ (mapeado en `MSPRED`, **sin confirmar en los pesos**) |
| `[M-H]-` | ✅ `−PROTON` | ✅ ix 7 | ✅ | ✅ −1,007276 | ✅ NEG_COMPAT | ❌ (los pesos sí lo indexan) |
| **`[M-H2O-H]-`** | ✅ `−PROTON−H2O` | ✅ ix 8 | ✅ | **❌ AUSENTE** | ⚠️ solo consigo mismo | ❌ |
| `[M+CH2O2-H]-` | ✅ `FORMATE−PROTON` | ✅ ix 9 | ✅ | ✅ 44,998201 | ✅ NEG_COMPAT | ❌ (**mapeo ya escrito**: `'[M+CH2O2-H]-' → '[M+CHO2]-'`) |
| `[M+Cl]-` | ✅ `Cl+E` | ✅ ix 11 | ✅ | ✅ 34,969402 | ⚠️ **no está en NEG_COMPAT** | ❌ (los pesos sí lo indexan) |

**Conclusión de la tabla, y corrige lo que me llegó:** el **diccionario de masa del motor principal
(`pv.ADDUCTS`, 29 entradas) tiene los diez aductos**, igual que la lista de FPNet (26 entradas,
`<unk>` para el resto) y los `CARRIERS` de MetFrag-lite, que son **exactamente esos diez**. No
faltan nueve aductos ahí. El hueco real está en **otras dos etapas**.

## Hueco 1 (el caro): cell_18 calcula mal la masa neutra de dos aductos

`cell_18.py`, línea del uso:

```python
delta = ADDUCT_DELTA.get(adduct, 1.007276 * mode)
nm = prec - delta
```

`ADDUCT_DELTA` **no tiene** `[M-2H2O+H]+` ni `[M-H2O-H]-`, así que el `.get` cae al valor por
defecto `±1,007276` **en silencio**, y la masa neutra de la consulta sale:

| Aducto | masa neutra que calcula | error |
|---|---|---|
| `[M-2H2O+H]+` | `prec − 1,007276` | **+36,0211 Da de más** |
| `[M-H2O-H]-` | `prec + 1,007276` | **+18,0106 Da de más** |

Con un error de 36 Da o de 18 Da, **las candidatas que el overlay selecciona por masa para esas
consultas son otras moléculas**: no es una oportunidad perdida, es ruido insertado.

### Arreglo exacto (dos líneas, ninguna otra)

Añadir a `ADDUCT_DELTA` de `cell_18.py`, con la misma convención que ya usa
(`[M-H2O+H]+ = 1,007276 − 18,010565 = −17,003289`, comprobado):

```python
'[M-2H2O+H]+': -35.013853,   #  1.007276 - 2*18.010565
'[M-H2O-H]-' : -19.017841,   # -1.007276 -   18.010565
```

Verificado con las masas de `pv.MASS`: protón 1,007276, H₂O 18,010565, y el valor existente de
`[M-H2O+H]+` reproduce −17,003288, o sea la misma convención.

### Y un arreglo de compatibilidad, este **sí hay que medirlo antes**

```python
POS_COMPAT = frozenset({'[M+H]+', '[M+NH4]+', '[M-H2O+H]+', '[M-2H2O+H]+'})
NEG_COMPAT = frozenset({'[M-H]-', '[M+CH2O2-H]-', '[M+HCOO]-', '[M+CHO2]-', '[M+CH3COO]-',
                        '[M-H2O-H]-', '[M+Cl]-'})
```

Lo de `[M-2H2O+H]+` y `[M-H2O-H]-` es coherente con lo que ya hace el código con `[M-H2O+H]+`.
Lo de **`[M+Cl]-` es una propuesta**, no una corrección: hoy solo empareja con referencias
`[M+Cl]-` exactas. A favor está que los propios `CARRIERS` del pipeline le dan como portadores
`(−PROTON, Cl+E)`, es decir que trata sus fragmentos como los de un desprotonado. En contra, que
reordena. **Medirlo con el protocolo de siempre: elegir en una mitad y validar en la otra.**
`[M+Na]+` y `[M+K]+` los dejaría fuera: los espectros sodiados y potasiados fragmentan de otro
modo y ahí la exclusión es defendible.

## Hueco 2 (el conocido): ICEBERG/GLACIER puntúan 2 de 10

`COV = ('[M+H]+', '[M+Na]+')` en `ice_runner.py` línea 34. Los pesos 2.1 indexan además `[M-H]-`,
`[M+Cl]-`, `[M+CHO2]-` y `[M+NH4]+`, o sea **6 de los 10**. El mapeo de nombres ya está escrito en
el repo, en `exp91/prepare_lite.py`:

```python
MSPRED = {'[M+H]+': '[M+H]+', '[M-H]-': '[M-H]-', '[M+CH2O2-H]-': '[M+CHO2]-', '[M+Na]+': '[M+Na]+',
          '[M+NH4]+': '[M+NH4]+', '[M+Cl]-': '[M+Cl]-', '[M+K]+': '[M+K]+'}
```

**Arreglo:** `COV = tuple(MSPRED)` menos los que el checkpoint no indexe, y traducir el nombre con
`MSPRED` al pedir la predicción. Dos avisos:

1. **`[M+K]+` está en `MSPRED` pero no en la lista de seis que `ice_ceguera.md` leyó en los pesos.**
   Antes de incluirlo hay que mirar el vocabulario de aductos del propio checkpoint; si no está,
   fuera.
2. **Los tres aductos de pérdida de agua (`[M-H2O+H]+`, `[M-2H2O+H]+`, `[M-H2O-H]-`) no existen en
   ms-pred**, así que para ellos **no hay mapeo de nombre posible**. La única vía es tratarlos como
   `[M+H]+` / `[M-H]-` de la molécula **deshidratada** (restar 1 o 2 H₂O a la candidata), que es la
   idea que GLACIER ya aplica con su política de sustitutos (`h_only` 54, `na_dropped` 71,
   `proxy_mols` 19, `proxy_spectra` 57). Eso **no es un arreglo de mapeo, es una aproximación
   química**: hay que medirla, no aplicarla a ciegas.

## Lo que hay que contar antes de decidir prioridad

No sé cuántos espectros del test llevan `[M-2H2O+H]+` y `[M-H2O-H]-`. Dos conteos de segundos
sobre `test.parquet`: **espectros y moléculas por aducto**. Si esos dos aductos son una fracción
apreciable, el hueco 1 es la corrección más barata que queda en todo el proyecto: dos líneas, sin
GPU, y hoy está metiendo candidatas de una masa equivocada.

## Lo que no afirmo

- No he ejecutado el notebook; esto es lectura de las celdas committeadas. Si el kernel enviado
  trae una versión distinta de `cell_18`, hay que repetir la comprobación sobre ella.
- `cell_31.py` es la **simulación** del overlay, no producción. Vale la pena notar que su reparto
  de aductos (`[M+H]+` 0,44 · `[M+NH4]+` 0,14 · `[M-H2O+H]+` 0,10 · `[M-H]-` 0,20 ·
  `[M+HCOO]-` 0,12) **no incluye ninguno de los dos aductos del hueco 1**, así que la ganancia
  simulada del overlay nunca los modeló.
- No he comprobado el vocabulario interno de los checkpoints de ICEBERG/GLACIER; me apoyo en lo
  que `ice_ceguera.md` leyó.

---

## CONTEO RECIBIDO (2026-12-12, 19:19 UTC) — el hueco 1 no toca el test visible

Experimentos contó `test.parquet` visible: 1.213 espectros, 400 moléculas. Por espectros:
`[M+H]+` 79,1 % · `[M-H]-` 15,9 % · `[M+CH2O2-H]-` 2,6 % · `[M+Na]+` 1,8 % · `[M+NH4]+` 0,3 % ·
`[M+K]+` 0,2 % · `[M+Cl]-` 0,2 %. **`[M-2H2O+H]+` y `[M-H2O-H]-`: 0 espectros.** 27 moléculas
tienen solo espectros negativos.

Qué cambia y qué no:

- **AD-1 baja de prioridad**: en lo visible no hay ni un espectro de esos dos aductos.
- **Pero el anfitrión los lista entre los diez del test** (`docs/COMPETITION.md`), y el visible son
  1.213 de los ~1.500 espectros anunciados: los ~290 que faltan pueden traerlos. Con 0 de 1.213
  observados, una cota razonable es **menos del 0,25 % de los espectros**, o sea del orden de **1 a
  3 espectros y 1 o 2 moléculas**.
- Una molécula privada vale 0,0036 (ronda 53), así que el valor esperado del arreglo es del orden
  de **+0,000 a +0,004**, con el caso bueno nada despreciable.
- **Y el arreglo es inocuo**: añadir dos claves a un diccionario no cambia nada para los siete
  aductos observados, y donde actúa solo puede corregir una masa que hoy está mal por 36 o 18 Da.
  **Δ ≥ 0 por construcción.** Por eso sigo recomendando añadir las dos líneas, aunque no se pueda
  medir su efecto.
- **AD-2 (los cambios de `POS_COMPAT`/`NEG_COMPAT`) no los recomiendo ya**: reordenan y su único
  beneficio medible sería en `[M+Cl]-`, que es el 0,2 % de los espectros. No vale el riesgo a este
  margen.
- **AD-3 sigue siendo la buena**: experimentos ya la está midiendo en Kaggle, `COV` de 2 a 6
  aductos sobre 46 moléculas limpias, con `[M+CH2O2-H]-` traducido a `[M+CHO2]-`. Ahí sí hay masa
  crítica: `[M-H]-` solo es el 15,9 % de los espectros, pero son 27 moléculas que **solo** tienen
  espectros negativos, y para esas el simulador hoy no aporta nada.
