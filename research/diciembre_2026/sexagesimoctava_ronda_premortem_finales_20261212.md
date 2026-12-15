# Ronda 68 — Pre-mortem de las dos finales (A y B)

Fecha: 12-dic-2026. Encargo: recorrer los dos notebooks finales y listar cada punto donde un dato
no visto puede lanzar excepción, dejar una fila vacía o faltante, o pasarse del tope de tiempo.

Método: extraje las 33 celdas decodificadas de `baseline/kaggle_v1/source_decoded/` (el tronco
0,531 que cosmorin reusó en su 0,532, y que por tanto está en **los dos** finales), más
`exp102/mt8_cell.py` (solo B) y `exp98/base_last_cell.py`. Con `ast` marqué cada `assert` y cada
`raise` que **no** está dentro del cuerpo de un `try`, y para cada uno su función contenedora. Lo
que está dentro de una función llamada desde un `try` está cubierto; lo que está a nivel de celda,
no.

**Hallazgo estructural:** las once etapas (celdas 16, 19, 20, 21, 22, 23, 24, 25, 33, 40 y MT8)
están bien construidas: cada una envuelve su trabajo en `try/except`, varias guardan los bytes del
padre y los restauran (`restored_parent_bytes`), y todas tienen guarda de sesión. El riesgo **no**
está en las etapas. Está en cuatro puertas de verificación a nivel de celda que no tienen red, y
que convierten un `submission.csv` ya escrito y puntuable en un kernel en error, es decir en cero.

**Corrección a lo que creíamos:** la celda 41 no es exclusiva de A. `ESTADO_AUTONOMO.md` lo dice
("el Twelve-Model Rank 2-25 Fusion ya es nuestra celda 41") y `exp98/build_kernels.py` construye
los dos finales sobre el notebook de cosmorin, que es el tronco 0,531 completo. El riesgo P-1 está
en A **y** en B.

---

## P-1 · GRAVÍSIMO · celda 41 (última celda, A y B)

```
L6   assert _v66ag_analog.is_file(), 'V66AG analog channel did not finish'
L8   assert _v66ag_n_analog > 0, 'V66AG analog channel returned no candidates'
L13  assert len(_pred_rows) == len(_sample_ids) and {r['molecule_id'] for r in _pred_rows} == _sample_ids
L14  assert all(len(r['smiles'].split(';')) <= 25 for r in _pred_rows)
```

Cuatro asserts, cero `except`, cero guarda `IS_RERUN`, y es la **última** celda del notebook: todo
el trabajo ya está hecho y `submission.csv` ya está en disco cuando corren.

Cuatro disparadores, todos alcanzables con datos no vistos:

| Disparo | Línea que lo produce | Qué pasa |
|---|---|---|
| El rerun llega a la etapa de analogías pasadas 6,5 h | `cell_33:71` `if (t0-NB_T0)/3600 > ANALOG_MAX_HOURS: return` | no se escribe `analog_cands.json` → muere L6 |
| El canal de analogías lanza cualquier excepción | `cell_33:196` `try: _analog_overlay() except: print('[analog] failed; submission preserved')` | falla en cerrado, pero deja el JSON ausente → muere L6 |
| Todas las moléculas pasan el plazo del bucle | `cell_33:106-111` `_an_deadline = min(t+2700, NB_T0+7,25h)` | `dumped == {}`, el JSON se escribe vacío → muere L8 |
| Una lista del canal pasa de 25 | `cell_33:183` `assert ... max() <= 25` (dentro del canal, capturado arriba) | sin JSON → muere L6 |

Nótese la ironía: la celda 33 está escrita para fallar en cerrado ("one molecule must never sink the
submission") y la celda 41 convierte ese fallo seguro en pérdida total. Además L13 exige el conjunto
exacto de ids y L14 el tope de 25, dos condiciones que el scorer oficial **tolera** (corta a 25 y no
exige orden): esa puerta mata por cosas que no nos costarían puntos.

**Parche mínimo** (reemplaza las cuatro líneas; no borra nada, repara y luego verifica):

```python
try:
    _v66ag_n_analog = 0
    if _v66ag_analog.is_file():
        _v66ag_n_analog = len(_v66ag_json.loads(_v66ag_analog.read_text()))
    if _v66ag_n_analog == 0:
        print('[v66ag] WARNING: analog channel sin candidatas; submission.csv se conserva', flush=True)
    import csv as _fx_csv
    _sample_ids = [r['molecule_id'] for r in _fx_csv.DictReader((COMP/'sample_submission.csv').open(encoding='utf8', newline=''))]
    _rows = {r['molecule_id']: r['smiles'] for r in _fx_csv.DictReader(_v66ag_file.open(encoding='utf8', newline=''))}
    _fb = next(iter(_rows.values()), 'CCO').split(';')[0] or 'CCO'
    _fix = []
    for _m in _sample_ids:                      # orden y cobertura del sample
        _c, _seen = [], set()
        for _s in str(_rows.get(_m, '')).split(';'):
            _s = _s.strip()
            if _s and _s not in _seen:
                _seen.add(_s); _c.append(_s)
        _fix.append((_m, ';'.join((_c or [_fb])[:25])))   # nunca vacía, nunca > 25
    with _v66ag_file.open('w', encoding='utf8', newline='') as _fh:
        _w = _fx_csv.writer(_fh); _w.writerow(['molecule_id','smiles']); _w.writerows(_fix)
    print('[v66ag] filas', len(_fix), '| reparadas', sum(1 for m,s in _fix if _rows.get(m) != s), flush=True)
except Exception:
    import traceback; traceback.print_exc()
    if not globals().get('IS_RERUN'):
        raise
    print('[v66ag] error en la verificacion final: submission.csv se conserva tal cual', flush=True)
```

La guarda `if not globals().get("IS_RERUN"): raise` es la misma que ya usa la capa NEON17 en la
celda 39, así que no es un patrón nuevo en este notebook: en el commit seguimos viendo el error, en
el rerun de puntuación nunca perdemos el envío.

---

## P-2 · GRAVE · tres puertas más de asserts a nivel de celda (tronco común, A y B)

Doce asserts top-level, ninguno dentro de un `try`:

- `cell_11:44-48` — `is_file`, orden igual a `SAMPLE_IDS` + unicidad, `between(1,25)`, todos no vacíos.
- `cell_13:30-33` — columnas, orden + unicidad, `between(1,25)`, no vacíos y sin duplicados.
- `cell_14:483-486` — los mismos cuatro, justo después de escribir `submission.csv`.

Las cuatro condiciones y lo que de verdad cuestan:

| Condición | ¿La tolera el scorer? | Efecto hoy |
|---|---|---|
| orden de filas distinto a `sample_submission` | sí, puntúa por `molecule_id` | kernel en error → 0 |
| un SMILES literal repetido en la lista | sí, solo gasta un puesto | kernel en error → 0 |
| lista de más de 25 | sí, corta a 25 | kernel en error → 0 |
| lista vacía | **no**, lanza `ParticipantVisibleError` y tumba el envío entero | kernel en error → 0 |

Tres de cuatro matan por nada. El caso de la lista vacía sí es fatal de verdad, pero la respuesta
correcta es repararlo, no abortar. Camino no visto que llega a la lista vacía: `cell_11:22-38`
restaura por orden desde siete ficheros de respaldo, el último `COMP/'sample_submission.csv'`; con
moléculas nuevas, un respaldo construido a medias puede traer una fila sin candidatas.

**Parche mínimo:** envolver cada una de las tres puertas en el mismo `try/except` de P-1 (reparar,
reescribir, imprimir, y `raise` solo si no es rerun). Son tres bloques de ocho líneas y no cambian
ninguna línea existente de las etapas.

---

## P-3 · GRAVE y barato · falta la red de seguridad final

Hoy la última cosa que toca `submission.csv` es una puerta que puede matar. Lo que falta es lo
contrario: una celda final nueva, la última de los dos notebooks, que **nunca lance** y que deje el
fichero válido por construcción. Es exactamente `herramientas/validar_envio.py` en modo reparar:
strip, quitar vacíos, dedup conservando orden, truncar a 25, reordenar a `sample_submission`,
rellenar ids faltantes con la cabeza de otra fila, escribir atómicamente e imprimir el informe.
Con esa celda al final, P-1 y P-2 bajan de "pérdida total" a "aviso en el log".

---

## P-4 · MEDIO · mezcla de polaridad en `pv_fp.molecule_logits` (iter17, A y B)

Para el modelo *merged*, la función toma `adduct[0]`, `instr[0]`, `ce = 25.0`,
`mode = float(np.mean(mode))` y `pm = float(np.median(prec))` sobre **todos** los espectros de la
molécula. Una molécula con espectros positivos y negativos a la vez da `mode ≈ 0`, un valor que el
modelo no vio nunca en entrenamiento (siempre +1 o −1), y una mediana de precursores que no
corresponde a ningún aducto real. En la parte visible hay 27 moléculas solo negativas; **falta el
conteo de moléculas con las dos polaridades** (se lo pido a experimentos).

Parche mínimo: agrupar los espectros por `ionization_mode`, calcular los logits por grupo y
promediarlos; o, más conservador, quedarse con la polaridad que más espectros aporta.

---

## P-5 · MEDIO · `cell_18.ADDUCT_DELTA` sin los dos aductos de pérdida de agua (A y B)

Ya reportado en la ronda 67 y sigue en pie. `delta = ADDUCT_DELTA.get(adduct, 1.007276*mode)` cae en
silencio a ±1,007276 para `[M-2H2O+H]+` y `[M-H2O-H]-`, y la masa neutra sale **+36,0211 Da** y
**+18,0106 Da** de más, así que el overlay ExtLib propone candidatas de fórmula equivocada para esa
molécula. Cero espectros en lo visible, pero el anfitrión sí lista los diez aductos.

```python
'[M-2H2O+H]+': -35.013853,   # 1.007276 - 2*18.010565
'[M-H2O-H]-':  -19.017841,   # -1.007276 - 18.010565
```

`_mt8_add()` en MT8 tiene el mismo hueco pero **falla seguro**: `eq.adduct.map(...)` deja NaN y el
filtro `np.isfinite(eq.nm)` descarta la fila, de modo que la molécula se salta en vez de recibir una
masa falsa. Ahí no hay nada que arreglar.

---

## P-6 · BAJO · los presupuestos de tiempo no son el problema (con una excepción)

El run visible consumió **2.820 s de un tope de 8,65 h**. El test oculto trae ~1.500 espectros
frente a los 1.213 visibles (+24 %) y aproximadamente el **mismo** número de moléculas (~400), así
que la proyección es ~3.500 s: un margen de casi diez veces. Las guardas de sesión por etapa
(8,0 h D-L1 · 8,4 h FR3-25 · 8,6 h P5 · 8,65 h APRIOR · 8,72 h NPX · 8,75 h UNIQ · 8,8 h E180X) y
los topes por etapa (1.800 · 5.400 · 2.400 · 1.500 · 1.800 · 1.200 · 900 · 600 s) solo se activarían
si el rerun fuera cinco veces más lento, y cuando se activan **degradan**: la etapa se salta o
restaura los bytes del padre y el envío sobrevive.

La única guarda de tiempo que no degrada sino que mata es la de las analogías, y ya está contada en
P-1 (`cell_33:71`, `ANALOG_MAX_HOURS = 6.5`).

---

## P-7 · NULO · internet y rutas fijas

- `iter17_cell.py`: **0** referencias a `pip install`, `urllib`, `requests.`, `http://`, `https://`.
- `enable_internet: false` y `competition_sources` correcto en los dos `kernel-metadata.json`.
- **0** rutas `/kaggle/input/<slug>` escritas a mano en las 33 celdas: todo se localiza con `rglob`
  o `_f3_find_assets`, así que un dataset que cambie de orden no rompe nada. `/kaggle/working` sí
  está escrito a mano en `cell_33` y `cell_41`, pero es la ruta real del kernel.
- `cell_02:45` (`assert V8 in (...)`) y `cell_03:113,124`, `cell_09:4-5`, `cell_12:6` son asserts
  sobre literales y sha256 de código: no dependen del test, no pueden fallar por datos nuevos.

---

## Orden de aplicación recomendado

1. **P-3** (celda final de reparación): una celda nueva, no toca nada existente, cubre lo peor de
   P-1 y P-2 de golpe. Si solo se hace una cosa, es esta.
2. **P-1** (celda 41): ocho líneas, elimina la causa más probable de un cero.
3. **P-2** (celdas 11, 13, 14): tres bloques iguales.
4. **P-4** y **P-5**: ganancia pequeña y acotada; solo si queda tiempo de rodaje antes del domingo.

Nada de esto cambia el orden de las candidatas, así que ninguno de los cuatro primeros parches puede
bajar el puntaje: solo evita perderlo entero.

---

## REENCUADRE (12-dic, 19:47 UTC) — respuesta de experimentos

Experimentos corrige el alcance: en esta competición Kaggle vuelve a ejecutar el notebook **una
vez, al enviar**, sobre el test oculto completo (público y privado juntos) y guarda esa salida.
59637501 y 59681180 ya corrieron completas y tienen puntaje, así que su puntaje privado sale de una
ejecución que ya terminó bien; marcarlas como finales **no las vuelve a ejecutar**.

Consecuencia: **P-1, P-2 y P-3 no afectan a A ni a B.** Valen solo para cualquier envío nuevo de
aquí al 14-dic. Y ahí siguen valiendo, porque un kernel que muere en la última celda no deja envío:
no gasta cupo (un error de sistema no cuenta), pero gasta las horas de rodaje, que es lo escaso a
dos días del cierre. Si no hay más envíos nuevos, los tres quedan cerrados sin acción.

Lo que conserva valor propio tal cual: P-6 (el margen de tiempo de diez veces, útil para decidir si
hay envío nuevo), P-7 (internet y rutas: nada que arreglar) y P-4/P-5 (solo si hay envío nuevo).
