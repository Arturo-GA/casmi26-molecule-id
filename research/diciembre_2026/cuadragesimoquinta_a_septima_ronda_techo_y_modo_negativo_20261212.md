# Rondas 45-47 — Dónde está el techo, y el índice de aducto que puede falsear COV
2026-12-12 · hilo de investigación

## R45 — El mapa del techo (cifras del hilo de experimentos, replay de 607 listas)

| Dónde está la verdad | Listas | Lo que valdría ganarlas todas | Valor por consulta |
|---|---|---|---|
| Puesto 1 (ya cobrado) | 335 | — | — |
| Puesto 2 | 69 | +0,057 | 0,00083 |
| Puestos 3-5 | 59 | +0,071 | 0,00120 |
| Puestos 6-25 | 59 | +0,087 | 0,00147 |
| Fuera de la lista | 85 | +0,140 | 0,00165 |
| **Total** | **607** | **+0,355** | |

Suma 335+69+59+59+85 = 607, cuadra. En las 357 limpias hay 54 en el puesto 2 (+0,0756).

Lectura: **el bloque de fuera de lista es a la vez el más grande y el de mayor valor por
consulta recuperada** — el doble que una del puesto 2. Es donde está la masa de MRR que no
cobramos. Y es justo el bloque que las rondas 43 (bancos, generación de novo) tocaban.

## R46 — La pregunta que decide si el techo real son +0,355 o +0,215

De esas 85 verdades fuera de lista, ¿cuántas están **en el pool recuperado pero por debajo
del puesto 25**, y cuántas **no están en el pool en absoluto**?

La distinción cambia todo. R35 midió mediana de 179 candidatos por consulta y R37 mediana
de 70 identidades métricas en el pool ampliado: hay entre 45 y 155 candidatos por consulta
que el pool contiene y el envío de 25 no muestra.

- Si una parte apreciable de las 85 está ahí abajo, el problema **no es cobertura, es
  orden**: el candidato ya existe y ninguna de las vías cerradas hoy hacía falta.
- Si están todas ausentes del pool, es cobertura pura, R43 la cierra del todo y queda
  documentado como techo estructural, no como idea pendiente.

Es Recall@25 contra Recall@pool sobre el panel. R35 dio Recall25 84,0 % y R36 lo subió a
92,2 % en development, así que la brecha está medida en otro sitio; aquí vale
85/607 = 14,0 %. Pedido al hilo de experimentos; reparto solicitado en tres cubos (pool por
debajo del 25 / VT por debajo del 25 / ausente).

## R47 — Modo negativo: el índice de aducto depende de la versión de los pesos

El hilo de experimentos está midiendo en Kaggle la cobertura del simulador en modo
negativo (COV), sobre 46 moléculas limpias. Los pesos de ICEBERG 2.1 y GLACIER que el
stack ya trae **sí** indexan `[M-H]-`, `[M+Cl]-` y `[M+CHO2]-`; el hueco es que el
envoltorio sólo les pide dos aductos. Por eso no hace falta buscar otro simulador, y esa
línea queda descartada aquí.

Pero hay un modo de fallo silencioso que puede falsear la medición. Dato textual de
`src/ms_pred/common/chem_utils.py` de `samgoldman97/ms-pred` (ramas `main` y `master`,
idénticas, líneas 187-216):

```
ICEBERG 2.0:  [M-H]- 7,  [M+Cl]- 8,  [M-H2O-H]- 9,  [M-H-CO2]- 10
ICEBERG 2.1:  [M+H-H3N]+ 7,  [M+H-CH2O2]+ 8,  [M+CHO2]- 9,
              [M-H]- 10,  [M+Cl]- 11,  [M-H2O-H]- 12,  [M-H-CO2]- 13
```

El propio archivo lo marca: *«uncomment the following if you need compatibility with the
ICEBERG 2.0 weights»*.

**Consecuencia**: pedir `[M-H]-` con el mapa de 2.0 (índice 7) sobre pesos 2.1 simula
`[M+H-H3N]+`, que es **modo positivo**. Sin excepción y sin aviso, con picos plausibles
del ion equivocado. COV mediría entonces un bug, y un resultado negativo cerraría el modo
negativo por una razón falsa.

Dos trampas más:
1. `[M+CH2O2-H]-`, el 2,6 % de los espectros del test visible, **no es clave en ninguna de
   las dos versiones**. La canónica es `[M+CHO2]-` = 9 en 2.1. Hace falta el alias. (Es el
   mismo hallazgo de las rondas 33 y 41, ahora con el índice.)
2. `[M+H-CH2O2]+` = 8 es un aducto **positivo** cuya cadena se parece al formiato negativo.
   Un match de cadena por «CH2O2» agarra el índice 8 y simula positivo.

**Guarda de una línea**, independiente de la versión de pesos que traiga el stack:

```python
assert onehot_pos2ion[idx].endswith('-'), (idx, onehot_pos2ion[idx])
```

para cada índice que se le pase al modelo en modo negativo. Y para identificar la versión:
`max(ion2onehot_pos.values())` es **13** en 2.1 y **10** en 2.0.

Entregado al hilo de experimentos como aviso urgente, antes de que lean el resultado de
COV, porque el fallo no levanta error.
