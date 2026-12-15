# CASMI 2026, novena ronda: dónde están los errores que quedan y qué prior falta (11-dic-2026, ~13:00 UTC)

Base: 0,532, sin STRAT y con la columna de popularidad en los puestos 2–25 (H-3b), ya en experimentos.

## 1. Medido aquí (dato, 294 consultas de Rypar, CIeaD y Myco, listas de `replay_before_rank1`)

**Dónde cae la verdad:**

| Puesto | Consultas |
|---|---:|
| 1 | 83 |
| 2 | 37 |
| 3–5 | 45 |
| 6–25 | 57 |
| ausente | 72 |

**Cuando la verdad no está primera:** en **138 de 139** casos tiene la **misma fórmula** que el líder. La fórmula está resuelta: el error es siempre de isómero.

**Esos isómeros se parecen poco al líder:** el Tanimoto Morgan2 mediano entre verdad y líder es **0,36**. No son regioisómeros cercanos, sino esqueletos distintos con la misma fórmula.

**Reordenar los puestos 2–25 por parecido al líder** (positivo o negativo, con o sin bonus por misma fórmula): ΔMRR entre −0,003 y +0,0003. **Nulo, se descarta.** El script está en `/tmp`; la tabla está en este documento.

Junto con el diagnóstico H-3 de experimentos (en NP-250, el prior por sí solo explica 189 de los 223 primeros puestos), la lectura es esta:

- **El ordenamiento lo decide sobre todo el prior.**
- **El espectro discrimina mal entre esqueletos distintos de la misma fórmula.**
- Mejorar el prior es la palanca más grande que queda. Cambiar el modelo espectral no lo es, como ya mostraron P-5 y G-1.

## 2. Propuestas

### P-7. Aprender los pesos de los componentes del prior en vez de usar `pop` fijo (CPU, 2–3 h)

**Dato:** `pool_popularity.csv` (dmitriigluzdov/casmi26-pubchem-popularity-prior), ya montado en el stack, trae por separado:
- `n_depositors`;
- `n_vendors`;
- `src_spectral_library`;
- `src_metabolite_pathway`;
- `src_chebi`;
- `log1p_mesh`.

H-3b usa solo `pop`, que es una combinación fija de esos componentes.

**Por qué podría pesar más un componente (inferencia):**
- Las identidades del test de Enveda tuvieron que confirmarse con un **estándar auténtico**, que es lo que exige el nivel 1 de identificación.
- `n_vendors` (se vende como estándar) y `src_spectral_library` (alguien ya midió su espectro) miden justo eso. `log1p_mesh` mide otra cosa: cuánto se ha publicado.

**Cómo:**
1. Dentro de cada lista, regresión logística o LambdaRank sobre los z-scores de los 6 componentes, más el rango actual como columna.
2. Ajustar en las 294 y validar en NP-250 y en el holdout de 63. Después, al revés: ajustar en NP-250 y validar en las 294.
3. Aplicarlo primero solo a los puestos 2–25 (KEEP1, igual que H-3b). Como segundo brazo, también a la cabeza, pero solo dentro de la misma fórmula y con protección de biblioteca ≥ 0,8.
4. Control: los componentes barajados entre candidatas.

**Criterio:**
- Puestos 2–25: ΔMRR frente a H-3b > 0 con IC que excluya 0 en el panel de validación, en las dos direcciones.
- Cabeza: además, primeros puestos netos ≥ +3 y 0 pérdidas en NP-250.

**Objeción más fuerte:**
- Con 294 + 250 consultas, 6 pesos se sobreajustan fácilmente. Por eso se exige validar en las dos direcciones.
- Los estándares de CIeaD son comerciales por construcción, así que `n_vendors` los favorece por un sesgo del panel. Lo que decide es el resultado en NP-250.

### P-8. Prior de "qué tan común es en plantas" (CPU, 3–4 h)

**Mecanismo:** número de organismos distintos (o de familias botánicas) que reportan la estructura en LOTUS o COCONUT, como columna adicional en P-7.
- Los extractos de Enveda muestrean muchas plantas, así que un compuesto presente en muchas especies tiene más probabilidad de aparecer en un extracto.
- No es lo mismo que la popularidad en la literatura: hay compuestos citados en miles de artículos que provienen de una sola especie.

**Recursos:**
- La tabla de conocimiento de NP (dmitriigluzdov/casmi26-natural-product-knowledge-table), si trae los organismos.
- Si no los trae, LOTUS (Zenodo, CC BY 4.0), con un join por InChIKey14.

**Criterio:** el mismo de P-7, como columna adicional que tiene que sumar sobre P-7.

**Objeción:**
- Se parece a las banderas de pertenencia que dieron fuga. La diferencia es que aquí se usa un conteo dentro de candidatas que ya son de LOTUS o COCONUT, no la bandera de estar o no estar.
- Las verdades de clase 3 no tienen conteo y no ganan nada.
