# Ronda 143 — El contrato de la salida final, comprobado

**13-dic-2026.** Dos comprobaciones sobre `replay_ranked.csv` en los tres
paneles, con la canonicalización tautomérica del scorer.

## 1. Comprobación limpia

Sobre **7301 candidatas en 294 listas**:

| Comprobación | Resultado |
|---|---|
| SMILES que no parsean | **0** |
| Claves InChIKey14 duplicadas dentro de una lista | **0** |
| Listas con más de 25 candidatas | **0** |

No hay huecos desperdiciados por duplicado equivalente. Vía de riesgo cerrada
con cifra, no con suposición.

## 2. Comprobación con número: `skipped_few_peaks`

`fr3to25_audit.json` trae el contador de consultas que el reordenador FR 3-25
no puntúa por tener pocos picos:

| Panel | saltadas | de | % |
|---|---|---|---|
| CIeaD | 1 | 200 | 0,5 % |
| myco | 0 | 51 | 0 % |
| rypar | **5** | 43 | **11,6 %** |
| total | **6** | 294 | **2,0 %** |

Concuerda con `_F3_MIN_PEAKS = 3` en `cell_20.py`. Esas consultas salen por el
camino base, sin el reordenamiento de los puestos 3 a 25.

**Inferencia.** Si la tasa se mantiene en el oculto, serían ~8 de 400 moléculas
con una ruta más corta. No es un fallo y no se puede arreglar a estas horas. Lo
anoto porque acota dónde se concentran los errores de A y porque, si al cierre
aparece una diferencia entre público y privado, conviene saber que existe un
2 % de consultas con tratamiento distinto.

## 3. Corrección de mi propio libro mayor

FR 3-25 es, según su propio recibo, *"Stage 7b FR 3-25 fragment re-ranker,
ranks 1-2 locked"*: un **reordenador** de los puestos 3 a 25 con los puestos 1
y 2 bloqueados. Yo lo tenía anotado como capa de relleno. No rellena nada.

Las listas incompletas de CIeaD (4951 candidatas en 200 listas, es decir **49
huecos repartidos en 4 consultas**) no las llena ninguna capa. Tampoco vale la
pena: un hueco en el puesto 21 aporta como mucho 1/21/200 = **0,00024** de MRR
de panel aunque entrara la verdad. No es una línea de trabajo.

## 4. Otros contadores del recibo, para el registro

`moved_candidates`: 3453 (CIeaD), 942 (myco), 684 (rypar).
`rank3_changed`: 94, 24, 21. `feature_errors`: 0 en los tres.
Modelo: `fr_model.pt`, semilla 20261113, época 9, 767 942 parámetros, w 3,0,
keep 2, `status: applied` y `lock_checks: passed` en los tres paneles.
