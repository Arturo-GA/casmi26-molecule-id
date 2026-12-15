# Ronda 44 — ¿Desperdiciamos puestos de los 25? Medido: no
2026-12-12 · hilo de investigación · medición propia sobre artefactos existentes

## Pregunta

MRR@25 paga 1/puesto. El scorer oficial colapsa candidatos por **InChIKey14 tras
canonicalizar tautómeros y quitar estereoquímica**, y **no desala**. Entonces: si dos de
nuestros 25 candidatos colapsan al mismo InChIKey14, uno de los 25 puestos no vale nada, y
recuperarlo es ganancia gratuita, sin modelo ni cómputo. Lo mismo si hay sales (SMILES con
`.`, cuyo InChIKey14 difiere del de la molécula padre) o SMILES que RDKit no parsea.

Es la única pregunta que queda que se contesta sin tocar nada y cuyo resultado positivo
sería ganancia garantizada.

## Medición

Reproduje el procedimiento del scorer sobre las listas reales ya guardadas en el repo:
`rdMolStandardize.TautomerEnumerator().Canonicalize` → `RemoveStereochemistry` →
`MolToInchiKey(...)[:14]`, y conté colisiones **dentro** de cada lista.

| Archivo | Listas | Puestos | Colisiones | Sin parsear | Sales |
|---|---|---|---|---|---|
| `exp03/base531/ciead/results/submission_pre_strat.csv` | 200 | 5.000 | **0** | 0 | 0 |
| `exp03/base531/results/baseline_submission.csv` | 43 | 1.075 | **0** | 0 | 0 |

243 listas, 6.075 puestos, 5.781 SMILES distintos cacheados, **0 puestos desperdiciados**,
0 listas con duplicado, 0 SMILES no parseables, 0 sales. 158,6 s de CPU en total.

## Resultado: negativo, y la vía se cierra

El bloque «InChIKey-14 Dedup & Fill» del stack ya hace su trabajo. No hay puestos libres
que recuperar. No hay ganancia gratuita por ahí.

**Caveat de versión, explícito.** Mi RDKit local es **2026.09.3**; el scorer fija
**2026.03.3**. Para *esta* pregunta el desajuste es inofensivo en la dirección que importa:
un canonicalizador más nuevo colapsa igual o más tautómeros, así que si con 2026.09.3 hay
0 colisiones, con 2026.03.3 habrá 0 o menos — y menos de 0 no existe. El resultado es
robusto al desajuste. No lo sería si hubiera encontrado colisiones.

**Caveat de alcance.** Son las 243 listas del panel que están guardadas en el repo, no las
400 consultas del envío final, cuyos CSV con SMILES reales no están en este contenedor
(los de `kaggle_v1_outputs/` de 17 kB tienen 388 de 400 listas con un solo candidato: son
salidas parciales, no la cabeza de 0.532). Comprobarlo sobre el envío final es una
reejecución de 4 minutos de este mismo script y vale la pena hacerla antes del cierre.

## Lo que esta ronda deja abierto para la ronda 45

Si no hay puestos desperdiciados y la verdad, cuando está, suele estar arriba, entonces la
cola de la lista casi no paga. La pregunta que ordena las últimas 48 horas es **dónde está
la masa de MRR que todavía no cobramos**: el histograma del puesto de la verdad en las 522
listas del panel que la contienen. Si hay verdades en los puestos 11-25, subirlas vale
mucho por unidad de esfuerzo; si no hay casi ninguna, la cola es peso muerto y lo que queda
es el puesto 1 contra el 2, que es donde todos los experimentos de esta semana se han
estrellado. El número decide, y es una línea de código sobre datos que ya existen.
