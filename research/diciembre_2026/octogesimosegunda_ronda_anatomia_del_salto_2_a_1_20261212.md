# Ronda 82 — Anatomía del bloque «rango 2-3»: qué clase de error es

Fecha: 12-dic-2026. La ronda 81 mostró que el bloque mayor es el salto de rango 2-3 a 1 (64 de
294 consultas). Experimentos aportó que ahí fracasaron hoy todos los intentos: rasgos internos con
precisión < 0,5, intercambios con margen −0,013/−0,017, y empates exactos. Pregunta de esta ronda:
**¿contra qué compite la verdad en esas 64?**

## Dato (medición propia sobre las listas de la base 0,531)

Para cada una de las 64 consultas con la verdad en rango 2-3, comparé el candidato de rango 1 con
la verdad:

| Relación entre el rango 1 y la verdad | Casos | % |
|---|---|---|
| Misma fórmula molecular | **61 / 64** | 95 % |
| Mismo esqueleto de Murcko | 22 / 64 | 34 % |
| Tanimoto Morgan ≥ 0,7 | 9 / 64 | 14 % |

Tanimoto del rango 1 contra la verdad: mediana **0,433**, p25 0,203, p75 0,639, rango 0,066-0,842.

## Inferencia

1. **La fórmula no puede arreglar este bloque.** En el 95 % de los casos el candidato equivocado
   ya tiene la fórmula correcta. Un prior de fórmula mejor (F57, msbuddy) puede ayudar en otras
   partes, pero no aquí.
2. **No es un problema fino de isómeros.** En **42 de 64 (66 %)** el rango 1 tiene un esqueleto
   distinto del de la verdad, y la mediana de similitud estructural es 0,43. Son moléculas con la
   misma fórmula y arquitectura diferente, no variantes del mismo armazón.
3. **Por eso un prior de clase o de biosíntesis sí tiene dónde morder**, con denominador explícito:
   42 de 64. Eso vuelve más atractivo N66 (propagación en red, ya en cola) y abre la puerta a un
   prior de clase estructural, que es distinto del NP-likeness que ya está en el stack (NPX).
4. El argumento «los empates exactos muestran que el espectro no discrimina» vale para el subgrupo
   de empates, no para este bloque: aquí los dos candidatos son estructuralmente distintos y el
   espectro debería poder separarlos.

## Recurso que encaja justo con esto

**Zenodo 20042904** (v3, 5-may-2026, CC BY 4.0): «Harmonized GNPS + MassSpecGym MS/MS spectra with
NPClassifier and ChemOnt labels», **443 905 espectros**, 45 007 SMILES únicos, 17 098 616 picos,
un solo archivo de 190 MB. Etiquetas NPClassifier (7 vías, 75 superclases, 503 clases) y ChemOnt.
Fuentes: `ALL_GNPS.mgf` (389 560) y MassSpecGym (54 345). No menciona NIST. El propio registro
avisa de que las etiquetas son anotaciones computacionales, no verdad curada.

Es el material de entrenamiento para un predictor espectro → clase estructural, que es
exactamente el prior que el punto 3 pide, y es público y sin NIST.

## Caveats

- Receta de clave propia (RDKit 2026.09.3) frente a la del evaluador (2026.03.3).
- Listas de la base 0,531, no del par A+B.
- Que un prior «pueda morder» en 42 casos no dice que vaya a acertar en ninguno.

## Fuentes

- https://zenodo.org/records/20042904
- Ronda 81: investigacion/octogesimoprimera_ronda_donde_esta_el_margen_20261212.md

## Addenda (ronda 83) — corrijo el denominador del punto 3

Medí qué tan *gruesa* es la diferencia entre el rango 1 y la verdad en esas 64 consultas, con
propiedades del tipo que un predictor de clase puede acertar desde el espectro:

| Diferencia entre rango 1 y verdad | Casos de 64 |
|---|---|
| Esqueleto de Murcko distinto | 42 |
| **Alguna diferencia gruesa** (N, azúcar, anillos aromáticos, ±2 anillos, S, halógeno) | **10** |
| Número de anillos aromáticos distinto | 8 |
| ±2 anillos o más | 3 |
| Presencia de azúcar distinta | 2 |
| Presencia de N distinta | 1 |
| Presencia de S distinta | 1 |

Es decir: aunque 42 pares tengan esqueleto distinto, en **32 de esos 42 las dos moléculas coinciden
en todas las propiedades gruesas**. Un prior de clase a nivel de vía o superclase casi no tiene de
dónde agarrar: su techo aquí es del orden de **10 de 64**, no de 42. Retiro el denominador que
escribí en el punto 3.

Esto además coincide, desde otro lado, con lo que experimentos aportó: el prior de clase química
ya se probó esta semana (R53) y no pasó el salto de 2 a 1.

Lo que sí sobrevive de la ronda 82 es el punto 1, que es el que cambia prioridades: en el 95 % de
este bloque la cabeza equivocada ya tiene la fórmula correcta, así que F57 solo puede morder donde
la cabeza tiene otra fórmula.
