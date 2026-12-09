# Intercambio de acilos en productos naturales

El intercambio de un acilo observado construyó **siete identidades exactas en los 40 estándares MFSA** que faltaban en la fuente fija, en el train oficial y en las referencias auditadas de Exp29. Tres sobrevivieron a los dos iones diagnósticos y el control de espectro donado conservó una identidad distinta. El mejor grupo espectral contiene al menos 16 conectividades. El ensayo acredita generación de estructuras en esa familia, con ambigüedad considerable para seleccionar una sola. [Resultados exactos](results.json) · [Rangos oficiales y auditoría de procedencia](ranks_exact.json)

| Panel | Consultas | Consultas con parejas por masa | Exceso del límite | Exactas por masa | Exactas con fragmentos | Exactas con donante | Nuevas respecto al top 25 de 0,531 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rypar, retrospectivo | 43 | 40 | 3 | 0 | 0 | 0 | 0 |
| CIeaD | 200 | 129 | 4 | 1 | 0 | 0 | 0 |
| Myco | 51 | 47 | 2 | 0 | 0 | 0 | 0 |
| MFSA | 40 | 28 | 12 | 7 | 3 | 1 | Sin replay completo |

La identidad de CIeaD fue Euphorbia factor L7a, que ya ocupa el primer puesto de 0,531. La política de una plaza conservó el MRR de 0,531 en los tres paneles con replay para el brazo espectral y sus comparadores. La combinación de dos iones produjo listas no vacías en 10/42/11/21 consultas de Rypar/CIeaD/Myco/MFSA y el control donante obtuvo 14/31/12/20. [Manifiesto ciego](freeze.json) · [Efectos sobre 0,531](results.json)

| Estándar MFSA | Código | Evidencia que incluye la verdad | Empate oficial |
| --- | --- | --- | --- |
| daphneodorin G | DA25 | Espectro de la consulta | 1–16 |
| daphneodorin D | DA24 | Espectro de la consulta | 17–88 |
| daphneodorin F | DA28 | Espectro de la consulta | 1–100 |
| daphneodorin E | DA23 | Espectro donante | 25–39 |

Los otros tres aciertos de masa en MFSA son DA21 y los acutilobins C y D. Los siete pertenecen al dominio de alcoholes policíclicos. Ninguno de los 40 estándares coincide con los tres compuestos de la prueba previa de MINE o Exp18, por lo que ese antecedente carece de cobertura comparativa en este panel. En MFSA faltaban 24 identidades de la fuente. De las 21 con un éster del dominio, 14 carecían del resto exacto en el inventario y siete tenían ambas piezas. La comprobación post hoc quitó el límite de 5.000 para contar verdades bajo la misma masa y química y no añadió ninguna. [Diagnóstico de piezas y techo sin truncar](representability.json)

La coincidencia de acilio o ácido y pérdida complementaria respalda el tipo de acilo. Varias conectividades comparten esos dos iones. Una prueba de ranking del resto necesitaría fragmentos que lo discriminen de las otras estructuras del grupo, usando vistas de una cohorte independiente de esta serie. La literatura describe escisión de ésteres de daphnanes y depsidos y permite justificar la compuerta aplicada. [Daphnanes](https://doi.org/10.3390/plants14172616) · [Depsidos](https://doi.org/10.1038/s41597-019-0305-1)

## Reproducción

```text
python -B exp38/census.py
python -B exp38/evaluate.py
python -B exp38/audit_representability.py
python -B exp38/rank_exact.py
```
