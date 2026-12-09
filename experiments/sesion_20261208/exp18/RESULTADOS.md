# Catálogo fijo de series de productos naturales

El catálogo fijo añadió una conectividad ausente de los catálogos y listas auditados, **paucatalinone C**, y volvió a generar **paucatalinone I**, que Exp16 ya había obtenido de análogos del lote. Ambas faltaban en el top 25 de Rypar, en PubChem actual, en los dos simuladores y en el nivel virtual de la base. Paucatalinone C reunió dos tríos de apoyo y empató en los puestos 31–69. Paucatalinone I reunió seis y empató en los puestos 2–3. La regla de insertar únicamente un ganador por número de tríos obtuvo **cero rescates y cero pérdidas** en Rypar, CIeaD y Myco. [Rypar](rypar/scores.json) · [Detalle por identidad](rypar/exact.csv) · [Trazabilidad Rypar](../research_wide/rypar/final_misses.csv)

| Panel | Consultas | Propuestas | Mediana por consulta | Aciertos exactos | Aciertos fuera de ambos simuladores | Aciertos de Exp16 |
|---|---:|---:|---:|---:|---:|---:|
| Rypar | 43 | 5.073 | 85 | 4 | 3 de 19 | 2 |
| CIeaD | 200 | 15.300 | 31 | 9 | 1 de 20 | 0 |
| Myco | 51 | 3.223 | 27 | 0 | 0 de 2 | 0 |
| MFSA | 3 | 67 | 27 | 0 | Sin comparación | Sin comparación |

Exp16 proponía 148, 250 y 3 combinaciones en Rypar, CIeaD y Myco. El catálogo fijo ensancha esas listas, y en CIeaD encuentra eupalinolide O y kakuol entre las 39 omisiones del ranking. Ambas están en PubChem congelado. Kakuol aparece en el pool principal y en ICEBERG. Eupalinolide O figura segunda en el canal de PubChem reordenado, entra en el puesto 8 de prefusión y cae al puesto 36. La tercera identidad Rypar fuera de ambos simuladores, 3′-O-methyl-5′-hydroxydiplacol, ya estaba en el puesto 3 del ranking. [CIeaD](ciead/scores.json) · [Detalle CIeaD](ciead/exact.csv) · [Base 0,531](../research_wide/COBERTURA_0531.md) · [Exp16](../exp16/RESULTADOS.md)

La regla de una plaza modificó 21 listas de Rypar, 103 de CIeaD y 32 de Myco, con ΔMRR 0 en cada panel. En Myco el cruce exacto dio 0/51 y la base conservó sus 39 aciertos entre las 25 propuestas y 11 primeros puestos. En MFSA los tres aislados de una misma familia recibieron 36, 27 y 4 alternativas. El resultado sigue en cero al restringir a los dos con RMN primaria documentada. En esos mismos aislados, MINE obtuvo 2/3 con cientos de alternativas por compuesto y HExpMetDB 0/3. [Myco](myco/scores.json) · [MFSA](mfsa/scores.json) · [Catálogos de redes](../research_wide/CATALOGOS_DE_REDES.md)

El índice verificó 290 particiones, 147.289 estructuras admisibles y 20.933.422 colocaciones de dos sitios. El primer intento de recuperación se interrumpió al comprobar el balance de masa de una estructura ensamblada. La recuperación final descartó tres ensamblajes inválidos de forma local y comprobó la masa exacta antes de retener candidatos, con las mismas semillas, cortes y criterios ciegos. La repetición de MFSA produjo el mismo parquet. [Certificado del índice](index/complete.json) · [Regla de recuperación](retrieve.py) · [Recibo de recuperación](ciead/freeze.json)

Recalculé las claves de las etiquetas y las **23.663 propuestas** con RDKit 2026.03.3, sin estereoquímica y con tautómero canónico previo al primer bloque del InChIKey. Las salidas conservan pares únicos por consulta y conectividad, con respaldo de al menos un trío y fuera de la fuente fija. La mayor desviación entre la masa exacta calculada y el mejor aducto observado fue **9,845 ppm**. [Auditoría de calidad](quality_audit.json) · [Código](audit.py)

| Panel | Identidades distintas de Exp18 | Pares presentes en Exp12 | En Exp16 | En algún simulador | En el pool principal | En la ventana de PubChem congelado |
|---|---:|---:|---:|---:|---:|---:|
| Rypar | 3.253 | 20 | 101 | 132 | 152 | 311 |
| CIeaD | 14.490 | 50 | 134 | 704 | 820 | 2.951 |
| Myco | 3.223 | 5 | 1 | 102 | 103 | 242 |
| MFSA | 67 | Sin comparación | Sin comparación | Sin comparación | 5 | 7 |

Las coincidencias con experimentos y simuladores se cuentan por consulta. El pool principal y PubChem conservan claves directas de sus archivos, de modo que sus columnas son mínimos confirmados con clave directa o clave oficial y, para PubChem, masa compatible. Paucatalinone C tampoco figura en el censo que prueba equivalentes por métrica en los catálogos examinados. Los cientos de opciones por consulta en la cola de la distribución explican por qué el aumento de cobertura requiere otra señal de selección para convertirse en un rescate. [Censo completo de Rypar](../research_wide/rypar/coverage_trace.csv) · [Cruces por panel](quality_audit.json)
