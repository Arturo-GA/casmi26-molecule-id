# Exp28. Confirmación entre polaridades

El consenso cruzado recuperó una identidad de CIeaD ausente del top 25 de `.531`. El control que recibió la vista negativa de otra consulta recuperó una identidad distinta con el mismo ΔMRR de +0,000200. La política preexistente de Exp23 ya recuperaba las dos identidades. El margen incremental observado fue cero en los tres paneles y el resultado deja cerrado este brazo. [Datos](coverage.json) · [Control anterior](../exp23/ciead_pairs.csv)

## Cobertura y antecedente

Exp17 ya exigió acuerdo estricto entre ISDB positivo, ISDB negativo e ISDB agregado. Hizo 1 adición en Rypar y 16 en CIeaD, con cero rescates o pérdidas. Exp28 censó el ranking completo por cada vista y congeló un brazo distinto. El candidato debía estar en los cinco primeros de ICE positivo, ISDB negativo e ISDB agregado. Esta última lista reutiliza las dos polaridades. La regla ocupó la última plaza y se abstuvo ante empate. El control sustituyó solo el espectro negativo por el de la siguiente consulta de masa próxima, desplazado por la diferencia de masa. [Protocolo](PROTOCOL.md) · [Exp17](../exp17/clean_rescue/RESULTADOS.md)

| Panel | Ambas vistas | Omisiones de `.531` con ambas vistas / total de omisiones | Verdad con puntuación ISDB positiva en ambas listas | Verdad en top 25 de ambas listas ISDB | Verdad en top 5 de ambas listas ISDB | Verdad en las tres listas del brazo top 25 / top 5 |
|---|---:|---:|---:|---:|---:|---:|
| Rypar | 37/43 | 17/21 | 2/17 | 2/17 | 0/17 | 2/17 · 0/17 |
| CIeaD | 112/200 | 19/39 | 13/19 | 4/19 | 0/19 | 4/19 · 1/19 |
| Myco | 0/51 | 0/12 | — | — | — | — |
| Enveda público | 98/250 | Sin replay `.531` | 55/98 | 48/98 | 30/98 | 0/98 · 0/98 |

Las últimas cuatro columnas se refieren a omisiones con ambas vistas en los tres paneles, y a las 98 identidades con ambas vistas en Enveda. En Rypar y CIeaD el ISDB agregado alcanza 4/21 y 13/39 omisiones totales dentro de su top 25, frente a 2/21 y 4/39 al pedir presencia en ambos top 25 de polaridad. El filtro sacrifica alcance. El censo usa la clave CASMI con RDKit 2026.03.3, incluyendo los empates completos en el cómputo del rango. [Censo](coverage.json) · [ISDB agregado](../exp17/clean_rescue/RESULTADOS.md)

## Prueba ciega y referencias experimentales

| Regla | Rypar. Cambios / rescates / pérdidas | CIeaD. Cambios / rescates / pérdidas | Myco. Cambios / rescates / pérdidas |
|---|---:|---:|---:|
| ICE positivo e ISDB negativo, con ISDB agregado | 3 / 0 / 0 | 10 / 1 / 0 | 0 / 0 / 0 |
| Espectro negativo de otra consulta | 1 / 0 / 0 | 2 / 1 / 0 | 0 / 0 / 0 |

En CIeaD, el brazo cruzado recuperó Aspidin BB en el puesto 25 y el control recuperó Acevaltrate en el 25. Exp23 ya los dejaba en los puestos 25 y 24, respectivamente. Ambos rescates del piloto ofrecen la misma ganancia sobre `.531`. [Propuestas Rypar](rypar_blind.json) · [CIeaD](ciead_blind.json) · [Myco](myco_blind.json) · [Métrica oficial](official.json) · [Exp23](../exp23/ciead_pairs.csv)

En Enveda, 94 de las 98 identidades con ambas vistas tienen esos mismos aductos en otras bibliotecas del entrenamiento oficial. La procedencia individual y la independencia de esas adquisiciones siguen por verificar. La búsqueda del brazo cruzado acertó 0 de 45 propuestas y el control acertó 0 de 28. Este conjunto público ya está expuesto en train y el ICE histórico perdió las 98 verdades en su top 25. La recuperación de ISDB en Enveda mide cobertura pública, con alcance limitado para extrapolar el rescate en el test oculto. [Propuestas Enveda](enveda_blind.json) · [Transferencia de dominio](../research_wide/PUENTE_ENVEDA.md)

El diagnóstico retrospectivo de las referencias MoNA y FragHub ya censadas solo encontró una omisión de `.531` entre las tres identidades CIeaD con acceso compatible. La referencia protonada de Deoxyshikonin tiene error de −3,73 ppm, coseno 0,066 y cuatro picos alineados. Falla los umbrales previos de coseno ≥0,80 y seis picos. Solo Colutehydroquinone, presente en `.531`, pasa esos umbrales en positivo. Su referencia negativa supera la tolerancia de precursor de 10 ppm. El censo de tres identidades carece de confirmación independiente de adquisición. [Diagnóstico](experimental_known.json) · [Censo experimental](../exp06/RESULTADOS.md)

## Comparación de rendimiento

La política preexistente Exp23 de ICE positivo y recuperación al final de la lista, aplicable con una sola polaridad, obtuvo mejoras oficiales de MRR de +0,03295 en Rypar, +0,01102 en CIeaD y +0,01037 en Myco. Recuperó cuatro identidades en total, sin perder ninguna del top 25. Los intervalos pareados por panel incluyen cero. El rescate acumulado en los paneles es mayor que el del consenso entre polaridades. [Rypar](../exp23/rypar_official.json) · [CIeaD](../exp23/ciead_official.json) · [Myco](../exp23/myco_official.json)
