# Transferencia a productos naturales ausentes de las bibliotecas de referencia

## Ganancia marginal frente a la base en Rypar

El acuerdo de primer puesto entre ISDB e ICEBERG recuperó **angustone B**, una de las 21 identidades omitidas en las 43 listas finales. Su rango inicial en el primer motor era 12. La inserción en la cola aportó un nuevo acierto en el puesto 25, sin pérdidas, al cambiar tres listas. Situar el nuevo candidato en el puesto cinco también conservó los ocho líderes correctos. [Comparación por consulta](../exp03/results/rypar_0531/simulators/paired_ranks.csv) · [Orden inicial verificado](../exp03/base531/results/engine1_initial_provenance.json)

La regla histórica que promueve cualquier acuerdo al primer puesto cambió 12 listas. Tres líderes pasaron a ser correctos y diplacol descendió del primero al segundo. El MRR@25 pasó de 0,28246 a 0,31540, con diferencia de +0,03295 e intervalo bootstrap del 95 % de −0,02519 a +0,10271. En las 42 etiquetas de mayor confianza se mantuvieron los tres líderes ganados y uno perdido. Se requiere replicación porque en el antecedente sintético R10 se desbancaron diez líderes correctos. [Promoción a primero](../exp03/results/rypar_0531/simulators/agreement_to_first.json) · [Sensibilidad](../exp03/results/rypar_0531/simulators/agreement_to_first_sensitivity.json)

El control de R10 estaba dominado por compuestos sintéticos. Repetimos los dos buscadores congelados del primer experimento sobre los paneles de Rypar y CIeaD del experimento 3. Las condiciones de masa, espectro, agregación y confianza son las del [protocolo original](protocol.md). Los buscadores reciben solo espectros e identificadores anónimos. La tabla con todas las estructuras de cada ventana permite distinguir ausencia del catálogo, mala puntuación espectral y recuperación redundante con la base 0,531.

Mediremos top 1 y top 25 de cada biblioteca, captura teórica en la ventana y el top 25 de la referencia fuerte. Tres reglas producen una sola candidata por consulta cuando se cumple la condición previa: acuerdo de los primeros de ISDB e ICEBERG, ISDB con margen, o ICEBERG con margen. El margen mínimo es 0,10 y el coseno mínimo 0,70 frente a al menos otra conectividad con puntaje positivo. Para cada regla evaluaremos añadir la candidata ausente al final de la lista de la base; como diagnóstico secundario, insertarla en posición cinco. Si ya figura en la lista se conserva su rango. Los umbrales y el alcance quedaron fijados antes de abrir las predicciones de estos paneles. Los experimentos con agregados y simuladores usados en validación se revisarán según la procedencia de sus pesos antes de considerar un envío.

### Prueba exploratoria contra la base fuerte

Los primeros conteos de los simuladores por separado dieron cobertura top 25 de 141/200 con ICEBERG y 132/200 con ISDB en CIeaD. El margen absoluto anterior se activa en cero consultas. Antes de conocer las posiciones de ninguna de las dos bases fuertes, se fija una alternativa con las reglas de fusión recíproca del protocolo inicial. En cada consulta se conservan las candidatas que los dos simuladores sitúan entre sus cinco mejores con puntuación positiva. Se ordenan por la suma de 1/(10+rango) de las dos fuentes. Solo se ofrecen los tres primeros puestos y los empates completos que quepan. Se evaluará el mismo coste de inserción al final o en posición cinco que para el brazo de conjugados. Este diseño estudia una hipótesis sugerida por la cobertura aislada de estos paneles. Su contraste frente a la base aún pendiente y su carácter exploratorio deben conservarse al informar resultados.

## Resultados sin la base

| Medida | Rypar, 43 aislados | CIeaD, 200 estándares |
|---|---:|---:|
| ICEBERG, estructura en la ventana de masa | 22 | 171 |
| ICEBERG, top 1 / top 25 | 9 / 20 | 51 / 141 |
| ISDB, estructura en la ventana de masa | 20 | 154 |
| ISDB, top 1 / top 25 | 5 / 18 | 42 / 132 |
| Aciertos cuando los dos primeros coinciden | 5 de 17 consultas | 20 de 27 consultas |
| Aciertos entre las propuestas con presencia top 5 en ambos | 8 de 35 consultas | 60 de 129 consultas |

El número de candidatas en la última fila fue 73 en Rypar y 251 en CIeaD. Al permutar las candidatas dentro de su ventana, el MRR esperado de ICEBERG cae de 0,269 a 0,025 en Rypar y de 0,373 a 0,085 en CIeaD. Para ISDB cae de 0,177 a 0,056 y de 0,318 a 0,147, respectivamente. En la versión empaquetada se reprodujeron exactamente las 17 propuestas de acuerdo en Rypar y las 251 propuestas del brazo top 5 en CIeaD. La compra dirigida de los estándares CIeaD aporta un precursor casi exacto. El distinto rendimiento en los aislados hace especialmente importante comprobar las pérdidas en la base. [Resultados detallados](results/novel/coverage.json) · [ISDB v5](https://doi.org/10.5281/zenodo.14887271)

También se aplicará tal como se fijó el 7 de diciembre la regla primaria inicial `agree_at_1`, con recuento de líderes correctos ganados y perdidos. En el panel histórico R10 esa promoción desbancó diez líderes correctos. En los nuevos paneles se distinguirán las mejoras de rango dentro del top 25 de la entrada de una identidad ausente. El costo de quitar el primer puesto a un acierto es central para decidir una transferencia. [Antecedente de R10](RESULTADOS.md)

### Confirmación prospectiva en otra colección

Se aplicarán las reglas ya congeladas a todos los estándares fúngicos MycoMSBase que pasen los controles de procedencia, conectividad, ausencia del entrenamiento y bibliotecas, y calidad de MS² del curador. Antes de disponer de sus puntuaciones se fijan los mismos bancos, tolerancias y reglas. Se medirá el acuerdo de los primeros puestos y la intersección top 5. Para ambos se contarán candidatas exactas, consultas activadas, rescates y pérdidas de top 25, con inserción al final y en posición cinco. Para el acuerdo también se informará la promoción original a primera y su coste en líderes correctos. El proceso de inferencia recibe un parquet sin estructuras y guarda las huellas de las propuestas antes de consultar las respuestas. La fuente es un laboratorio, con medición timsTOF positiva y precursores depositados muy próximos a la masa teórica. La previsión y sus límites quedan sujetos al censo final del panel.

Las predicciones de las 51 identidades quedaron congeladas antes de consultar las etiquetas. El acuerdo a primer puesto acertó 8 de 10 veces que se activó. La regla de presencia entre los cinco mejores de ambos canales generó 66 propuestas para 32 consultas y acertó en 19. Como buscadores individuales, ICEBERG situó 13 identidades primeras y 35 en top 25, e ISDB 10 y 37. Una auditoría de los tres paneles confirmó que ninguno de los 54 acuerdos del primer puesto dependía de resolver un empate numérico. [Huella de predicciones](results/novel/myco_blind_freeze.json) · [Puntuación](results/novel/myco_coverage.json) · [Auditoría de empates](competition_candidate/agreement_tie_audit.json)
