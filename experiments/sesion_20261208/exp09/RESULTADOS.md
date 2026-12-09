# ICEBERG directo sobre el top 5 de ISDB

El acuerdo directo produjo **38 aciertos en 98 propuestas** en los 294 casos. El acuerdo global de Exp01 produjo **33 en 54**. Los dos métodos comparten 43 propuestas con la misma clave. El método directo aporta 10 aciertos exclusivos, todos de CIeaD, y pierde cinco aciertos exclusivos del método global. La precisión condicional baja de **61,1 % a 38,8 %**. Contra .531, en Rypar los dos métodos rescatan la misma molécula y producen el mismo delta de MRR@25. Faltan las listas auditadas de CIeaD y Myco para medir el balance total.

| Panel | Consultas | Protonadas utilizables | Listas puntuadas | Verdad en lista admitida | Aciertos / acuerdos directos | Aciertos / acuerdos globales |
|---|---:|---:|---:|---:|---:|---:|
| Rypar | 43 | 38 | 37 | 11 | 4 / 17 | 5 / 17 |
| CIeaD | 200 | 190 | 182 | 83 | 26 / 65 | 20 / 27 |
| MycoMSBase | 51 | 51 | 48 | 26 | 8 / 16 | 8 / 10 |
| Total | 294 | 279 | 267 | 120 | 38 / 98 | 33 / 54 |

Se completaron los tres perfiles de colisión para todos los 1.251 SMILES seleccionados por lote, repartidos en 156 Rypar, 863 CIeaD y 232 Myco. Entre las 279 consultas protonadas utilizables hubo siete sin candidato ISDB positivo y cinco con candidato único, excluidas del acuerdo. Ninguna desbordó el tope de 12 por empate. En tres de las 267 listas puntuadas el máximo ICE quedó empatado. Al excluir la etiqueta observada en el control de calidad de Rypar, los numeradores no cambiaron y el denominador del panel pasó de 43 a 42. Myco conserva la limitación del precursor nominal del depósito.

## Comparador con permutación

La permutación conserva las listas ISDB y las puntuaciones de ICE, pero rompe la asociación entre las puntuaciones y las identidades dentro de cada lista. Basta muestrear la posición reasignada del máximo para reproducir la decisión top1 del control. El nulo exacto esperaba **55,77 acuerdos y 10,58 aciertos** en las mismas listas. Se observaron **98 acuerdos y 38 aciertos**, con colas exactas de (1,64 · 10^{-9}) y (1,34 · 10^{-16}). Una realización de control con semilla 94219 dio 43 acuerdos y seis aciertos.

ISDB positiva obtuvo 53 aciertos entre 272 líderes únicos. ICE directo por sí solo obtuvo 61 aciertos entre 264 líderes únicos dentro de las listas admitidas. Frente a esas dos alternativas, exigir acuerdo aumenta la precisión condicional y reduce el número de aciertos emitidos. Restringir ICE a candidatos ya priorizados por ISDB eleva mecánicamente la probabilidad de coincidencia. El control mide cuánto supera la regla esa coincidencia mecánica. El resultado no equivale a reproducir el acuerdo global ni establece ventaja sobre .531. [Resultados por panel y control](RESULTADOS.json).

## Artefactos y despliegue

En Rypar, el acuerdo directo cambia cuatro listas y el global cambia tres. Ambos rescatan una identidad y desplazan cero. El delta MRR@25 es **+0,000930** con 43 consultas y **+0,000952** con 42 en la sensibilidad de control de calidad. [Puntuación de las listas auditadas](RESULTADOS.json).

El SHA-256 del diseño fijado antes de la inferencia es `acbd399dcad266468204ada8ecf16766425d32b5ce23f518309dbb9049a3f292`. Se verificaron de nuevo todas las huellas del diseño después de las tres ejecuciones. Las predicciones y los perfiles se guardaron antes de abrir las etiquetas para puntuar. [Protocolo](PROTOCOL.md), [diseño congelado](design_freeze.json), [Rypar](outputs/rypar/predictions_manifest.json), [CIeaD](outputs/ciead/predictions_manifest.json), [Myco](outputs/myco/predictions_manifest.json).

El notebook privado portable incorpora exactamente el código de inferencia ensayado, ISDB positiva y el paquete público de ICEBERG. Carece de dependencia del banco histórico de RunPod. El notebook verifica la huella del índice y el código de inferencia verifica los checkpoints. El adaptador conserva la lista si la clave ya estaba presente y solo modifica el último slot si la clave se añade. Pasaron las pruebas locales de empates completos, empates que desbordan el límite, deduplicación canónica y edición del último slot. La última celda compila y el notebook no se ejecutó en Kaggle. [Notebook](kernel/casmi26-0531-direct-ice-top5/casmi26-0531-direct-ice-top5.ipynb), [huellas del paquete](kaggle_build_receipt.json), [prueba local](smoke.py).

Para completar la evaluación contra .531, `python exp09/score.py` comprueba los recibos del parquet ciego, las predicciones y el CSV base antes de calcular rescates, desplazamientos de aciertos y delta MRR@25. Se puede repetir la puntuación sin GPU ni regenerar los perfiles.

Como comprobación exploratoria en Rypar se aplicó a ambas variantes la promoción del acuerdo a primer puesto. La versión directa ganó tres líderes y perdió dos. El MRR subió de 0,28246 a 0,30377, con intervalo de la diferencia de −0,04264 a +0,09690. El acuerdo global ganó tres líderes y perdió uno, y pasó a 0,31540. Ambos recuperaron la misma identidad fuera del top 25. Las reglas quedaron fijadas antes de recibir las listas finales de CIeaD y Myco. [Comparación pareada](outputs/rypar/promote_summary.json) · [Protocolo de promoción](PROTOCOL_rank1.md)
