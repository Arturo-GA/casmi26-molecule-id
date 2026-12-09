# Exp43. Adaptador DreaMS sobre replays `.531`

La regla publicada recuperó **Griffonilide en CIeaD y Cohaerin A en Myco**, ambas ausentes del top 25 de Exp19. El donante recuperó tres identidades distintas en Myco. La regla real redujo el MRR en los tres paneles. La variante prospectiva con acuerdo ISDB obtuvo cero rescates y tampoco mejoró el MRR en ningún panel. [Métrica oficial](results.json)

## Comparación pareada

| Panel | Política | Cambios | Rescates / pérdidas top 25 | Líderes ganados / perdidos | ΔMRR frente a `.531` |
|---|---|---:|---:|---:|---:|
| Rypar | Publicada real | 42 | 0 / 1 | 1 / 2 | −0,032140 |
| Rypar | Publicada donante | 42 | 0 / 1 | 1 / 2 | −0,024130 |
| Rypar | Acuerdo ISDB real / donante | 0 / 0 | 0 / 0 en ambos | 0 / 0 en ambos | 0 / 0 |
| CIeaD | Publicada real | 193 | 1 / 0 | 3 / 29 | −0,092938 |
| CIeaD | Publicada donante | 193 | 0 / 0 | 8 / 25 | −0,068868 |
| CIeaD | Acuerdo ISDB real | 6 | 0 / 0 | 1 / 1 | −0,000333 |
| CIeaD | Acuerdo ISDB donante | 5 | 0 / 0 | 1 / 4 | −0,007500 |
| Myco | Publicada real | 50 | 1 / 1 | 1 / 5 | −0,075136 |
| Myco | Publicada donante | 50 | 3 / 2 | 1 / 7 | −0,098310 |
| Myco | Acuerdo ISDB real | 2 | 0 / 0 | 0 / 0 | −0,003268 |
| Myco | Acuerdo ISDB donante | 0 | 0 / 0 | 0 / 0 | 0 |

Griffonilide llegó al puesto 24 y Cohaerin A al 15. El donante de Myco añadió Cohaerin B, un isocromenón y Aspyrone en los puestos 9, 14 y 23. Los cinco casos estaban ausentes de Exp19. El acuerdo real DreaMS–ISDB coincidió en 13 consultas CIeaD y 5 Myco. El único primer puesto verdadero nuevo frente a `.531` fue Officinaruminane B en CIeaD, que Exp19 ya ascendía al puesto uno. [Rypar pareado](rypar_paired.csv) · [CIeaD pareado](ciead_paired.csv) · [Myco pareado](myco_paired.csv)

En la comprobación descriptiva de donantes a ≤10 Da, la política publicada siguió reduciendo el MRR en los tres subconjuntos. Para las 34 Rypar el cambio fue −0,03272 real y −0,03485 donante. Para 186 CIeaD, −0,09937 y −0,07595. Para 32 Myco, −0,11230 y −0,13236. El coste del reordenamiento tampoco se limita a parejas de masa muy separada. [Resultados pareados](results.json)

## Ventana sola en el puesto 25

La ablación retrospectiva conservó el orden de Exp19, examinó la primera candidata nueva en un top cinco DreaMS con empates completos y exigió fórmula del líder de Exp19 más respaldo en el top cinco de ISDB o ICEBERG. Insertó una sola estructura en el puesto 25. Para Rypar hubo 1 cambio real, 0 de donante y 0 de masa sola. Para CIeaD hubo 24, 19 y 2. Para Myco hubo 2, 3 y 0. **Las nueve combinaciones dieron cero rescates, cero expulsiones y ΔMRR 0.** Los dos rescates del reordenamiento global quedaron fuera de esta regla. [Protocolo retrospectivo](VENTANA.md) · [Congelación](window_freeze.json) · [Métrica oficial](window_results.json)

## Procedencia y verificación

El cuaderno Exp493 aplicó el coseno ponderado por bloques de DreaMS después de sus capas FCLC y SDR. Exp43 reproduce el paso de la celda 44 sobre los tres replays `.531` congelados. La regla publicada se extrajo del cuaderno y se conservó su tratamiento de las cadenas de SMILES, incluida la compuerta que busca al menos una coincidencia literal en la lista inicial. Las tres colecciones aportaron 443 espectros codificables. Se usaron lotes CPU float32 de ocho y tres hilos. [Cuaderno Exp493](https://www.kaggle.com/code/hanzalatafzeel23/casmi26-exp493-v531-fclc-sdr-dreams) · [Código](run.py) · [Predicciones congeladas](predictions.json)

El checkpoint descargado coincide por SHA-256 con la publicación oficial. DreaMS se preentrenó con GeMS/GNPS y su modelo de similitud se afinó con un subconjunto de MoNA que reservó NIST20 para evaluación. Las 725.567 filas de `pool_table.key` coinciden posición por posición con los IDs vectoriales. Coinciden también el hash del orden de claves del sidecar y el hash del archivo de IDs con el manifiesto. La huella de texto que registra el entrenamiento usa LF, mientras que la publicación usa CRLF. Ambas coinciden con sus respectivas verificaciones. [DreaMS, artículo](https://doi.org/10.1038/s41587-025-02663-3) · [Checkpoint oficial](https://huggingface.co/roman-bushuiev/DreaMS/blob/main/embedding_model.ckpt) · [Fuentes verificadas](sources.json)

El adaptador `dreams__control` de n10705013 registró 176.254 consultas en train y 19.799 en validación de `casmi26-align-data-1010`, con selección en la época 13. El acceso al archivo de consultas 1010 devolvió HTTP 403. El índice de 2.539.608 filas descargado con 1014 corresponde al entrenamiento oficial completo y el cruce por las claves cruda y oficial halló 0/294. El resultado mide exposición por clave en ese índice. La pertenencia al subconjunto exacto del adaptador y la exposición a GeMS y MoNA siguen sin adjudicarse. Los manifiestos de consulta de 1014 pertenecen a una corrida distinta. [Ficha de pesos](https://www.kaggle.com/datasets/n10705013/casmi26-align-weights-1011) · [Configuración de entrenamiento](weights/runs/dreams__control/config.yaml) · [Registro del adaptador](weights/runs/dreams__control/run.json)

La regla publicada tuvo algún SMILES literal cubierto en 42/43 Rypar, 194/200 CIeaD y 50/51 Myco. El pool contenía 2.009 de las 7.301 entradas originales por coincidencia literal. La mediana de distancia entre donantes fue 1,98, 1,98 y 3,92 Da en Rypar, CIeaD y Myco, respectivamente. Los percentiles 95 fueron 55,14, 11,12 y 74,12 Da. Los rangos extremos son más dispersos en Rypar y Myco, lo que limita el contraste por donante para esas consultas. [Protocolo](PROTOCOL.md) · [Rypar](rypar_donors.json) · [CIeaD](ciead_donors.json) · [Myco](myco_donors.json)
