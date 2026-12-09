# Probe Parent 0,007

El envío `59467886` obtuvo MRR público 0,007 con el canal Parent solo. Su notebook usa únicamente las vistas `[M+H]+`, elige hasta diez padres por masa y coseno modificado, genera derivados de un paso, simula los productos a 20/40/60 eV y descarta conectividades del pool en el ranking final. Ordena primero por similitud del espectro simulado del producto, después por similitud del padre y por SMILES para desempatar. El valor público agrega posiciones en las listas de ese envío. El rerun no entrega al equipo una tabla de identidades, rangos verdaderos ni cruces fila a fila con `.531`. Por eso el 0,007 no identifica un rescate incremental sobre la base. [Recibo](../team_receipts.csv) · [Notebook del probe](../../exp01/data/ice_provenance/casmi26-parent-channel-probe/casmi26-parent-channel-probe.ipynb)

La réplica local verifica los módulos incrustados y el banco de padres contra sus hashes. Conserva las ventanas, los padres y todos los productos de tres paneles experimentales congelados. El censo de generación compara después por clave CASMI. La prueba de ranking emplea los pesos públicos verificados de ICEBERG, el mismo aducto, instrumento y energías de simulación, y el ranking original. La sesión local usa lotes de 1.750 estructuras con microbatch 48 y el probe remoto declara microbatch 96. Esta diferencia permite reusar el simulador validado para la RTX local y limita la afirmación a una réplica funcional. Se conserva el banco de padres histórico del probe. [Censo CPU](census.py) · [Registro de simulación](simulation/freeze.json) · [Procedencia del banco](../../exp01/data/ice/BUILD.json)

El control preserva padres, productos y exclusiones, y deja todos los scores simulados del producto en cero. Así mide el orden según la evidencia del padre. Primero se miden las listas completas, usando la función CASMI v13 archivada y RDKit 2026.03.3. La sensibilidad de cola reserva hasta tres plazas al final para las primeras conectividades del canal ausentes de la lista `.531`. Esas adiciones pueden desplazar aciertos previos y se contabilizan. [Reproducción del ranking](replay.py) · [Métrica oficial archivada](../../exp15/official_metric/casmi-mean-reciprocal-rank.ipynb)

## Techo antes de puntuar productos

| Panel | Total / protonadas | Productos por consultas | Estructuras únicas | Exactas antes / después de excluir el pool |
|---|---:|---:|---:|---:|
| Rypar | 43 / 38 | 2.057 | 1.964 | 7 / 2 |
| CIeaD | 200 / 190 | 10.947 | 10.924 | 64 / 2 |
| Myco | 51 / 51 | 3.205 | 3.205 | 13 / 0 |

Rypar tiene dos conectividades exactas generadas que superan la exclusión del pool. Mimulone F ya está segunda en `.531`. Mimulone G es la única oportunidad nueva y procede del tercer padre, con similitud 0,4383 mediante `+CH2O`. La conectividad falta en `.531`, su nivel virtual, su canal de análogos y la consulta de PubChem de la auditoría previa. Entre sus 165 productos queda fuera de los 25 al ordenar solo por evidencia del padre. En CIeaD, ácido trigloquínico y pirrol-2-carboxaldehído ya están en los puestos 8 y 4 de `.531` y en los puestos 2 y 1 de su nivel virtual. En Myco se generan 13 conectividades exactas, todas excluidas por pertenecer al pool. [Censo Rypar](rypar_census.json) · [Censo CIeaD](ciead_census.json) · [Censo Myco](myco_census.json) · [Trazabilidad Rypar](../rypar/final_misses.csv)

## Ranking completo en Rypar

La simulación del producto llevó Mimulone G al puesto 7 del canal Parent, con coseno 0,47142. El primer producto fue un isómero distinto con 0,49227. El canal devuelve dos exactos y MRR 0,011074, frente a un exacto y 0,002114 del control sin simulación del producto. La comparación oficial con `.531` verifica una estructura nueva en el top 25 del canal y un MRR de base 0,282456. La incorporación de los primeros tres candidatos nuevos en cola modifica 29 listas y deja Mimulone G fuera. Se mantienen los aciertos de la base y el ΔMRR es cero en ambos brazos. [Rangos y métrica Rypar](rypar_probe_scores.json) · [Coseno por candidato](rypar_candidate_scores_blind.parquet)

## Comprobación en las otras fuentes

| Panel | Exactos Parent / control | MRR Parent / control | Exactos nuevos frente a `.531` en Parent | Tres en cola, rescates / pérdidas / ΔMRR |
|---|---:|---:|---:|---:|
| Rypar | 2/43 · 1/43 | 0,011074 · 0,002114 | 1 | 0 / 0 / 0 |
| CIeaD | 2/200 · 2/200 | 0,006250 · 0,005833 | 0 | 0 / 2 / −0,000426 |
| Myco | 0/51 · 0/51 | 0 · 0 | 0 aciertos del canal | Lista `.531` pendiente |

En CIeaD, el canal simulado ordena pirrol-2-carboxaldehído primero y ácido trigloquínico cuarto. El control los pone sexto y primero, respectivamente. La cola modifica 183 listas y produce las mismas dos pérdidas en ambos brazos. En Myco, la ausencia de exactos tras la exclusión del pool fija en cero los posibles rescates de esta variante para cualquier lista base. [Métrica CIeaD](ciead_probe_scores.json) · [Métrica Myco](myco_probe_scores.json)

El GPU local produjo las 16.091 tripletas completas en 10 lotes y 855,7 segundos acumulados. Las tablas ciegas conservan los 16.209 pares consulta y producto antes del filtro de pool. Todos los cosenos de los candidatos de las listas top 25 coinciden exactamente con los de las tablas completas. [Rypar](rypar_candidate_scores_blind.parquet) · [CIeaD](ciead_candidate_scores_blind.parquet) · [Myco](myco_candidate_scores_blind.parquet) · [Lotes y pesos](simulation/freeze.json)

Mimulone G aporta un caso de descubrimiento distinto de los rescates estudiados con el nivel virtual y con la matriz de análogos. La prueba no valida una regla de inserción corta y no produce un segundo rescate potencial en fuentes independientes. La conclusión se limita al generador, banco y exclusión originales. La corroboración con otra señal se evalúa por separado.
