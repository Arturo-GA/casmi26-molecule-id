# MFSA. Control local y alcance verificable de `.531`

El replay íntegro de `.531` **no es viable con los insumos locales disponibles**. Para las 40 consultas MFSA, el censo determina disponibilidad en los catálogos y el alcance del primer corte PubChem. El top 25 final de `.531` sigue indeterminado para las 40. El control independiente **MFSA local Full1 f.z + pool principal** obtuvo **11/40 top 1, 26/40 top 25 y MRR oficial 0,390774**. Las seis propuestas correctas ya congeladas de Exp19 figuran en los puestos 1, 1, 2, 3, 3 y 7 de ese control local. Sus puestos en `.531` siguen sin medirse. [Métrica oficial local](full1_pool_results.json) · [Resultados por consulta](full1_pool_evaluation.csv) · [Propuestas Exp19](../exp19_full/report.json)

## Qué se puede certificar

| Comprobación local | 40 consultas | 6 propuestas correctas de Exp19 |
|---|---:|---:|
| Conectividad oficial en ±10 ppm del pool principal Engine 1 | 27 | 6 |
| Conectividad oficial en ±10 ppm de COCONUT Engine 2 | 27 | 6 |
| Coincidencias en los subconjuntos BIO, PubChem delta o growth examinados | 0 | 0 |
| Una clave cruda u oficial en ±10 ppm del índice PubChem principal | 40 | 6 |
| Inclusión o exclusión certificada en el top 25 final de `.531` | 0 | 0 |

Los dos bancos principales coinciden en las mismas 27 identidades. La evidencia de PubChem principal procede del índice de claves, que deja 2.027 filas globales sin indexar. El filtrado de masa usa el vector principal congelado. Los dos vectores de masas auxiliares se reconstruyeron byte por byte a partir de sus CSV con SHA-256 del montaje. Las tres ventanas juntas tienen entre 272 y 3.639 filas por consulta. Dado que el primer corte ECFP4 admite 5.000, su cupo no puede excluir ninguna estructura legible de esas ventanas. La segunda pasada y la regla que excluye del canal PubChem las claves del pool principal aún pueden omitirlas. La evidencia de claves carece de validación directa de cada SMILES del almacenamiento compactado. [Censo por consulta](candidate_census.csv) · [Verificación de fuentes](candidate_census.json) · [Preselección PubChem archivada](../../baseline/kaggle_v1/source_decoded/frozen_0465/cell_34.py)

El replay ya verificado de Rypar muestra por qué un catálogo o una posición temprana son insuficientes para fijar el resultado final. Angustone B entró 12.º de Engine 1 y quedó fuera del top 25 final. Mimulone F estaba fuera del pool principal y de PubChem actual, entró por VT y terminó segundo. Las etapas de generación, fusión, revisión física y rescoring pueden cambiar identidad y rango. Los hashes de los replays verificados de Rypar, CIeaD y Myco corresponden a sus respectivos paneles. El notebook preparado para MFSA solo aporta un recibo de preflight. [Trazabilidad Rypar](../../research_wide/COBERTURA_0531.md) · [Preflight MFSA](../replay/preflight.json)

## Dependencias del replay íntegro

| Etapa | Referencias disponibles en local | Insumos del camino exacto sin copia local localizada |
|---|---|---|
| Engine 1 | Metadatos del pool, código parcial, FPNet Full1 y selección de bits | `pool_fp.npy`, masas y offsets de fragmentos, `train_fp_sel.npy`, módulos `fe_A/B/D` y `ranker_v4b.pkl` |
| Engine 2 | Código y metadatos COCONUT, tablas de estructuras BIO | Dos pesos FPNet y paquetes de ejemplos de ranker, más huellas precalculadas COCONUT |
| PubChem | Masas de los tres almacenes e índice de claves principal | `pc_off.npy` y `pc_smiles.npy` suman 6,37 GB. Faltan también fold0 y priors alineados |
| Validación y capas finales | ICEBERG local y listas de tres paneles previos | Checkpoint GLACIER, almacén y priors VT y pesos de los scorers neuronales de `.531` |

El recibo V43 inventaría 593 archivos de montaje por 104,97 GB, con posibles alias y recursos que no utiliza el camino en cuestión. Los 12 bloques de huellas PubChem suman 68,84 GB de archivos montados. El recuperador archivado recalcula sus huellas dentro de cada ventana, por lo que esos bloques no se cuentan como descarga necesaria. El notebook también presupone rutas `/kaggle/input` y `/kaggle/working` e instala ruedas Linux en su arranque. Reescribir las rutas no sustituiría los insumos que faltan ni aportaría una prueba de paridad. Esta auditoría utilizó únicamente archivos existentes en el workspace y el repositorio histórico de solo lectura. [Inventario local](local_inputs.json) · [Arranque archivado](../../baseline/kaggle_v1/source_decoded/frozen_0465/cell_26.py) · [Motor 1 archivado](../../baseline/kaggle_v1/source_decoded/frozen_0465/cell_37.py)

## Control reproducible

El control Full1 reutiliza el checkpoint y la selección de 10.226 bits archivados. Reconstruye las huellas candidatas en Python, usa inferencia CPU `float32` y ordena por el producto de los bits con los logits promediados de espectros simples y fusionados por polaridad. Usa solo el pool principal congelado y el metadato de masa de cada fila. Entran las 40 consultas en 10 ppm, con 934 pares consulta–conectividad puntuados y mediana de 12 por consulta. Las listas pueden tener menos de 25 entradas y se deduplican con la clave oficial. El ranking se selló antes del cruce por identidad y la repetición produjo los mismos tres hashes. Por familia, recuperó 18/18 daphnanos normales y 8/22 macrocíclicos entre sus 25 primeras propuestas. [Código](full1_pool.py) · [Recibo de las entradas y el ranking](full1_freeze.json) · [Listas locales](full1_pool_top25.csv)
