# Auditoría del candidato ISDB + ICEBERG

El postprocesador se ejecutó en CPU con el `test.parquet` visible de 400 moléculas y el CSV de referencia 0,531 ya guardado. Propuso 16 estructuras y cambió 16 listas. Cada cambio sustituyó únicamente el último slot por una clave canónica ausente de la lista anterior. Se conservaron los 400 líderes, los IDs de consulta y el límite de 25 estructuras. El SHA-256 del CSV de prueba es `640616063aeb1e7613e74910b4b2a14e79d430c5995acd527adf39bffafeda68`. Esta ejecución usa como entrada el CSV histórico y no vuelve a ejecutar el notebook base. [Script de auditoría](audit_runtime.py).

Se verificaron el SHA-256 general del índice ISDB y los hashes internos de ambos archivos, incluida la concordancia del banco ICE extraído con el ZIP. El notebook candidato añade una sola celda a la base con huella fijada. Los cuatro módulos embebidos compilan y son idénticos a los módulos en `runtime/`. El modo fijado es `agreement` con inserción al final. La celda se activa en `IS_RERUN` y exige que el notebook base haya producido su salida. No se ejecutó el rerun de Kaggle.

## Gestión de empates y slots

La selección histórica de `agreement` elige una clave en cada banco por puntuación y después por clave canónica. En presencia de dos puntuaciones máximas positivas exactamente iguales dentro de un banco, puede generar un acuerdo por orden lexicográfico. La comparación `both_top5` aplica rango máximo por empate al delimitar top 5 y al admitir el grupo en top 3. Los casos simulados verificaron deduplicación canónica, inserción al final y en quinto puesto, y abstención cuando un grupo empatado completo desborda la capacidad de tres slots.

| Panel | Consultas | Acuerdos históricos | Acuerdos con empate máx. positivo en alguno de los bancos | Acuerdos con líder único en ambos | Aciertos en estos acuerdos |
|---|---:|---:|---:|---:|---:|
| CIeaD | 200 | 27 | 0 | 27 | 20 |
| Rypar | 43 | 17 | 0 | 17 | 5 |
| MycoMSBase | 51 | 10 | 0 | 10 | 8 |
| Total | 294 | 54 | 0 | 54 | 33 |

No se observó ningún empate en el máximo positivo de cualquiera de los dos bancos, tampoco en consultas sin acuerdo. La auditoría compara scores almacenados con igualdad exacta y claves canónicas distintas. La sensibilidad que exige un líder único en ambos bancos conserva los 54 acuerdos y 33 aciertos. Se mantuvo la regla histórica. [Auditoría de empates](agreement_tie_audit.json), [script](audit_agreement.py).

## Procedencia de los perfiles ICE

El inventario verificado contiene 439.238 estructuras, 354.938 con espectro y 21.291.503 picos. `BUILD.json` enumera ocho rutas de origen y los siguientes recuentos declarados.

| Ruta relativa a los resultados de ejecución | Recuento declarado | Evidencia independiente del checkpoint de ese tramo |
|---|---:|---|
| `parent_anchor_pool_sim_20261206/runpod/output/part_0` | 48.372 | Sin recibo |
| `parent_anchor_pool_sim_20261206/runpod/output/part_1` | 48.082 | Sin recibo |
| `parent_anchor_pool_sim_20261206/runpod/output/part_2` | 48.098 | Sin recibo |
| `parent_anchor_pool_sim_20261206/runpod/output/part_3` | 48.086 | Sin recibo |
| `parent_anchor_pool_sim_20261206/runpod/output/part_4` | 12.000 | Sin recibo |
| `parent_evidence_g1b_20261206/runpod/output_v1` | 129.160 | Sin recibo |
| `parent_anchor_e2e_20261206/runpod2/output_parents` | 13.682 | Sin recibo |
| `parent_evidence_g1_20261205/runpod/output_v1` | 7.458 | Notebook histórico G1 de Kaggle relacionado por nombre, sin vínculo verificable con la ejecución RunPod |

Las cifras por origen suman 354.938 y la salida declara una fila por estructura. `parents.parquet` recoge índice del pool, PID, clave, masa y disponibilidad del perfil. Carece de origen por fila, IDs de ejecución y hashes de pesos. El SHA-256 de cada archivo final certifica el contenido final, sin atribuir qué checkpoint produjo un espectro. Los notebooks históricos de Kaggle muestran cómo montan `ahmedberatozer/casmi26-iceberg` y abren `ckpt/gen.pt` y `ckpt/inten.pt`. G1 fija `[M+H]+`, QTOF y 20/40/60 eV. El notebook de sondeo monta la biblioteca ya creada y el paquete de simulación para probar su propio canal. Ninguno aporta recibos de RunPod por tramo. [Inventario](../data/ice/BUILD.json), [notebooks históricos](../data/ice_provenance).

El paquete público de Kaggle declara `msg_all`, pesos MassSpecGym del proyecto original, y publica tamaños y hashes de los checkpoints regrabados. La nota afirma igualdad de tensores con los originales. El upstream distingue los pesos públicos MassSpecGym de los pesos NIST, que exigen acreditación de licencia. Esto respalda el linaje declarado para el paquete actual, pero deja abierta la procedencia de las ocho ejecuciones históricas. La prohibición de pesos NIST está recogida en la documentación local de reglas y su enlace al hilo del host. El contenido del hilo no se pudo leer en la consulta web pública. [Paquete de Kaggle](https://www.kaggle.com/datasets/ahmedberatozer/casmi26-iceberg), [upstream ms-pred](https://github.com/coleygroup/ms-pred#demo), [hilo del organizador](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/742991).

La celda final comprueba el SHA-256 global del índice ISDB. Localiza los archivos ICE por nombre y no comprueba su hash antes de usarlos. El índice ISDB estaba disponible localmente al ejecutar la auditoría. La consulta a Kaggle dio 403 antes de que el responsable creara el dataset privado correspondiente. El responsable informó de su creación posterior y conserva la verificación de disponibilidad. Historial y pesos por tramo quedan sin verificar.

## Reproducción pequeña en CPU

Se fijó una muestra por SHA-256 de fila en cinco bandas entre 100 y 900 Da. Dentro de cada banda se eligió un perfil positivo con su SMILES exacto presente en la lista de entrada histórica G1 y uno ausente de ella. Esta estratificación controla una coincidencia de entradas, dado que la tabla final carece de atribución por tramo. Los perfiles archivados tenían 60 picos cada uno, en bins de 0,01 Da con norma L2 unitaria.

Se verificaron los archivos del paquete público contra su propio manifiesto. La prueba cargó explícitamente `gen.pt` y `inten.pt` en CPU con PyTorch 2.12.0 y RDKit 2025.03.6 instalado en una carpeta aislada. Para cada SMILES se predijeron `[M+H]+`, QTOF y los tres valores 20/40/60 eV del notebook G1. Se documentaron cuatro reconstrucciones del posprocesado sin usar aciertos de identificación. La que suma intensidades en bins de 0,01 Da, aplica raíz cuadrada, excluye el entorno del precursor, retiene 60 bins y normaliza L2 alcanzó un coseno de **0,96987–0,99015**, mediana **0,98273**, y **54–58 de 60** bins en común. Los otros tres esquemas simples dieron medianas de 0,90105–0,93155. Los diez espectros son compatibles con la familia de predicciones pública. La coincidencia es aproximada y no permite certificar qué pesos se usaron en ningún tramo individual. [Script de reproducción](audit_profiles.py), [resultados de diez perfiles](audit/profile_replay.json).

Para acreditar los ocho tramos hacen falta el log o manifiesto de ejecución con ambas huellas de checkpoint, la revisión de código, los parámetros, el hash de la lista de estructuras y el hash de la salida en bruto. Después se debe enlazar esa salida con el manifiesto de construcción y sus filas. Con esos archivos se puede repetir un perfil por tramo en CPU con los mismos parámetros y comparar antes y después del agregado. Si faltan los manifiestos por tramo, una regeneración futura con pesos públicos fijados produciría un banco nuevo con procedencia documentada. La prueba actual no requiere esa regeneración.
