# Exp15. Normalización de las listas .531 y fragmentación negativa

## Normalización y recuperación de plazas

Se descargó el notebook público de la métrica, SHA‑256 `bf8535f01bf73268a52819b38e7f6b205e37ec127c268e48081b780a10b609dd`, y se ejecutó su función de identidad y su puntuación. El evaluador descarta los tokens vacíos antes de asignar rangos. Los inválidos y las conectividades repetidas consumen una posición. El evaluador exige igualdad de composición de átomos pesados, elimina estereoquímica, canonicaliza el tautómero con RDKit 2026.03.3 y compara InChIKey14. Tolera ciertos protómeros cuando comparten composición de átomos pesados y clave. No quita contraiones automáticamente. [Evaluación oficial](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/overview/evaluation) · [Notebook público de la métrica](https://www.kaggle.com/code/metric/casmi-mean-reciprocal-rank)

El pipeline usa claves distintas según el paso. En la deduplicación del pipeline inicial, la expansión P5 y parte de la promoción de biblioteca se canonicaliza por tautómero; P5 también elimina estereoquímica y registra composición. Algunas capas de consulta a tablas de referencia y los ajustes UNIQ, NPX, NPF y E180X usan el InChIKey14 directo. VT conserva las claves de su catálogo y la etapa de acuerdo las propaga al ajustar el orden. El intercambio C2 usa un enumerador de tautómeros para identificar alternativas y colapsa SMILES repetidos solo en su ventana interna. La celda de prueba final valida IDs y el máximo de 25. Los resultados disponibles dan el efecto neto acumulado sobre las listas de cada etapa.

| Rypar | Listas | Ocupadas | Inválidas | Duplicados oficiales | Multicomponente |
|---|---:|---:|---:|---:|---:|
| .531 final | 43 | 1.075 | 0 | 0 | 0 |
| 19 instantáneas intermedias auditadas | 43 por tramo | 1.075 por tramo | 0 | 0 | 0 |

En el CSV final, 113 candidatos en 38 listas cambian de clave al pasar de InChIKey14 directo al oficial. Los 22 aciertos conservan el mismo rango en un control que compara ambos lados con la clave directa. Las 42 consultas con espectro [M−H]− tienen 21 aciertos y conservan sus rangos en ese control. Una modificación de la clave de búsqueda en una capa interna implicaría otro experimento, pues sus mapas de referencia y ajustes de orden pueden reaccionar de manera distinta.

Se aplicó primero la deduplicación estable, conservando la primera propuesta válida por clave. Solo ante hueco se buscaban propuestas nativas en el orden overflow de fusión, cola inicial, candidatos de Engine 1, de Engine 2 y de PubChem. Se contabiliza aparte el espacio virtual. La regla de desalado conserva el SMILES original, exige un único fragmento orgánico acompañado de contraiones reconocidos y verifica la masa del padre neutro a 10 ppm con [M+H]+ o [M−H]− antes de permitir que ocupe una plaza disponible. Rypar tiene 0 huecos, 0 estructuras que desalar, 0 rescates y 0 deterioros. MRR@25 se mantiene en 0,282456 para 43 moléculas y 0,265372 para las 42 con [M−H]−. No se cambió el notebook público ni el candidato de competición. [Auditoría Rypar](rypar_audit.json) · [Sensibilidad a clave directa](rypar_plain_sensitivity.json)

El mismo auditor está preparado para los resultados .531 de CIeaD y Myco. Los CSV finales verificados no estaban disponibles localmente durante la auditoría inicial. Los otros archivos ciegos muestran 122/200 consultas [M−H]− en CIeaD y 0/51 en Myco. Esta cuenta de cobertura por aducto precede a la evaluación.

## Recursos públicos para [M−H]−

- CSI:FingerID tiene un predictor negativo y publica una ruta de consulta para sus estructuras de entrenamiento. El servicio de predicción documentado usa acceso en línea y condiciones académicas. La documentación identifica NIST entre las fuentes de entrenamiento. [SIRIUS](https://github.com/sirius-ms/sirius) · [Fuentes de entrenamiento](https://boecker-lab.github.io/docs.sirius.github.io/prerequisites/)
- IDSL_MINT documenta un predictor ECFP2 negativo para 1.722 lípidos entrenados con espectros de MoNA y GNPS. Se encontraron código, datos y salidas de evaluación públicas. La ficha de datos no identifica un checkpoint negativo directamente descargable. [Artículo](https://doi.org/10.1186/s13321-024-00804-5) · [Depósito](https://doi.org/10.5281/zenodo.8339614)
- FIORA OS v1.0.0 simula espectros de una estructura, incluye soporte declarado para [M−H]− y HCD, y ofrece pesos públicos y ejecución offline. La variante usada se identifica como entrenada con MSnLib v7. Se verificaron los archivos del commit `e19ef82c9a6cb9dbac92bce23e914008f1aeb44e` contra los hashes de Git, incluido el diccionario de pesos. Se produjo un espectro negativo de prueba local antes de preparar el panel. [Configuración del checkpoint](https://raw.githubusercontent.com/BAMeScience/fiora/e19ef82c9a6cb9dbac92bce23e914008f1aeb44e/fiora/resources/models/fiora_OS_v1.0.0_params.json) · [Publicación](https://doi.org/10.1038/s41467-025-57422-4)

El código de obtención de FIORA filtra los MGF MS² de v7. Los 18 MGF correspondientes a las nueve bibliotecas conservan su tamaño y MD5 en v8. El registro v8 de detecciones arrojó 0/43 coincidencias oficiales con Rypar y 0/200 con CIeaD en Exp04. Las adquisiciones Rypar son independientes de esas bibliotecas. El registro y los archivos empaquetados en los dos depósitos permiten auditar la exposición a ese conjunto. La evaluación sigue condicionada a que ambos registros reflejen las identidades de los archivos de entrenamiento, y queda el caso discrepante de isoacteósido, cuya identidad nominal ya figura en el train de CASMI. [MSnLib v7](https://doi.org/10.5281/zenodo.16984129) · [MSnLib v8](https://doi.org/10.5281/zenodo.21105617) · [Auditoría del registro](../exp04/registry_coverage.json)

## Piloto ciego FIORA en Rypar

Las 42 consultas con [M−H]− tuvieron al menos dos candidatos .531 con la misma fórmula compatible con el precursor. Se eligieron 24 por hash de ID y se congelaron sus grupos antes de simular. Los 580 candidatos recibieron tres predicciones cada uno. La inferencia tardó 99,2 s en CPU. Se congelaron también los 580 registros de puntuación antes de cargar las etiquetas. Dentro de los grupos elegidos, 13/24 contenían la respuesta. [Protocolo](NEGATIVO_PROTOCOLO.md) · [Entradas congeladas](rypar_negative/frozen_input.json) · [Predicciones congeladas](rypar_negative/predictions.json) · [Recibo de inferencia](rypar_negative/fiora_receipt.json)

| Orden de los mismos candidatos | Top-1/24 | MRR@25 de 24 | MRR@25 de los 13 cubiertos |
|---|---:|---:|---:|
| Orden nativo de .531 | 5 | 0,29982 | 0,55351 |
| FIORA con MS² de la consulta | 2 | 0,19994 | 0,36912 |
| FIORA con pérdidas de otra consulta | 0 | 0,13473 | 0,24874 |

FIORA con el espectro real mejoró 2 rangos y empeoró 6 entre las 13 respuestas presentes. Al excluir isoacteósido por discrepancia de fuente, quedan 23 consultas, 12 cubiertas, una mejora y seis deterioros frente a .531. El espectro real produjo mayor MRR que el control de pérdidas reasignadas. El orden nativo obtuvo mayor MRR y más top-1 en ambas sensibilidades. La prueba mantiene fija la cobertura del grupo de candidatos y no mide recuperación de estructuras fuera de él. No se propone incorporar este ajuste. [Resultados](rypar_negative/results.json) · [Comparación por consulta](rypar_negative/paired.csv)

## Reproducción

Desde la raíz y con RDKit 2026.03.3, `python exp15/audit_lists.py rypar` ejecuta la auditoría y `python exp15/audit_lists.py rypar --plain-control` reproduce la sensibilidad de clave directa. También acepta `ciead` y `myco` para cuando estén disponibles los replays verificados.

`python exp15/fetch_fiora.py` obtiene los archivos públicos fijados por commit. El entorno de inferencia aislado en `exp15/site` aporta Torch Geometric 2.6.1, Lightning Fabric 2.6.1, Lightning Utilities 0.15.3, torchmetrics 1.8.2, dill 0.4.0, treelib 1.8.0, spectrum-utils 0.5.0, regex, seaborn, fastobo y pyteomics. Los pasos de `negative.py` son `prepare`, `infer`, `rank` y `evaluate`. Las fases ciegas no abren las etiquetas y el archivo MGF existente se protege frente a una nueva inferencia.

La prueba complementaria de los productos de Exp16 añade un candidato de matriz al último puesto si gana frente a los nativos con MS² negativo. El único acierto generado por la matriz ausente de .531 llegó al conjunto evaluado, pero el espectro real dejó las 29 estructuras empatadas a cero y no modificó las listas. [Resultados de la matriz](matrix/RESULTADOS.md)
