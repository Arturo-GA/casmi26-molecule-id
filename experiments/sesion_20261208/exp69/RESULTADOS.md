# Exp69. Checkpoints públicos y simulación de [M−H]−

**3DMolMS Orbitrap 1.4.0 ejecuta inferencia de [M−H]− en un ordenador sin conexión.** En el piloto Rypar produjo perfiles para todas las entradas, pero solo 6 de 64 candidatas tuvieron al menos un fragmento por debajo del precursor en las tres energías. La regla prefijada se abstuvo en las ocho consultas. Los checkpoints oficiales ICEBERG y GLACIER de MassSpecGym se entrenaron en un dominio positivo. Los pesos nuevos `msg_simulation` difieren de los pesos `msg_all` de Exp19, con la misma limitación de polaridad. [Resultados](results.json) · [Censo por fold y aducto](msg_census.json) · [Pesos y tensores](checkpoint_audit.json)

## ICEBERG y GLACIER de MassSpecGym 1.5

El censo leyó 3,06 MB por rangos del parquet oficial. Comprobó los 231.104 IDs y los folds de la tabla. Las columnas del exportado conservan la asignación `fold` aunque el nombre del split del archivo en Hugging Face sea `val`. [Tabla oficial](https://huggingface.co/datasets/roman-bushuiev/MassSpecGym) · [Código y recibos por rango](msg_census.json)

| Selección oficial | Train | Validación | Test | Precursores negativos |
|---|---:|---:|---:|---:|
| Completa, `[M+H]+` | 166.479 | 14.692 | 14.066 | 0 |
| Completa, `[M+Na]+` | 27.640 | 4.737 | 3.490 | 0 |
| `msg_simulation`, energía medida | 99.341 | 9.734 | 9.954 | 0 |

La selección `msg_simulation` consta de 119.029 espectros protonados. Tanto la configuración de generación como la de ajuste de intensidades de ICEBERG fijan `[M+H]+` y los instrumentos Orbitrap/QTOF. La configuración publicada GLACIER MSG también fija `[M+H]+`. Se comprobó el SHA-256 de tensores de ambos ICEBERG. El generador y el modelo de intensidad `msg_simulation` son distintos de `msg_all`, cuya paridad con Exp19 ya estaba acreditada. El archivo GLACIER publicado es de 181,6 MB, y los dos componentes ICEBERG `msg_simulation` ocupan 82,2 MB empaquetados. Los checkpoints comparten un tensor `adduct_embedder` de 14 × 22. [Generador](https://github.com/coleygroup/ms-pred/blob/main/configs/iceberg/msg_simulation/dag_train_msg_simulation.yaml) · [Intensidades](https://github.com/coleygroup/ms-pred/blob/main/configs/iceberg/msg_simulation/dag_inten_contr_finetune_msg_simulation.yaml) · [GLACIER MSG](https://github.com/coleygroup/ms-pred/blob/main/configs/glacier/joint_train_msg.yaml) · [Paridad con Exp19](../exp01/competition_candidate/audit/public_weights_parity.json) · [Hash GLACIER](glacier_msg_simulation_download.json)

El vocabulario genérico acepta `[M−H]−` en el índice 10. Los dos ICEBERG cargaron estrictamente sus pesos y devolvieron picos al forzar ese índice para ácido salicílico y ácido succínico a 20 eV. `msg_simulation` produjo 100 y 82 picos en esa ruta. Esto verifica que el código acepta la condición y genera una salida fuera de los aductos observados durante el entrenamiento. El artículo que describe soporte negativo de ICEBERG usa modelos entrenados con NIST; la documentación del proyecto remite a un trámite de licencia para esos pesos. [Inferencia de controles](ice_smoke.json) · [Artículo ICEBERG 2.0](https://pmc.ncbi.nlm.nih.gov/articles/PMC12154671/) · [Distribución oficial](https://github.com/coleygroup/ms-pred#demo)

## 3DMolMS Orbitrap 1.4.0

Los 466.532.085 bytes del ZIP coinciden con el SHA-256 del release. El modelo Orbitrap tiene codificación negativa dedicada `[0,1,0,0,0]`, red covalente y cuadrícula de 0,2 Da. El checkpoint entró con `weights_only=True` y comprobación estricta del estado y la configuración. Se verificó equivalencia entre la codificación pública y la reutilización de conformaciones. En CPU produjo 396 perfiles de 64 candidatas y dos controles, con dos aductos y tres energías, en 22,84 s. Para los dos controles, los perfiles negativos y positivos de la misma molécula tuvieron coseno entre 0 y 0,06781. [Sello y tiempos](profiles_freeze.json) · [Release original](https://github.com/JosieHong/3DMolMS/releases/tag/v1.4.0) · [Configuración por aducto](https://github.com/JosieHong/3DMolMS/blob/v1.4.0/molnetpack/config/encoding_etkdgv3.yml)

| Energía negativa, eV | Candidatas con ≥1 fragmento subprecursor | Candidatas con ≥3 fragmentos subprecursor |
|---|---:|---:|
| 10 | 6/64 | 0/64 |
| 20 | 15/64 | 0/64 |
| 40 | 57/64 | 53/64 |

El top 8 nativo de cada ventana isomérica contenía tres de las ocho respuestas. El orden nativo dio MRR@25 0,21875 y un acierto al primer puesto. 3DMolMS negativo y su donante mantuvieron esos valores por abstención. FIORA completó las ocho ventanas, con MRR 0,18750 real y 0,21875 donante, tanto al binar a 0,2 Da como con su tolerancia original de 0,02 Da. A 40 eV exclusivamente, 3DMolMS completó cinco ventanas. En esa sensibilidad posterior, frente a las mismas mediciones Rypar de 10/20 eV, el MRR fue 0,14583 real y 0,16667 donante. No se observó una ventaja para cambiar la lista en este piloto. [Métrica oficial y rangos](results.json) · [Sensibilidad a 40 eV](energy_results.json) · [Protocolo](PROTOCOL.md)

El código de 3DMolMS se publica con CC BY-NC-SA 4.0. El release 1.4.0 usa un encoder preentrenado con ChEMBL. El script de empaquetado identifica `orbi_lr1e4_wd05.pt`, valida por coseno 0,5251 sobre un split de 43.715 espectros e informa 0,5233 en test. No encontramos las identidades de ese split junto al checkpoint. El código contempla NIST20/NIST23 para Orbitrap. La procedencia espectral exacta de cada fila del release queda sin verificar. El artículo original valida el modo negativo para una versión anterior. [Licencia](https://github.com/JosieHong/3DMolMS/blob/v1.4.0/LICENSE) · [Preparación del release](https://github.com/JosieHong/3DMolMS/blob/v1.4.0/scripts/make_release_checkpoints.py) · [Notas de la versión](https://github.com/JosieHong/3DMolMS/blob/v1.4.0/CHANGE_LOG.md) · [Artículo de validación](https://doi.org/10.1093/bioinformatics/btad354)
