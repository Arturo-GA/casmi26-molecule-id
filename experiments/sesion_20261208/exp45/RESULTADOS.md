# Exp45 · CSI:IOKR y NPLinker para estructuras inéditas

**Cierre de viabilidad.** IOKR puede puntuar candidatos inéditos. Confirmé el cálculo con las funciones de la versión publicada de NPLinker y dos huellas sintéticas ausentes del entrenamiento. Los depósitos auditados permiten **0/522 vistas nuevas** con el modelo histórico. El insumo ausente es el vector del kernel entre cada espectro nuevo y las referencias de entrenamiento. No se generaron rangos de panel ni se interpretó esta cobertura como un resultado de exactitud.

## Implementaciones y artefactos

- El ganador de fragmentación de CASMI 2016 fue **CSI:IOKR_A**, con 86/208 victorias en la categoría 2. La entrega usó SIRIUS 3.1.4, modelos separados por polaridad y un conjunto más amplio que el depósito académico de 4.138 espectros. La publicación de ISMB y sus artefactos son del método, sin identidad de checkpoint con la entrada ganadora. [Informe CASMI](https://link.springer.com/article/10.1186/s13321-017-0207-1) · [Método de Brouard et al.](https://doi.org/10.1093/bioinformatics/btw246)
- MATLAB de Brouard, commit `fd0e79da9296113e36e9bd573456ed936624d41a`. `Test_IOKR` acepta `Y_C_test`, huellas compatibles provistas por el usuario, y recibe por separado los kernels train–test y test–test. El script de reproducción cruza índices de sus propias matrices. El ZIP de 2.944.890.894 bytes tiene **2.150 entradas**, con 24 matrices cuadradas, huellas de 2.765 bits, candidatos para el benchmark y etiquetas de GNPS. Su directorio central carece de picos MS/MS, árboles y un modelo utilizable fuera de esas filas. Inspeccioné el directorio y recuperé cuatro archivos con CRC y SHA-256 tras transferir 1.911.445 bytes por HTTP Range. [Código oficial](https://version.aalto.fi/gitlab/kepaco/Fast-metabolite-identification-with-IOKR/-/commit/fd0e79da9296113e36e9bd573456ed936624d41a) · [Zenodo 804241, CC BY 4.0](https://doi.org/10.5281/zenodo.804241) · [Inventario](data/inventory.json) · [Interfaz de predicción](original/Test_IOKR.m) · [Cortes del benchmark](original/run_IOKR_GNPS.m)
- NPLinker v0.1, commit `4202988`. `rank_smiles` calcula huellas nuevas, regresa en el espacio de salida con un kernel gaussiano y obtiene `k_x(q,X)` de picos y pérdidas neutras mediante PPK. La lista de masas de DAG del entrenamiento filtra picos a ±0,005 Da y evita construir un árbol para **cada consulta nueva**. Faltan tres insumos de esa versión en los 152 miembros publicados: los espectros de referencia `SPEC/*.ms` o `ms.npy`, la lista exacta `dag_masses.bin` y las dos matrices `ppk_dag_all_normalised_shifted_{nloss,peaks}.npy`. `PPKr.txt` del depósito anterior es una sola Gram y tampoco aporta picos de referencia o simetría reproducible con el camino de inferencia de NPLinker. Las huellas de la ruta publicada concatenan `Fingerprinter`, `SubstructureFingerprinter` y `KlekotaRothFingerprinter` de CDK; es necesario fijar esa definición y versión para evaluar, pues el artículo nombra PubChem. [Artículo de NPLinker](https://doi.org/10.1371/journal.pcbi.1008920) · [ZIP archivado](https://doi.org/10.5281/zenodo.4680579) · [Ruta `rank_smiles`](upstream/nplinker_iokr.py) · [Picos de entrenamiento](upstream/iokrdata.py) · [Filtro DAG](upstream/spectrum_filters.py) · [Huellas](upstream/mk_fprints.py)
- El repositorio MATLAB posterior de Aalto especifica entrenamiento, exportación de Cholesky y predicción para un conjunto independiente. Este último script consume archivos `.train_test_kernels` y `.test_test_kernels` previamente calculados. Su depósito MP-IOKR vuelve a publicar huellas, candidatos y kernels ya calculados. [Repositorio Aalto IOKR/MP-IOKR](https://github.com/aalto-ics-kepaco/iokr_for_metabolite_identification) · [Depósito 7189944](https://doi.org/10.5281/zenodo.7189944) · [Código de predicción posterior](predict_candidate_scores.m)

La interfaz de NPLinker produce el puntaje `k_y(y,Y)ᵀ (K_x + λI)⁻¹ k_x(q,X)` directamente con la huella nueva. La prueba llama `InputOutputKernelRegression.fit` y `project_candidates_opt` del archivo original. Sus dos puntajes coinciden con la solución NumPy independiente (`máximo |Δ| = 0`). La prueba acredita el camino estructural con datos sintéticos. [Prueba](check_novel.py) · [Recibo](synthetic_receipt.json)

## Preflight en los paneles

| Panel | Consultas / vistas | Consultas / vistas compatibles con NPLinker | Candidatos Exp38 congelados en Exp42, conectividades distintas | Candidatos .531, conectividades distintas | Conectividades .531 presentes en GNPS histórico |
|---|---:|---:|---:|---:|---:|
| Rypar | 43 / 80 | 38 / 38 | 1 | 869 | 6 |
| CIeaD | 200 / 312 | 190 / 190 | 1.379 | 4.896 | 45 |
| Myco | 51 / 51 | 51 / 51 | 1.017 | 1.275 | 6 |
| MFSA | 40 / 79 | 40 / 48 | 461 | — | — |

La cota de **319/334 consultas y 327/522 vistas** se basa en el aducto leído por la implementación original de NPLinker, condicionado a obtener sus artefactos. En los cuatro paneles las vistas compatibles son `[M+H]+`. El código también define los desplazamientos para `[M+Na]+`, `[M+K]+` y `[M+H-H2O]+`. Las 195 vistas `[M-H]-` exigen al menos otro modelo y validación separada de polaridad. Los grupos de Exp38 examinados son los 68 grupos con candidatos del congelado de Exp42, 2.892 propuestas contando repeticiones dentro de panel. Tres paneles tienen 7.301 filas con candidatos de .531. [Censo](preflight.json) · [Desplazamientos de NPLinker](upstream/spectrum.py)

El depósito contiene 4.138 accesiones y huellas alineadas fila por fila, con **2.916 conectividades InChIKey14**. El train oficial incluye 2.909, un 99,76 %. Ninguna de las 334 verdades, de las seis verdades novedosas generadas en Exp36 y ausentes del top 25 .531, ni de las conectividades de Exp38 en el congelado de Exp42 figura en esos GNPS históricos o en el train oficial. Exp36 generó también una séptima identidad novedosa para la fuente que .531 ya situaba tercera. La auditoría usa InChIKey14 sin canonización tautómera y accede a las etiquetas únicamente para contar solape de identidad. Los resultados históricos de Exp19 constituyen una comparación disponible de otro mecanismo, con `ΔMRR@25` de +0,03295, +0,01061 y +0,00959 en Rypar, CIeaD y Myco, respectivamente. Exp19 rescató una entrada al top 25 en Rypar y cero en los otros dos paneles. La comparación pareada con IOKR queda sin medir. [Censo](preflight.json) · [Protocolo y resultados de Exp19](../exp19/)

## Coste y condición para reabrir

Una Gram de 4.138² dobles pesa 130,6 MiB. Las 24 ocupan 3,06 GiB en memoria y 6,08 GB como texto. Con NPLinker son 1.353.126 pares vista–referencia para las 327 vistas compatibles. Reconstruir dos Gram a partir de picos exigiría 8.563.591 pares de entrenamiento antes de contar cada término de fragmento y pérdida. El artículo mide 42 s de entrenamiento lineal y 1 min 15 s de predicción sobre 625 consultas, excluyendo árboles, kernels y huellas. El cuello de botella medido aquí es la disponibilidad de los insumos bibliográficos. [Censo y tamaños](preflight.json) · [Tabla de tiempos de ISMB](https://academic.oup.com/bioinformatics/article/32/12/i28/2288626)

La prueba prospectiva queda condicionada a recuperar los insumos originales verificables de NPLinker o un generador reproducible de los kernels de CSI:IOKR. Una comprobación de paridad reconstruiría primero filas históricas conocidas. La evaluación conservaría las mismas ventanas y candidatos completos por brazo, con espectro real, donante barajado fijo y ocurrencia fija, una predicción sellada antes del cruce con etiquetas, y rangos medios para empates. Un nuevo ajuste con otros espectros o con una selección de masas distinta mediría otro modelo entrenado.

## Reproducción en CPU

Con Python y las dependencias locales NumPy, SciPy, Numba, PyArrow y RDKit, desde la raíz CASMI. `fetch.py` solo descarga metadatos y cuatro miembros pequeños.

```powershell
python exp45/fetch.py
python exp45/check_novel.py
python exp45/audit.py --train 'C:/Users/MSI/Documents/Codex/Proyectos/casmi26-molecule-id/data/train.parquet'
```
