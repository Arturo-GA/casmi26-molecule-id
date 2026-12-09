# Exp50. SpecBridge

`Dsadd4/SpecBridge_document` es un fork público de `pietroluigiwilli/SpecBridge_fork`. El README identifica el modelo y el preprint como obra de Yinkai Wang, Yan Zhou Chen, Xiaohui Chen, Li-Ping Liu y Soha Hassoun. La comparación se refiere a estos pesos publicados. El perfil y su fork no vinculan el modelo con un envío de SpectraAI. [Fork auditado, revisión d47429b](https://github.com/Dsadd4/SpecBridge_document/tree/d47429b6b6b650180da20faec698774e6a0df0ba) · [Fork padre](https://github.com/pietroluigiwilli/SpecBridge_fork) · [Preprint arXiv:2601.17204](https://arxiv.org/abs/2601.17204)

La API pública de GitHub devolvió `404` para el repositorio indicado por el preprint, `HassounLab/SpecBridge`. El fork de Dsadd4 muestra cero tags y releases, y carece de una licencia propia a nivel de repositorio. El Hub de pesos `Spony/SpecBridge` devolvió `401` para el listado y el archivo. El depósito enlazado por la publicación sí sirvió el checkpoint y el MGF de forma anónima, incluida la descarga completa. El registro etiqueta el depósito como MIT. ChemBERTa declara Apache 2.0 y el subproyecto del código DreaMS incluye su propia licencia MIT. El permiso de ejecutar localmente los pesos publicados y la admisibilidad de redistribuir toda la implementación o usarla en un envío tienen alcances distintos. [Depósito Zenodo](https://doi.org/10.5281/zenodo.18357418) · [ChemBERTa](https://huggingface.co/Derify/ChemBERTa_augmented_pubchem_13m/tree/2da3150903b33f2a9f65aa06c867e5d32256adb5) · [DreaMS](https://doi.org/10.5281/zenodo.10997887)

Entre los repositorios públicos de Dsadd4, el otro recurso pertinente para SpecBridge es `MS-mol`, un índice de literatura y recursos. `MassSpecGym-MAGMA-annotation` genera anotaciones MAGMa y no publica el adaptador. El listado público de modelos y datasets de Dsadd4 en Hugging Face no produjo coincidencias de SpecBridge. UltraMS se evalúa por separado. [Índice MS-mol](https://github.com/Dsadd4/MS-mol) · [Anotaciones MAGMa](https://github.com/Dsadd4/MassSpecGym-MAGMA-annotation)

El checkpoint corresponde al paso 1.200 entrenado en `train` de MassSpecGym, con 8 bloques de mapper y ChemBERTa de 13 millones de SMILES. El MGF publicado contiene 194.119 espectros de entrenamiento, 19.429 de validación y 17.556 de prueba. El fold de entrenamiento contiene 25.046 SMILES distintos, 166.479 espectros `[M+H]+` y 27.640 `[M+Na]+`. El preentrenamiento de DreaMS y ChemBERTa tiene fuentes más amplias. El control de solapamiento del piloto documenta específicamente el entrenamiento del adaptador. [Protocolo sellado](PROTOCOL.md)

## Resultados externos

El piloto restauró los 231 tensores del checkpoint original y puntuó en CPU 273 de 294 consultas. Se verificó una consulta de cada panel contra la API del notebook publicado, con diferencia máxima de coseno de 1,79 × 10⁻⁷. El cruce de las identidades oficiales y la conectividad de los SMILES del MGF no encontró identidades del panel en el fold de entrenamiento del adaptador. [Sellado de rankings](blind_freeze.json) · [Evaluación con etiquetas](results.json)

| Panel | Consultas puntuadas | Verdad en unión de candidatos | Top 1 SpecBridge / donante | ΔMRR del acuerdo con ISDB frente a Exp19 |
| --- | ---: | ---: | ---: | ---: |
| Rypar | 32 | 20 | 0 / 0 | 0 |
| CIeaD | 190 | 160 | 6 / 5 | −0,00419 |
| Myco | 51 | 42 | 8 / 6 | 0 |

Promover el líder de SpecBridge directamente sobre Exp19 dio ΔMRR de −0,12265, −0,17370 y −0,04307. Con acuerdo de ISDB no hubo rescates ni pérdidas de top 25. En CIeaD el acuerdo perdió un puesto uno y en Myco conservó el líder que Exp19 ya recuperaba. Esta comparación usa la promoción de cabeza de Exp19 según el protocolo del piloto. La prueba adicional usa como comparador la composición fija de Exp49, con las listas Exp19 cabeza y cola de esa experiencia.

## Voto adicional sobre Exp49

Se conservó el universo de Exp49, su peso fijo de 0,7 por familia, el voto logarítmico top 10 y su política de selección. Se probó el mismo peso para SpecBridge real y donante, y la sustitución de la columna DreaMS como ablación de su relación por preentrenamiento compartido. Se verificó primero el rango de la política fija para las 294 consultas frente a `exp49/paired.csv`. [Listas ciegas y recibo](exp49_freeze.json) · [Evaluación de la ablación](exp49_results.json)

| Variante | ΔMRR Rypar / CIeaD / Myco | Ganancias y pérdidas de top 25 |
| --- | --- | --- |
| Añadir SpecBridge | 0 / −0,00250 / 0 | 0 ganancias, 0 pérdidas |
| Añadir donante | 0 / −0,00020 / 0 | 0 ganancias, 1 pérdida en CIeaD |
| Sustituir DreaMS por SpecBridge | 0 / −0,00230 / 0 | 1 ganancia en CIeaD, 0 pérdidas |
| Sustituir DreaMS por donante | 0 / −0,00020 / −0,01307 | 0 ganancias, 1 pérdida en CIeaD |

La sustitución recupera una identidad en la cola de CIeaD y pierde un primer puesto. La adición también pierde ese primer puesto, sin recuperar ninguna identidad. La suma fija de evidencia mantiene el mismo resultado o reduce MRR en los tres paneles.

En el entorno local de CASMI, las dependencias adicionales se instalan solo en `site/` (`transformers==4.56.2` y `pyteomics==4.7.5`). Se usa el checkout de código fijado en `source/`, la configuración y los archivos de tokenizer de la revisión ChemBERTa enlazada, los pesos oficiales guardados en `weights/` y el MGF verificado con los MD5 publicados. La inferencia usa HF en modo offline y no requiere cargar espectros en servicios externos.

```powershell
python -B exp50/specbridge/checkpoint_metadata.py
python -B exp50/specbridge/pilot.py prepare
python -B exp50/specbridge/pilot.py score --device cpu --threads 8
python -B exp50/specbridge/evaluate.py
python -B exp50/specbridge/exp49_ablation.py
```
