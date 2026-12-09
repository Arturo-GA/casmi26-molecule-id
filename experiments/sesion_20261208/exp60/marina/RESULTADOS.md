# Exp60. MARINA con MS/MS medido, ensayo local

La inserción de MARINA no recuperó ninguna omisión. En los 294 casos comparables con Exp19 cambió 254 listas y desplazó un acierto, Erinacine B en Myco. El MRR@25 conjunto cayó 0,000136. El control donante cambió 231 listas, desplazó además Aspidin BB en CIeaD y cayó 0,000272. En MFSA hubo 17 inserciones reales y ocho del donante, sin efectos sobre el control Full1 local. [Resultados oficiales](results/evaluation.json) · [Protocolo](PROTOCOL.md) · [Predicciones congeladas](results/freeze.json).

| Panel | Consultas | MRR@25 comparador | Inserciones real / donante | ΔMRR@25 real | ΔMRR@25 donante |
|---|---:|---:|---:|---:|---:|
| Rypar | 43 | 0,315402 | 43 / 34 | 0 | 0 |
| CIeaD | 200 | 0,465889 | 168 / 162 | 0 | −0,000200 |
| Myco | 51 | 0,357639 | 43 / 35 | −0,000784 | −0,000784 |
| MFSA, Full1 local | 40 | 0,390774 | 17 / 8 | 0 | 0 |

## Qué distingue el ordenamiento puro

Sobre las mismas candidatas y las 273 consultas con donante, el coseno de MARINA sin prior de rango obtuvo MRR@25 **0,170800** con picos propios y **0,051158** con picos donados. El comparador heterogéneo alcanzó 0,435267 en ese mismo subconjunto. Los cuatro paneles favorecieron los picos propios. En Rypar, CIeaD, Myco y MFSA, los MRR pareados real y donante fueron respectivamente 0,041457/0,006718, 0,157432/0,034426, 0,266021/0,047624 y 0,311216/0,244808. La candidatura se mantuvo fija por consulta y el donante se eligió por aductos y cercanía de masa. [Rangos y respuestas](results/evaluation.json).

| Subgrupo con donante | n | Top 25 propio / donante | MRR@25 propio | MRR@25 donante |
|---|---:|---:|---:|---:|
| Todos | 273 | 147 / 91 | 0,170800 | 0,051158 |
| Estructura en train MARINA | 203 | 120 / 70 | 0,181768 | 0,054216 |
| Estructura fuera de train MARINA | 70 | 27 / 21 | 0,138992 | 0,042289 |
| Estructura sin coincidencia en el catálogo auditado | 29 | 4 / 2 | 0,050161 | 0,008333 |

Las diferencias sobre los dos últimos subgrupos muestran señal que persiste al excluir la exposición supervisada de la identidad. El ordenamiento puro recuperó ocho omisiones del comparador en total, seis con identidad en train y dos en el test de MARINA. Fueron Linderene acetate en el puesto 19 de CIeaD y Aspyrone en el 9 de Myco. Ambas estaban en el catálogo de recuperación. El donante puro también recuperó ocho omisiones, tres de ellas en común con el brazo real. La selección congelada de una única candidata no capturó ninguna de esas recuperaciones. [CIeaD](results/ciead_paired.csv) · [Myco](results/myco_paired.csv).

## Exposición por identidad y reproducibilidad

De 334 estructuras verdaderas, 239 coinciden con train MARINA, 17 con validación, 30 con test y dos solo con el catálogo de recuperación. Las 46 restantes carecen de coincidencia en la búsqueda estructural utilizada. Los conteos train por panel son 22/43 Rypar, 155/200 CIeaD, 37/51 Myco y 25/40 MFSA. Los 490.003 SMILES de `structures.parquet` están en `retrieval.parquet`, pero los índices posicionales solo coinciden en dos casos. El cruce usó SMILES canónicos y la clave métrica entre formas de igual composición y masa compatible. La categoría sin coincidencia no descarta una forma química fuera de esa ventana. La exposición mide pertenencia de la estructura al split supervisado. El banco de entrenamiento incluye espectros simulados y omite MS/MS para las estructuras NIST23 excluidas por los autores, por lo que esta auditoría no acredita que cada identidad de train haya aportado un espectro ni que haya aparecido el espectro experimental. [Manifiesto de datos](assets/manifest.json) · [Procedencia de MARINA-DB](../../research_wide/leaders_1208/forum/MARINA.md).

Se verificó el seed 0 `f995e50f0f8a5004ca4b4d13894b8c5974f0b06e8101504ef2467ff0b76d9b5e`, se cargó con `torch.load(weights_only=True)` y se validaron todas las claves con `strict=True`. El adaptador ejecuta la inicialización y el `forward` publicados bajo `torch.nn.Module`; las rutinas de entrenamiento de Lightning se omitieron. El vocabulario admite solo primitivas de pickle y la huella recalculada y la masa coincidieron con una muestra de 64 filas del banco. Se generaron 334 huellas de 16.384 valores con un pico de memoria GPU de 530.483.200 bytes. Las predicciones reales y donantes de los cuatro paneles se congelaron antes de medir el resultado. [Modelo e insumos](assets/manifest.json) · [Código de inferencia](model.py) · [Resultados sellados](results/freeze.json).

El código upstream es MIT y los datos y pesos CC BY-NC 4.0. ICEBERG entrenado en NIST23 generó los MS/MS supervisados de la publicación. El checkpoint se evaluó exclusivamente en local y quedó fuera de los notebooks y envíos de premio. [README de procedencia](../../research_wide/leaders_1208/forum/marina_meta/MARINA-DB.zip__README.md) · [Depósito](https://doi.org/10.5281/zenodo.23467495).
