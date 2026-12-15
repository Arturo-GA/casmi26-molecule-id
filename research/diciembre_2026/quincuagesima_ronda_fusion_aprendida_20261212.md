# Ronda 50 — La fusión aprendida es la única recomendación técnicamente desbloqueada
2026-12-12 · hilo de investigación

## 1. El formato de entrada de MS-AGG no necesita espectros ni GPU

`docs/DATA_FORMAT.md` de `HassounLab/MS-AGG` (MIT) define la entrada como un archivo NPZ
leído con `allow_pickle=False`:

| Campo | Forma | Significado |
|---|---|---|
| `X` | `(N, F)` | Rasgos de candidato; `NaN` = ausente, infinito rechazado |
| `offsets` | `(Q+1,)` | Fronteras de consulta, de 0 a N, sin grupos vacíos |
| `query_ids` | `(Q,)` | Cadenas únicas no vacías |
| `candidate_keys` | `(N,)` | Claves de identidad de estructura por fila |
| `reference_keys` | `(Q,)` | Identidad verdadera, vacía para inferencia sin etiqueta |
| `feature_names` | `(F,)` | Nombres únicos en el orden de las columnas |

Es decir: **una matriz de puntajes por candidato y nada más.** No pide espectros, ni el
codificador DreaMS, ni GPU. Nuestros puntajes por canal se exportan directamente a ese
esquema. Y usa «el primer bloque del InChIKey» para la evaluación 2D, que es exactamente
nuestro InChIKey14.

Consecuencia práctica: la recomendación 1 deja de ser una idea y pasa a ser un trabajo de
tres pasos definidos.

1. Exportar los puntajes por candidato del stack al NPZ con ese esquema.
2. `msagg split --unit molecule`, luego `msagg train` con `configs/reference_pairwise.json`
   (lineal por pares), LambdaMART o YetiRank.
3. `msagg evaluate` **contra sus propias fusiones fijas sobre la misma matriz**: Z-score,
   RRF y Borda están implementadas en la herramienta.

Ese tercer paso es lo que hacía falta y no teníamos: una comparación de igual a igual entre
nuestra fusión afinada a mano y un ordenador aprendido, con **las mismas columnas, las
mismas consultas y la misma métrica**. El salto del artículo (46,98 % de Hit@1 con
LambdaMART contra 35,94 % de la mejor herramienta individual) no sirve como promesa, porque
su línea base no está fusionada; esta comparación sí serviría.

## 2. Instala en Kaggle, al contrario que los simuladores

Kaggle corre CPython 3.13. Consulta a PyPI hoy:

| Paquete | Última versión | Ruedas |
|---|---|---|
| `lightgbm` | 4.7.0 | `py3-none` (universal, sirve en cp313) |
| `catboost` | 1.2.10 | cp38-cp314, **cp313 incluida** |
| `scikit-learn` | 1.10.0 | cp312-cp315, **cp313 incluida** |

Los tres ordenadores de MS-AGG instalan en cp313. Comparar con lo que cerró la ronda 31:
**DGL llega hasta cp312**, y por eso ICEBERG 2.1 y GLACIER no se pueden instalar en el
notebook. La fusión aprendida es, de las tres recomendaciones, la única que **no tropieza
con el entorno de Kaggle**.

## 3. Una pregunta nueva de coste cero, y toca COV

El mismo documento declara la convención de valores ausentes de sus fusiones fijas:

> «RRF y Borda ordenan sólo las entradas finitas de una columna y no asignan contribución a
> las entradas ausentes. Las columnas enteramente ausentes se omiten.»
> «[En la fusión Z] un candidato enteramente ausente recibe cero.»

Pregunta para nuestra Z-RRF: cuando un candidato no tiene puntaje de simulador porque la
lista es ciega, ¿se trata como **ausente sin contribución** o como un **cero** que compite
con los puntajes presentes? No localicé la implementación en las celdas decodificadas
(`rrf` sólo aparece en `cell_02`, `cell_04` y `cell_29`, que parecen de figura y
diagnóstico), así que queda como pregunta, no como afirmación.

Por qué importa:

- Si **todos** los candidatos de una lista están ausentes en esa columna, el cero es
  uniforme y no cambia el orden. Inocuo.
- Si **sólo algunos** lo están, el cero los hunde frente a los que sí tienen puntaje. Eso
  es un **sesgo**, no una falta de información.

Las 49 listas ciegas del panel dan MRR 0,296 contra 0,447 de las cubiertas. Parte de esa
brecha podría ser convención de ausentes. Si lo es, COV está midiendo una mezcla de dos
efectos, y arreglar la convención es gratis y no depende de una corrida de Kaggle.

## 4. TIMS-Bench: dos datos antes de tocarlo

1. El repositorio se clona de `enveda/benchmarking-untargeted-metabolomics-software`, no de
   la URL que lleva el nombre TIMS-Bench. Pide **Python ≥ 3.13.5**, que coincide con
   Kaggle. Los datos están en Zenodo (10.5281/zenodo.20816379), host bloqueado en esta
   sesión; se bajan desde la PC.
2. **Aviso de cumplimiento.** Su carpeta `library_spectra/` contiene
   `nist_srm_spikein_lib.pq`, y hay un notebook `05_nist_srm_based_metrics.ipynb`. Ahí
   «NIST SRM» significa *Standard Reference Material*: una mezcla física de referencia
   medida por los propios autores, **no** la biblioteca espectral licenciada de NIST. Son
   cosas distintas, pero el nombre invita al error, y la regla del proyecto es tajante.
   Si se baja: usar **sólo** `plant_spikein_lib.pq` y no tocar ningún archivo con «nist» en
   el nombre. La decisión es de Arturo, con los hechos a la vista.

El archivo útil es `plant_spikein_lib.pq`: 45 productos naturales de planta en timsTOF
Pro2 (MSV000101619). El corte propuesto en la ronda 40 sigue en pie: no vale la pena si
quedan menos de 15 moléculas fuera de train.
