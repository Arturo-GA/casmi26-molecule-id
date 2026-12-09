# Exp67. Inventario Enveda y transferencia de ENPKG

La última versión pública de MS2Mol anuncia un depósito de EnvedaDark y EnvedaKnown, pero no se pudieron verificar archivos de esos benchmarks ni de EnvedaLight. Sí se recuperaron las predicciones MS2Mol y las anotaciones CSI:FingerID del estudio *Chemical-space-estimation*. En 319 consultas protonadas, sus estructuras cubrieron siete de 75 omisiones y **ninguna de las 18 omisiones ausentes de los catálogos principales**. [Fuentes y comprobantes](FUENTES.md) · [Protocolo](PROTOCOL.md) · [Sello de predicción](prediction_freeze.json) · [Evaluación](evaluation.json)

## Transferencia desde extractos independientes

| Panel | Consultas | Omisiones de la lista precedente | Identidades en ENPKG | Omisiones en ENPKG | Omisiones fuera de catálogos principales |
|---|---:|---:|---:|---:|---:|
| Rypar | 38 | 16 | 3 | 0 | 14 |
| CIeaD | 190 | 35 | 38 | 4 | 2 |
| Myco | 51 | 11 | 1 | 1 | 2 |
| MFSA Exp29 | 40 | 13 | 5 | 2 | 0 |
| Total | 319 | 75 | 47 | 7 | 18 |

Los comparadores fueron Exp64 brazo 2 y el Full1 ampliado de MFSA, con MRR@25 conjunto de 0,425473. Hubo 12.468 candidatas acumuladas en 282 ventanas. Las siete omisiones cubiertas estaban en PubChem congelado y el pool principal. El cruce con los identificadores bruto y métrico del `train.parquet` público no detectó esos siete compuestos entre los espectros etiquetados. La exposición al entrenamiento propio de MS2Mol es desconocida por identidad. [Cruce por consulta y procedencia](evaluation.json)

| Regla de una plaza | Cambios | Rescates | Pérdidas | ΔMRR@25 | Aciertos del ranking puro en 319 | Omisiones en el top 25 puro |
|---|---:|---:|---:|---:|---:|---:|
| Full1 real | 103 | 1 | 2 | −0,000125 | 42 | 3 |
| Full1 donante | 148 | 1 | 2 | −0,000125 | 35 | 4 |
| Masa | 25 | 1 | 1 | 0 | 20 | 2 |
| Recurrencia entre taxones | 114 | 0 | 2 | −0,000251 | 36 | 3 |

Pimelea factor P2 entró en la posición 25 con Full1 real, el donante y la masa. Figuraba segunda en los tres rankings puros, entre nueve estructuras, y fue la mejor candidata que superó la condición de repetición en dos taxones en esos brazos. Procedía de dos anotaciones COSMIC reproducidas en la tabla híbrida, sin propuesta en la tabla MS2Mol pura. Full1 real y donante desplazaron a Aspidin BB y Erinacine B del puesto 25. El ranking real puro subió el MRR@25 de la ventana de 0,03692 a 0,08188 frente al donante, con más aciertos entre las identidades que el comparador ya reconocía. El brazo de inserción no obtuvo ningún rescate atribuible al espectro real. [Rangos y pérdidas](evaluation.json)

## Espectros públicos y grado de identificación

Los 454 patrones de EnvedaLight, los 226 compuestos de EnvedaDark y el nombre EnvedaKnown pertenecen al material descrito por el preprint. Los archivos que sí descargamos contienen perfiles de extractos ENPKG y predicciones. En el artículo experimental de origen hay tres aislamientos con RMN de *Pristimera indica*. Se verificaron por USI tres espectros de extracto atribuidos a pristimerina, con errores de precursor de hasta 2,22 ppm. La pristimerina ya tiene 86 espectros indexados en el train público, y zeylasteral tiene uno. En los dos casos MFSA de ENPKG, P2 y yuanhuajine, se encontraron tres USI protonados con confianza COSMIC ≥0,5. El servicio principal devolvió timeout o HTTP 504 y el espejo devolvió 522 para esos tres USI. El listado MassIVE identifica los archivos de adquisición mzML y mzXML, sin los MGF deconvolucionados asociados a esos tres números de scan. Quedó pendiente la comparación directa de esos picos con las medidas MFSA. [Trazabilidad de pristimerina](pristimera_extract_trace.json) · [Pruebas de USI MFSA](observed_controls.json) · [Espejo y listado](regional_receipts.json) · [Aislamiento y suplemento RMN](https://doi.org/10.1021/acscentsci.3c00800)
