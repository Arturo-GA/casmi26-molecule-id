# Exp47 · IOKR ajustado sobre estándares NIHNP

La señal de IOKR se transfirió parcialmente a los paneles externos. El brazo real batió a ambos negativos y dejó primero a **daphneodorin F** entre 106 estructuras generadas de Exp38. Su margen quedó por debajo de la compuerta preespecificada. La promoción a primer puesto redujo MRR@25 en los tres replays de `.531` y la regla de inserción se abstuvo en los tres.

## Validación por esqueleto

El ajuste usó 2.285 identidades únicas, con 4.044 escaneos protonados de 1.407 estructuras y 4.047 escaneos desprotonados de 1.535 estructuras. Cada estructura aporta un vector por polaridad. Los folds por esqueleto impiden compartir la identidad o su esqueleto genérico entre entrenamiento y validación. La validación confronta la verdad con 24 distractores de masa cercana del mismo fold. El mayor desvío de masa por ventana tiene una mediana por fold entre aproximadamente 17 y 20 Da en polaridad positiva. Es un diagnóstico interno de aprendizaje con distractores aproximados. [Validación fijada](run/validation.json) · [Estándares experimentales MSnLib](https://doi.org/10.1038/s41592-025-02813-0) · [Zenodo, versión 8](https://doi.org/10.5281/zenodo.21105617)

| Brazo | Top 1 de 2.942 entradas estructura/polaridad | MRR@25 |
|---|---:|---:|
| IOKR, λ = 0,10 | 1.373 | 0,6154 |
| IOKR, λ = 0,01 | 1.324 | 0,5998 |
| Vecino espectral | 1.227 | 0,5639 |
| Etiquetas permutadas por masa, λ = 0,10 | 133 | 0,1621 |

Ambas polaridades presentan el mismo orden de métodos. El `λ = 0,10` seleccionado dio MRR@25 de 0,6203 y 0,6109 para protonados y desprotonados, respectivamente. IOKR combina referencias espectrales mediante la regresión por kernels y usa una huella calculada para cada candidato. [Formulación de IOKR](https://doi.org/10.1093/bioinformatics/btw246) · [Representación, decisión y negativos preespecificados](PROTOCOL.md)

## Transferencia a `.531`

| Panel | Consultas puntuadas | MRR@25 `.531` | ΔMRR@25 promoción IOKR | Top 1 ganados / perdidos | ΔMRR@25 Exp19 |
|---|---:|---:|---:|---:|---:|
| Rypar | 22/43 | 0,28246 | −0,01938 | 0 / 1 | +0,03295 |
| CIeaD | 199/200 | 0,45487 | −0,02975 | 4 / 13 | +0,01061 |
| Myco | 49/51 | 0,34727 | −0,01604 | 0 / 1 | +0,00959 |

IOKR cambió 8, 45 y 10 listas con su política de promoción, respectivamente. En el top 25 no hubo altas ni bajas. El brazo de inserción no superó las compuertas en ninguno de los tres paneles. Las ventanas de expansión escogidas contenían las mismas 222 verdades que `.531` en total. El brazo Exp36 se limita a las propuestas ganadoras congeladas, así que no prueba sus seis verdades representables en el espacio combinatorio. El mínimo de cinco picos dejó fuera 51/80 vistas Rypar, 1/312 CIeaD y 2/51 Myco. La auditoría final comprobó cero coincidencias de verdad con las claves métricas del entrenamiento. [Resultados](run/results.json) · [Exp19](../exp19/results/)

El reordenamiento diagnóstico sin respaldo de `.531` funciona como comparación de señal en ventanas idénticas. Las abstenciones puntúan cero en todos los brazos. El vecino espectral supera a IOKR en Myco.

| Panel | IOKR real | Donante de masa cercana | Etiquetas permutadas por masa | Vecino espectral |
|---|---:|---:|---:|---:|
| Rypar | 0,10111 | 0,05548 | 0,04859 | 0,05012 |
| CIeaD | 0,22429 | 0,12581 | 0,10756 | 0,17535 |
| Myco | 0,09782 | 0,07332 | 0,05268 | 0,12496 |
| MFSA | 0,03542 | 0,00540 | 0,00917 | 0,01361 |

## Primera posición en una ventana de estructuras generadas

En MFSA las 79 vistas superaron el filtro espectral. Exp38 aportó candidatos en 20 de 40 consultas y las ventanas con evidencia retenidas por Exp42 contienen la verdad en tres. El censo de masa Exp38 había encontrado siete antes de esa selección. Se compara sobre las ventanas retenidas, sin un replay `.531` para MFSA. [Rangos emparejados MFSA](run/mfsa_paired.csv) · [Censo Exp38](../exp38/RESULTADOS.md) · [Congelado de ventanas Exp42](../exp42/ice/inputs_freeze.json)

| Verdad | Ventana | IOKR real | Donante | Permutado | Vecino |
|---|---:|---:|---:|---:|---:|
| Daphneodorin F | 106 | **1** | 57 | 10 | 9 |
| Daphneodorin G | 16 | 4 | 8 | 6 | 3 |
| Daphneodorin D | 88 | 6 | 11 | 10 | 10 |

Daphneodorin F fue un líder único, con diferencia de **0,00194** respecto al segundo puntaje, por debajo del mínimo **0,01**. Es un acierto diagnóstico sobre una conectividad inédita para el ajuste. Este subconjunto de tres verdades permite comprobar el mecanismo, con alcance insuficiente para estimar una ganancia estable.

## Reproducción

`blind.py` valida los archivos fuente, ajusta IOKR y genera predicciones sin acceder a las etiquetas externas. `evaluate.py` comprueba los hashes del sello y solo entonces las abre para cruzar identidades y contar rangos. La ejecución usa NumPy 2.5.5, SciPy 1.18.1, RDKit 2026.03.3 y PyArrow 25.0.1. El control de coherencia comprobó simetría y diagonal unidad del kernel espectral, Tanimoto al cuadrado, agrupación de esqueletos y rangos medios en empates.

El ajuste, la validación y las predicciones de los cuatro paneles tardaron **337 segundos** en CPU. SHA-256 del sello `88ea966603253fa28becf92e4e23b9f3d9f5910f678ce5b78256d4cc8b39c93f`. [Sello de entradas](run/inputs_freeze.json) · [Sello de predicciones](run/prediction_freeze.json)

```powershell
python -B -u exp47/blind.py
python -B -u exp47/evaluate.py
```
