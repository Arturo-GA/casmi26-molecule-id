# Exp51 · UltraMS congelado con cabeza Morgan

La promoción de UltraMS con la cabeza NIHNP **redujo MRR@25 en los tres replays `.531`** y produjo cero rescates. Como ranking independiente en las ventanas ampliadas, superó al donante y a las etiquetas permutadas en los cuatro paneles. El método obtuvo su mejor resultado relativo en Myco, donde superó a IOKR, y su peor brecha frente a IOKR en CIeaD. [Evaluación sellada](run/results.json)

El estudio usa el checkpoint contrastivo público de UltraMS y una cabeza entrenada exclusivamente con espectros NIHNP. Se preservaron las 2.285 identidades, 2.942 combinaciones identidad/polaridad y cuatro particiones por esqueleto de Exp47. Elegí un escaneo por identidad/polaridad, el de mayor número de picos admisibles con desempate determinista. Exp47 representa la misma identidad con su centroide de espectros. Esta diferencia de agregación acompaña la comparación entre ambos métodos. [Protocolo](PROTOCOL.md) · [Exp47](../../exp47/RESULTADOS.md)

El extractor oficial del benchmark aplica `projection(cls)` como representación contrastiva. Su código vuelve a entrenar la cabeza de huellas. El checkpoint adicional contiene tensores de una cabeza previa, pero el ensayo local encontró órdenes diferentes al conectarla al CLS crudo o proyectado. Para evitar esa ambigüedad, el entrenamiento de Exp51 no usa la cabeza incluida y escoge la representación en NIHNP. La paridad de padding se comprobó por separado con dos espectros de distinta longitud. El error máximo entre inferencia individual y por lote fue inferior a `9e-8` para ambas representaciones. [Fuente del extractor](https://github.com/Dsadd4/UltraMS/blob/01fb79f81465d2637600292052408ad00d1aa33a/benchmarks/molecular_identification/source_code/original/nplib1_contrastive_fingerprint.py) · [Auditoría de repositorios y discusiones](../../research_wide/leaders_1208/github_discussions/INFORME.md)

## Selección por esqueleto

| Representación y modelo | MRR@25 | Top 1 de 2.942 |
|---|---:|---:|
| CLS crudo, ridge λ = 0,10 | **0,5411** | 1.122 |
| CLS proyectado, ridge λ = 0,10 | 0,5294 | 1.082 |
| CLS crudo, vecino espectral | 0,5009 | 1.029 |
| CLS crudo, ridge λ = 1 | 0,4834 | 930 |
| CLS proyectado, ridge λ = 1 | 0,4727 | 893 |
| CLS crudo, etiquetas permutadas λ = 0,10 | 0,1632 | 140 |
| IOKR Exp47, λ = 0,10 | 0,6154 | 1.373 |

La selección preespecificada activa **CLS crudo con λ = 0,10**. El ganador corresponde a la validación por esqueleto, con distractores retenidos de masa aproximada. [Validación de UltraMS](run/validation_cache.json) · [Validación IOKR](../../exp47/run/validation.json)

## Comparación sobre las mismas ventanas externas

| Panel | Consultas puntuadas | UltraMS | IOKR Exp47 | Donante UltraMS | Etiquetas permutadas | Vecino UltraMS |
|---|---:|---:|---:|---:|---:|---:|
| Rypar | 22/43 | 0,10431 | 0,10111 | 0,05334 | 0,08107 | 0,08305 |
| CIeaD | 199/200 | 0,15389 | 0,22429 | 0,11505 | 0,11475 | 0,15466 |
| Myco | 49/51 | 0,12098 | 0,09782 | 0,06961 | 0,07071 | 0,11345 |
| MFSA | 20/40 | 0,01339 | 0,03542 | 0,00528 | 0,00521 | 0,02917 |

Las cifras son MRR@25 del reordenamiento diagnóstico, con cero para abstenciones. MFSA contiene 79 vistas aptas pero solo 20 consultas con candidatos en Exp38/42. Las verdades generadas daphneodorin D, F y G quedaron en puestos **7, 7 y 4**, respectivamente. IOKR obtuvo **6, 1 y 4**; el vecino UltraMS obtuvo **1, 81,5 y 6**. Ningún resultado MFSA se suma a un replay de `.531`. [Diagnóstico MFSA](run/mfsa_paired.csv) · [Comparación IOKR](../../exp47/run/results.json)

| Panel | Listas promovidas | Top 1 ganados / perdidos | ΔMRR@25 UltraMS | ΔMRR@25 IOKR | ΔMRR@25 Exp19 |
|---|---:|---:|---:|---:|---:|
| Rypar | 2 | 0 / 1 | −0,01163 | −0,01938 | +0,03295 |
| CIeaD | 22 | 1 / 7 | −0,01792 | −0,02975 | +0,01061 |
| Myco | 10 | 0 / 2 | −0,02498 | −0,01604 | +0,00959 |

Las ventanas ampliadas de los tres replays contenían las mismas 222 verdades que el top 25 de `.531`. El brazo de inserción cambió una lista CIeaD con un candidato incorrecto y dejó el MRR intacto. La comparación de Exp19 corresponde a sus políticas de simuladores y parte del mismo replay. [Resultados completos](run/results.json) · [Exp19](../../exp19/results/)

El diagnóstico retrospectivo con DreaMS de Exp49 usa la intersección de candidatos que ambos puntuaron dentro de `.531`. En 238 consultas con líder único en ambos brazos hubo 27 aciertos exclusivos de UltraMS, 26 exclusivos de DreaMS y 6 comunes. La ventana independiente DreaMS ya contiene 7 verdades omitidas por `.531` en CIeaD y 2 en Myco que faltan del espacio ampliado usado por UltraMS. Este recuento identifica diferencias de ranking y de cobertura, sin estimar el resultado de una fusión. [Cruce post hoc](exp49_overlap_posthoc.json)

## Reproducción

Los pesos y las ruedas descargados y comprobados se conservan en `research_wide/leaders_1208/github_discussions/ultrams`. Se requieren PyTorch, NumPy, SciPy, PyArrow y RDKit. El encoder fuerza la carga `weights_only` y el modo Hugging Face offline. Los sellos verifican qué representaciones, ventanas y parámetros entraron antes del acceso a las etiquetas de los cuatro paneles. La exposición a fuentes públicas durante el preentrenamiento del encoder queda sin auditar.

El encoder procesó 2.942 espectros NIHNP y 468 vistas externas. Su fase completa tardó 322 s en CPU. La preparación paralela de candidatos tardó 386 s. Con los embeddings, ventanas y validación en caché, el ajuste final y la puntuación externa tardaron 3,47 s. SHA-256 del sello de predicción `017a9ba52629c9b7b4969e9fe569bf34c68594da1bf2ccbb5c784be406769f25`. [Embeddings congelados](run/embeddings_freeze.json) · [Ventanas congeladas](run/windows_freeze.json) · [Sello de predicciones](run/prediction_freeze.json)

```powershell
python -B -u exp51/ultrams/extract.py
python -B -u exp51/ultrams/score.py --windows-only
python -B -u exp51/ultrams/score.py
python -B -u exp51/ultrams/evaluate_ultrams.py
```
