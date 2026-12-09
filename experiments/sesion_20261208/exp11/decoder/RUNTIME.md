# Coste de 128 muestras de FRIGID por consulta

Se midió FRIGID-base con los pesos oficiales, PyTorch 2.12.0+cu130, RTX 5070 Ti local, lotes de 16 y 128 intentos por consulta. El cronómetro empieza después de cargar el modelo y cubre la generación, la decodificación SAFE y el filtro de fórmula y conectividad. Incluye el calentamiento visible en la primera consulta. Excluye la carga inicial de pesos, la inferencia MIST, la asignación de subfórmulas, los rankings y la preparación de la entrada.

| Brazo | Consultas | Tiempo total | Media por consulta | Mediana | P90 | Muestras por segundo |
|---|---:|---:|---:|---:|---:|---:|
| Huella de la consulta | 36 | 537,04 s | 14,92 s | 13,80 s | 21,84 s | 8,58 |
| Huella de otra consulta | 36 | 530,30 s | 14,73 s | 13,22 s | 21,38 s | 8,69 |

La longitud solicitada media fue 53,91 tokens en ambos brazos y el máximo de memoria de PyTorch fue 0,89 GiB reservado. Las horas de creación y última escritura del JSONL abarcaron 8 min 57 s y 8 min 50 s, consistentes con los cronómetros por consulta. La brecha aproximada entre ambos archivos fue 17 s e incluye el arranque del siguiente proceso. [Mediciones y escenarios](runtime_projection.json), [script de reproducción](runtime_projection.py).

## Rerun de Kaggle con una T4

El rerun tendría un solo brazo. El límite publicado es 9 h, sin internet. El replay .531 de Rypar registró 1,898 h al llegar al último ajuste para 43 moléculas. Ese tiempo corresponde a un replay pequeño y no estima el consumo de la base en la prueba oculta. La T4 y la RTX local anuncian 16 GB de memoria, pero difieren en arquitectura y ancho de banda. NVIDIA publica 320 GB/s para T4 y 896 GB/s para la RTX 5070 Ti. Las diferencias de hardware no predicen por sí solas el rendimiento del BERT con atención cruzada y denoising iterativo. [Límite de Kaggle](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/overview), [T4](https://www.nvidia.com/en-us/data-center/tesla-t4/), [RTX 5070 Ti](https://blogs.nvidia.com/blog/studio-ai-geforce-rtx-5070-ti-gpu-dlss/).

La tabla usa la media local combinada de 14,82 s por consulta y tres factores hipotéticos para T4. Los tiempos son solo del decodificador y mantienen la mezcla de longitudes del piloto.

| Consultas elegibles | RTX local proyectada | T4 hipotética 2× más lenta | T4 hipotética 3× más lenta | T4 hipotética 5× más lenta |
|---|---:|---:|---:|---:|
| 36 | 8,89 min | 17,79 min | 26,68 min | 44,47 min |
| 100 | 0,41 h | 0,82 h | 1,24 h | 2,06 h |
| 200 | 0,82 h | 1,65 h | 2,47 h | 4,12 h |
| 400 | 1,65 h | 3,29 h | 4,94 h | 8,24 h |

Con un margen ilustrativo de 15 min para preparación y cierre, 400 consultas requieren que la base y el resto del pipeline consuman como máximo **5,46 h**, **3,81 h** o **0,51 h** según el escenario 2×, 3× o 5×. Para 100 consultas esos límites son **7,93 h**, **7,51 h** y **6,69 h**. El total real dependerá del número de consultas elegibles, de sus longitudes, de la versión CUDA y del tiempo de la base. Con la evidencia actual, 128 intentos son plausibles para un subconjunto y quedan sin validar para todo el rerun. No se midieron T4, concurrencia de VRAM con .531, inferencia MIST en ese entorno ni carga del paquete Linux sin internet.
