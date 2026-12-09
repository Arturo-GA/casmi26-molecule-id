# ICEBERG público en RTX local

Los checkpoints reempaquetados de Kaggle reproducen bit a bit los 119 tensores de los dos checkpoints que publican los autores en `msg_all.zip`. También coinciden los hiperparámetros. La comparación cargó solo pesos y el tipo explícito que representa una ruta POSIX, sin activar la deserialización general. Esta comprobación establece la identidad de los pesos del paquete actual. La procedencia de los ocho tramos RunPod sigue sin estar acreditada. [Comprobación de pesos](public_weights_parity.json), [script](verify_public_weights.py), [publicación de los autores](https://github.com/coleygroup/ms-pred#demo).

Se tomaron 192 estructuras por SHA-256 de índice, con seis bandas de masa y representación de entradas sin espectro en el archivo histórico. Cada estructura admisible se simuló en `[M+H]+`, QTOF y 20/40/60 eV con PyTorch 2.12.0+cu130 y RDKit 2025.03.6. Tamaño de lote base de 48, reducido por el predictor conforme a la longitud del SMILES. Se utilizó una RTX 5070 Ti local.

| Masa neutra (Da) | Seleccionadas | Admisibles | Perfiles completados | Tiempo (s) |
|---|---:|---:|---:|---:|
| 0–299 | 34 | 32 | 96 | 1,09 |
| 300–499 | 62 | 60 | 180 | 2,87 |
| 500–699 | 36 | 36 | 108 | 4,04 |
| 700–899 | 24 | 24 | 72 | 2,17 |
| 900–1.199 | 20 | 20 | 60 | 6,06 |
| 1.200 o más | 16 | 16 | 48 | 10,24 |
| Total | 192 | 188 | 564 | 26,48 |

Los cuatro descartes fueron de validación previa, dos por elementos fuera del vocabulario y dos por fallo de ida y vuelta InChI. Los 564 perfiles destinados a estructuras admisibles se devolvieron. El máximo de memoria de PyTorch fue 2,22 GiB asignados y 3,31 GiB reservados. La carga inicial de pesos tomó 2,96 s. El tiempo por banda incluye validación e inferencia, después del calentamiento de CUDA. No incluye escritura del banco. El listado fijado tiene SHA-256 `f035fd83d6db4800d439a57605ad10cd80f52896d5a4e5d854429abece643e51`. [Resultados y huellas de pesos](rtx_benchmark.json), [entradas](rtx_benchmark_inputs.json), [script](benchmark_rtx.py).

Se proyectaron los tiempos por estructura de cada banda con las cantidades del manifiesto histórico. **439.238 intentos tomarían unas 10,7 horas** o unas **5,5 horas** si se reprodujera solo el subconjunto de 354.938 estructuras que ya tenía perfiles. La estimación no da por hecho que las estructuras actualmente ausentes produzcan un perfil.

| Mezcla de candidatos | 1.000 estructuras | 3.000 estructuras |
|---|---:|---:|
| Mezcla de masa del catálogo | 1,46 min | 4,38 min |
| Mezcla del catálogo por debajo de 700 Da | 0,92 min | 2,77 min |
| Solo 1.200 Da o más | 10,66 min | 31,99 min |

Estas estimaciones corresponden a la RTX local. La muestra es pequeña y los tiempos también dependen de la complejidad estructural y de cómo se forman los lotes. La estimación excluye carga y calentamiento, agregado, escritura, recuperación y cualquier uso concurrente de GPU del notebook base. No se trasladó el resultado a una T4 de Kaggle ni se inició una regeneración. [Estimaciones](rtx_estimates.json), [script](estimate_rtx.py).
