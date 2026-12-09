# Exp53 · FRNet sobre `.531` nativo

El brazo protegido aumentó el MRR@25 promedio de **0,41099 a 0,42799** sobre 294 consultas de los tres replays para un total de **+0,01701** (intervalo bootstrap pareado 95 % **+0,00340 a +0,03118**). Cambió 25 listas, con ocho primeros puestos netos adicionales y cero entradas o pérdidas del top 25. Estos paneles ya se usaron para estudiar la política de Exp53 sobre otro comparador. La estimación es de transferencia a la base nativa, con los umbrales fijados. [Censo nativo y controles](native/results.json) · [Sello nativo](native/prediction_freeze.json)

| Panel | Cambios | Top 1 ganados / perdidos | ΔMRR@25 observado | ΔMRR@25 donante |
|---|---:|---:|---:|---:|
| Rypar (43) | 0 | 0 / 0 | 0 | 0 |
| CIeaD (200) | 21 | 9 / 3 | +0,01917 | +0,01500 |
| Myco (51) | 4 | 2 / 0 | +0,02288 | −0,00980 |

Se reutilizaron 426 decisiones por brazo-consulta con los primeros SMILES idénticos y se recalcularon 38. Las protecciones de similitud de biblioteca y cambio de líder previo cubren 19, 42 y 1 consultas, respectivamente. El donante conserva parte de la señal en CIeaD, donde la regla también usa estructura, ocurrencia y posición basal. Myco mostró la diferencia más clara frente a ese control. El exceso ponderado del espectro real respecto del donante fue +0,00850 (intervalo bootstrap pareado 95 % −0,00170 a +0,01984, 5.000 repeticiones, semilla 53).

## Paquete y paridad

El notebook conserva las 41 celdas originales y agrega una celda offline. Usa el mismo archivo FRNet, tabla de conocimiento y digest de imagen que los recursos adjuntos, sin entradas de Exp19, MIST ni archivos de panel. La nueva celda solo reescribe el CSV después de completar la regla y verificar la vuelta por el parser. Termina su fase de puntuación a los 535 minutos de sesión, antes del máximo de 9 h. [Protocolo](PROTOCOL.md) · [Sello del paquete](package_freeze.json) · [Paridad](verification.json)

La prueba local ejecutó el adaptador empaquetado con 17 casos de los replays y verificó sus decisiones contra el resultado nativo congelado. El smoke visible evaluó los formatos y puntajes en seis espectros y conservó las 400 filas del CSV de formato byte por byte. El hilo oficial del 17 de octubre admite datos externos abiertos con cláusula no comercial y mantiene excluidos materiales propietarios. La capa usa los activos que el comparador ya montaba. [Confirmación del organizador](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/750330)

## Versión privada

Kaggle asignó al título el slug `jarturo/casmi26-0-531-native-frnet-head`, versión 1. [Notebook privado](https://www.kaggle.com/code/jarturo/casmi26-0-531-native-frnet-head) · [Recibo de commit](kaggle_push.log)
