# Exp82. FraGNNet con el repertorio fijo completo de Exp79

Exp78 tenía ocho omisiones verdaderas de la lista de partida y su selección de hasta ocho candidatas no contenía ninguna de esas verdades. Exp82 amplía el repertorio al conjunto ciego de Exp79 para medir ese cuello de botella. El control sigue siendo el brazo 2 de Exp64 en Rypar, CIeaD y Myco. [Resultado Exp78](../exp78/results.json) · [Agenda ciega Exp79](../exp79/schedule.json)

Por consulta se conservan todas las conectividades ausentes de Exp64 en `case.ice`, con peor rango empatado ICEBERG ≤25. El SMILES procede de `case.universe`, que asocia cada clave con su representación fija. Se mantiene el filtro química y masa de Exp78 a ±10 ppm y se puntúa el puesto 25 solo cuando su propia representación pasa ese filtro. Las listas más cortas conservan su orden y se abstienen de insertar. Se incluyeron todas las consultas con entrada válida, sin cuota por panel o aducto y sin mínimo de omisiones. El filtro de vistas, CE, instrumento, modo, aducto y el espectro donante son los de Exp78. Las consultas sin entrada o sin donante compatible conservan Exp64 en ambos brazos. [Preparación](prepare_inputs.py) · [Protocolo Exp78](../exp78/PROTOCOL.md)

| Panel | Consultas totales | Vista y donante válidos | Consultas puntuables | Omisiones puntuables | Comparadores de plaza 25 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rypar | 43 | 17 | 17 | 253 | 17 |
| CIeaD | 200 | 188 | 187 | 2.605 | 187 |
| Myco | 51 | 44 | 44 | 603 | 44 |
| Total | 294 | 249 | 248 | 3.461 | 248 |

De las 248 consultas puntuables, 174 son `[M+H]+` y 74 `[M-H]-`. Se programaron 3.709 pares consulta-candidata y 7.418 puntuaciones real/donante. Son 3.635 grafos distintos. Se pueden copiar 123 desde la caché validada de Exp78. El repertorio completo de Exp79 contiene 3.831 omisiones antes de exigir una vista compatible. Entre las 263 consultas con vista válida ninguna representación omitida se pierde por química o masa. [Entradas y SHA256](inputs.json)

Se emplean los pesos locales de FraGNNet, el código de inferencia y los límites de fragmentación exactos de Exp78. La regla de inserción conserva la cabeza y los primeros 24 puestos. La última plaza se reemplaza si el mejor ausente es único al nivel `1e-7`, supera a la plaza 25 por más de `1e-7` y existen scores pareados finitos para todas las candidatas solicitadas. Se usa el coseno original en bins de 0,01 Da. La licencia específica de los pesos y la procedencia exacta de entrenamiento quedan sin verificar. [Scorer congelado](../exp78/score.py) · [Auditoría de procedencia](../exp78/RESULTADOS.md)

Se sellan los recibos, ambas listas de decisión y los hashes antes de abrir las etiquetas. La evaluación distingue cinco techos medidos por verdad omitida en el repertorio fijo, en vista y masa, en el conjunto pareado, tras puntuar y con plaza 25 comparable. Informa rescates, pérdidas, cambios, MRR@25 y las identidades ganadas o perdidas en ambos brazos. Incluye las abstenciones en el denominador de 294. [Evaluación](evaluate_frozen.py)

## Ejecución autónoma en Windows

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File exp82/run_pilot.ps1 -Minutes 150 -Threads 2
```

El comando usa la `.venv` histórica y los activos ya instalados en Exp78 y Exp15. No requiere red. El límite es por ejecución y los JSON en `runs/` y los DAG sirven para reanudar con el mismo comando. El tiempo extrapolado linealmente desde el piloto de Exp78 ronda 25 minutos, sujeto al tamaño de los DAG y a carga de CPU. `run.log` muestra avances por consulta. `progress.json` distingue pendiente, parcial y completo mediante los denominadores. Al completar las 248 consultas se generan `decision_freeze.json`, `results.json` y `RESUMEN.md`. Para sellar también un corte incompleto se puede pasar `-SealPartial`, que genera artefactos independientes en `partial/` y trata las consultas pendientes como abstenciones. Por defecto, una pausa conserva las etiquetas cerradas. [Lanzador](run_pilot.ps1) · [Controlador](run_cpu.py)
