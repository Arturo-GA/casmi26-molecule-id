# Exp79. RRC2 local y reanudable

El self-test original reprodujo las 24 puntuaciones en CPU, con error máximo de 4,45 × 10⁻⁷. Se usan los tres checkpoints y el código del paquete sellado. Las reglas de cabeza y cola del experimento se fijan por separado del aplicador S1, que el paquete no incluye. [Protocolo](PROTOCOL.md) · [Self-test](selftest.json)

Desde la raíz del workspace, `run.py all` valida el modelo, congela el inventario, puntúa por consulta y evalúa después de sellar la última lista. El proceso toma un bloqueo exclusivo. Los recibos de `per_query` permiten reanudar sin puntuar de nuevo las consultas ya completas, siempre que coincidan los hashes de código, modelo e inventario. En modo `smoke` solo hace el self-test y puntúa hasta dos consultas nuevas. Las celdas `actual` y `donor` se calculan juntas por identidad. Los universos Exp77 top 100 y top 250 se informan aparte como una prueba retrospectiva con n=1.

```powershell
& 'C:/Users/MSI/Documents/Codex/Proyectos/casmi26-molecule-id/.venv/Scripts/python.exe' -B exp79/run.py all
```

La última fase imprime ΔMRR@25 por panel y brazo. Los entregables evaluados quedan en `exp79/results.json` y `exp79/paired.csv`, y el supervisor puede comprobar el sello previo en `exp79/prediction_freeze.json`.

El humo fijó 336 casos y completó dos consultas CIeaD con sus donantes. Tardaron 0,31 s y 0,52 s para 37 y 38 estructuras. En las 334 consultas de los paneles principales, la mediana fue de 39 estructuras y el máximo de 50. El bloqueo quedó libre para continuar desde los dos recibos existentes. [Inventario ciego](schedule.json)
