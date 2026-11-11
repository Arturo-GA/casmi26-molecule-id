# claude_parallel_r25_validation

Revisión independiente (Claude, 2026-11-02) de qué panel de isómeros cercanos se puede evaluar
sobre la base comunitaria 0,479, separando mejora incremental de generalización. Solo lectura
sobre el proyecto; R24/R25/R26 y reservas selladas no leídos.

| Archivo | Contenido |
|---|---|
| `VALIDACION_PROPUESTA.txt` | Informe: matriz por motor, dos preguntas, recuentos, propuesta E180-H, riesgos, plan de coste y parada, verificado/pendiente, reproducción, fuentes |
| `EVIDENCIA.json` | Fuentes con hashes, matriz estructurada, afirmaciones con estado, reglas de parada, todos los recuentos embebidos |
| `count_panels.py` → `counts_panels.json`, `count_panels.log` | Bibliotecas × validación de Sanpier, np-examples, enveda-180, MassSpecGym, alias (81 s) |
| `count_holdout_folds.py` → `counts_holdout_folds.json`, `count_holdout_folds.log` | Cruce con folds públicos de Gluzdov y exclusión real del FPNet fold-safe (20 s) |
| `count_scaffolds.py` → `counts_scaffolds.json` | Esqueletos por fold y hermanos de igual fórmula/esqueleto en la biblioteca (2 s) |
| `count_external_instruments.py` → `counts_external_instruments.json`, `counts_external_instruments_unexposed_raw.json`, `.log` | Instrumentos y exposición en el archivo Zenodo GNPS+MassSpecGym de la caché de R10 (24 s) |
| `build_evidencia.py` | Ensambla `EVIDENCIA.json` |

Los scripts leen tablas públicas de partición descargadas con la CLI de Kaggle (ver sección 9 del
informe); no se copiaron al repo por tamaño (`*.parquet` está ignorado). Hashes esperados en
`EVIDENCIA.json`.
