# claude_parallel_r35_catalogue_audit

Auditoría independiente (Claude, 2026-11-03) del catálogo y de la recuperación por masa/aducto de
R35, en paralelo a su ejecución por Codex. Encargo: `research/CLAUDE_PARALELO_R35_CATALOGO.txt`.
Proyecto en solo lectura; un hilo de CPU; sin GPU, sin Kaggle, sin descargas, sin reservas.
No se leyó ningún resultado, ranking ni predicción de R35.

| Archivo | Contenido |
|---|---|
| `HIPOTESIS_PREVIAS.txt` | 19 hipótesis y 4 predicciones registradas **antes** de abrir cualquier archivo de R35 |
| `INFORME.txt` | Informe: independencia del catálogo, masa/aducto/ppm, procedencia y licencias, PubChem, ensayo propuesto con gates, veredictos, límites, reproducción |
| `EVIDENCIA.json` | 33 afirmaciones con estado (hecho verificado / fallo confirmado / defecto menor / limitación / hipótesis), fuentes con sha256, veredictos, recomendación y todos los recuentos embebidos |
| `RESUMEN_CODEX.md` | Resumen corto para pasar a Codex: fallos confirmados, riesgos refutados, siguiente experimento con gate |

Scripts (un hilo, no imprimen estructuras, claves ni identidades) y sus salidas:

| Script | Salida | Tiempo |
|---|---|---|
| `audit_coconut_structures.py` | `counts_coconut_structures.json`, `coconut_rejected.parquet`, `train_rejected.parquet` | 501 s |
| `audit_train_precursor.py` | `counts_train_precursor.json` | 6 s |
| `audit_development_coverage.py` | `counts_development_coverage.json` | 12 s |
| `audit_window_recovery.py` | `counts_window_recovery.json` | 63 s |
| `audit_filter_gaps.py` | `counts_filter_gaps.json` | 5 s |
| `audit_pubchem_local.py` | `counts_pubchem_local.json` | 20 s |
| `build_evidencia.py` | `EVIDENCIA.json` | 10 s |

Ejecutar `audit_coconut_structures.py` primero: las tablas de rechazos las consumen los otros tres.
Órdenes completas en la sección 8 de `INFORME.txt`.

`coconut_rejected.parquet` y `train_rejected.parquet` son intermedios: listan las filas de los dos
catálogos **públicos** que no pasan los filtros de dominio, con su motivo. Contienen estructuras
públicas, nunca pares consulta-respuesta. Ningún otro archivo de esta carpeta imprime una
estructura, una clave ni una identidad (comprobado).
