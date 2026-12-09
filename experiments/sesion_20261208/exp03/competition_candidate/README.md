# Candidata local de competición

El notebook procede de la versión 1 de sanpier 0,531, ID 379153727. Sus 41 celdas conservan el contenido de la publicación original. La celda 42 se ejecuta solo tras una inferencia oficial completa. Lee `train.parquet` y `test.parquet` desde el directorio oficial que determinó la base. No añade datasets y no importa archivos del equipo local. [Publicación de sanpier](https://www.kaggle.com/code/sanpier/casmi26-lb-0-531-neural-rank-1-swap?scriptVersionId=379153727)

La celda usa el inventario original y el brazo dual. Computa los candidatos antes de editar el CSV, deduplica por la métrica oficial frente a toda la lista original y añade hasta tres identidades al final. Si un grupo empatado excede las plazas restantes, se detiene y conserva incorporaciones de rangos anteriores. Cuando la etapa se abstiene, conserva la lista de la base. Guarda mediante reemplazo atómico en `submission.csv` y conserva el orden de sus filas.

`kernel/` contiene el notebook autocontenido y los metadatos de sus dependencias públicas. `freeze.json` registra hashes, procedencia y módulos incluidos. `verification.json` documenta una ejecución local de la celda empaquetada con dos consultas sintéticas y una comparación byte por byte de la política en seis casos. La verificación local usa un CSV de base de prueba. La inferencia completa de la base en infraestructura de Kaggle queda por verificar para esta versión.

```powershell
python exp03/competition_candidate/build.py --metric <ruta-al-repo-historico>/tools/metric_key.py --kernel jarturo/casmi26-0531-conjugate-tail
python exp03/competition_candidate/verify.py
```
