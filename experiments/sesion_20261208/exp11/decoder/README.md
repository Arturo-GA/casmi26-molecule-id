# Decodificador FRIGID para huellas MIST

Este adaptador convierte matrices ciegas de huellas MIST en candidatos moleculares con FRIGID-base. Usa la revisión local de FRIGID `5adba44b643e444b5b28e54645ce8dde11df2437`, el tokenizador SAFE oficial fijado en la revisión `3d5fa0988383e898d5ac5db7cd52bf715bc37061`, y los pesos públicos del decodificador. El paquete de publicación contiene también pesos ICEBERG. El extractor solo copia el miembro `frigid_pretrained_checkpoints/DLM.ckpt`, después de verificar tamaño y MD5 del tar completo. [Código de FRIGID](https://github.com/coleygroup/FRIGID), [registro de pesos](https://zenodo.org/records/23543494), [tokenizador SAFE](https://huggingface.co/datamol-io/safe-gpt/tree/3d5fa0988383e898d5ac5db7cd52bf715bc37061).

La huella SHA-256 del miembro DLM extraído es `b6177c2d43448380aba80ff41c01461ea34ca2ca93b213986954c5afb7f0f457`. Se aplica la EMA del backbone, como en el sampler oficial. Cuando la atención cruzada es compartida, la revisión pública omite las claves de la rama adicional de huella. El adaptador aplica esa misma regla a las 120 claves obsoletas del checkpoint y exige concordancia estricta de los pesos usados. Los dos buffers de fórmula faltantes se reconstruyen con el código oficial. [Recibo de extracción](release_receipt.json).

La entrada `.npz` usa `molecule_id` y `formula` como vectores de cadenas NumPy y `probabilities` como matriz `float32 (n,4096)`. El archivo no requiere objetos serializados ni etiquetas. El decodificador binariza probabilidades con el umbral **0,187** de la configuración publicada de MassSpecGym, admite tanto la fórmula inferida como la huella Morgan de radio 2 y conserva candidatos con coincidencia exacta de composición. Ordena por Tanimoto frente a la huella MIST binarizada, usa conectividad InChI para deduplicar y emite listas vacías ante falta de estructuras válidas. La métrica oficial CASMI requiere canonicalización tautomérica adicional en el evaluador. Una fórmula inferida incorrecta impide recuperar la estructura verdadera en este brazo. El umbral del benchmark publicado se transfiere a MIST entrenado con datos reales y queda fijo en esta prueba.

El autor no distribuye NGBoost en el tar. Se eligieron 4.096 SMILES únicos de TRAIN por hash y se registraron 4.084 longitudes válidas con SAFE y su tokenizador. Por fórmula, se muestrean las longitudes de los 48 vecinos de composición más cercanos, con ponderación por distancia de recuentos, jitter entero de ±2 y límite de posición del decodificador. Esta distribución está fijada antes de las predicciones. Usa exclusivamente estructuras de TRAIN, sin consultar la identidad de ningún caso ciego. [Procedencia del prior](length_receipt.json).

## Verificación local

El preflight aislado completó 11 pasos de denoising en una RTX 5070 Ti con logits finitos `[2,13,1880]`. Usó arquitectura reducida de pesos aleatorios para comprobar importaciones, dispositivo, tokenizador y flujo de tensores. Luego se cargó el checkpoint oficial entrenado y se simularon 16 muestras para cada una de dos huellas de prueba construidas a partir de sus moléculas. De 32 intentos, 29 produjeron un SMILES y diez dieron la fórmula exacta. Se recuperaron las dos conectividades de prueba con Tanimoto 1,0. La memoria GPU asignada máxima fue 0,69 GiB y la reservada, 0,77 GiB. Estas huellas de prueba son sintéticas y la medición no estima rendimiento sobre los paneles. [Recibo del preflight](preflight_receipt.json), [candidatas del smoke entrenado](smoke_output.jsonl), [recibo del smoke](smoke_output.jsonl.receipt.json).

## Reproducción

```powershell
$py = 'C:/Users/MSI/Documents/Codex/Proyectos/casmi26-molecule-id/.venv/Scripts/python.exe'
$pip = 'exp01/competition_candidate/audit/installer/Scripts/python.exe'
$env:PIP_CACHE_DIR = Join-Path $PWD 'exp11/decoder/pip_cache'
$env:PYTHONPYCACHEPREFIX = Join-Path $PWD 'exp11/decoder/.pycache'
& $pip -m pip install --no-deps --target exp11/decoder/site -r exp11/decoder/requirements-decoder.txt
& $py exp11/decoder/prepare_environment.py
& $py exp11/decoder/length_prior.py 'C:/Users/MSI/Documents/Codex/Proyectos/casmi26-molecule-id/data/train.parquet'
& $py exp11/decoder/extract_release.py exp11/models/frigid_pretrained_checkpoints.tar.gz
& $py exp11/decoder/smoke.py
& $py exp11/decoder/decode.py exp11/decoder/smoke_input.npz exp11/decoder/smoke_output.jsonl --samples 16 --batch-size 8 --device cuda:0
& $py exp11/decoder/decode.py exp11/fingerprints/rypar.npz exp11/decoder/rypar_predictions.jsonl --samples 32
```

Las dependencias están aisladas en `decoder/site`. Se mantiene el PyTorch CUDA de la venv CASMI y se aplica el parche de importación documentado por FRIGID para SAFE 0.1.13 y Transformers 4.52.4. Las descripciones de entrada y salida se guardan en recibos de hashes separados. [Parche documentado por el autor](https://github.com/coleygroup/FRIGID/blob/5adba44b643e444b5b28e54645ce8dde11df2437/env/fix_safe_imports.sh).

El piloto con MIST MSG real-only se pausó antes de generar estructuras. Todas sus huellas compartían el mismo patrón de 36 bits activos a 0,187 en los tres paneles. Los archivos originales permanecen guardados. El piloto alternativo usa el MIST MSG aumentado publicado, con las mismas consultas y donantes de control. Su solapamiento con las cuatro millones de estructuras empleadas para la ampliación sintética es desconocido. La novedad respecto de TRAIN CASMI también deja abierto el solapamiento con las estructuras no etiquetadas usadas en el preentrenamiento de DLM. `run_pilot.py --checkpoint msg-aug` exige el recibo del smoke entrenado y 36 pares de huellas binarias distintos, con IDs y fórmulas emparejados. Genera 128 muestras por consulta, lotes de 16 y semilla 115909 en ambos brazos. `freeze_pilot.py` comprueba que las longitudes por consulta coinciden y congela las huellas de entrada y salida.

| Brazo MSG-aug | Consultas con candidatas | Intentos | Decodificaciones válidas | Dibujos con fórmula inferida exacta | Candidatas por conectividad, sumadas por consulta |
|---|---:|---:|---:|---:|---:|
| Huella de la consulta | 36/36 | 4.608 | 4.446 | 661 | 524 |
| Huella de otra consulta | 33/36 | 4.608 | 4.428 | 332 | 259 |

Ambos brazos se ejecutaron en la RTX local con un máximo de 0,89 GiB reservado. La verificación de los archivos congelados confirmó fórmulas, semillas y longitudes por consulta iguales entre brazos. El recuento de fórmulas se refiere a la fórmula inferida que entró al decodificador. La evaluación de identidad y rescates se calcula por separado con las etiquetas. [Congelación del piloto](msg-aug/pilot_freeze.json), [predicciones con huella de consulta](msg-aug/pilot_real_predictions.jsonl), [predicciones del control](msg-aug/pilot_control_predictions.jsonl).
