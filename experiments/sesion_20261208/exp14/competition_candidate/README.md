# Candidato privado Exp14 sobre v1

`dataset/` contiene el checkpoint público MSG-aug, un archivo de inferencia con los módulos públicos que usa la ejecución, un wheel Linux de h5py, atribución y un manifiesto SHA-256. `kernel/` contiene el notebook privado y sus metadatos locales. Conserva todas las celdas de la versión 1 de sanpier y añade una celda al final. La única fuente añadida es `jarturo/casmi26-exp14-mist-msg-aug`. El notebook mantiene la imagen original, Tesla T4 e internet desactivado. El paquete contiene únicamente fuentes e insumos de inferencia. La prueba de Rypar y sus recibos quedan fuera del dataset.

## Entrada y salida

La celda lee `COMP/test.parquet`, `ROOT/vt_lists.json` y `ROOT/submission.csv` del mismo rerun. Comprueba el hash del CSV contra `000-v66ag-proof.json`, el SHA-256 de los archivos añadidos y el tope de 25 candidatos. Un fallo del adaptador durante la inferencia conserva el CSV de v1 y registra `fallback_to_v1` en `exp14_vt50_mist_receipt.json`. Si no hay propuestas, conserva el archivo original byte por byte. Si hay inserciones, escribe un CSV de reemplazo solo después de validar su digest.

Kaggle monta los archivos del ZIP en el subdirectorio `casmi26_exp14_inference/` junto al checkpoint, los créditos y el manifiesto de la raíz del dataset v1. La celda verifica que ese subdirectorio tenga exactamente los 20 archivos esperados, coteja cada SHA-256 fijado en el notebook y repite el cotejo al copiarlos al directorio temporal. También admite el ZIP intacto, cuyo SHA-256 y miembros verifica antes de ejecutar.

MIST recibe una fórmula elegida por mayoría absoluta de las primeras cinco conectividades de la lista, con al menos un precursor protonado compatible a 10 ppm. Se codifican los espectros protonados de la consulta con masas neutras entre 157 y 500 Da y fragmentos asignables, usando hasta 10 picos y el promedio por molécula. Se puntúa la unión del CSV y VT50 dentro de esa fórmula con Morgan radio 2, 4096 bits sin quiralidad. El ganador único debe ser una conectividad ausente del CSV y competir con una conectividad del CSV. Su SMILES se inserta en el puesto cinco y desplaza el último si la lista ya tiene 25. Con menos de dos consultas codificadas se conserva la abstención del protocolo emparejado.

## Entorno offline

El paquete fija h5py 3.16.0 para CPython 3.13 y usa el wheel RDKit 2026.03.3 ya adjunto a v1. Ambos se instalan con `--no-index --no-deps` en un directorio temporal aislado. PyTorch, NumPy, pandas y PyArrow vienen de la imagen base. El código valida RDKit 2026.03.3 y el checkpoint oficial antes de cargar el modelo con `weights_only=True`. El checkpoint se coteja con SHA-256 del manifiesto oficial de MIST y MD5 de Zenodo. El SHA-256 del wheel concuerda con PyPI. El código de MIST y los pesos se publicaron bajo MIT. [Zenodo](https://zenodo.org/records/23303289) · [PyPI](https://pypi.org/project/h5py/3.16.0/) · [Código MIST](https://github.com/coleygroup/MIST/tree/48e339be6535546c87ba4f6b81a0f787c2e4ac40)

La ejecución de inferencia se prueba en Windows con la RTX local. La instalación del wheel Linux, el montaje privado y el rerun completo de Kaggle quedan por validar en Kaggle. El entrenamiento sintético de MIST puede contener conectividades de las consultas, y su solapamiento sigue sin cuantificarse. El resultado exploratorio de Rypar motivó Exp14 y su paridad verifica implementación, mientras que CIeaD y Myco prueban transferencia.

En Rypar, la inferencia local del paquete tomó 49,925 s sobre 80 espectros de 43 consultas. Codificó 36 consultas y cambió 6 listas. El CSV final y las seis propuestas reales coinciden byte por byte con los reconstruidos de la referencia congelada. El máximo observado fue de 25 candidatos.

## Repetición local

En PowerShell desde la raíz del workspace, la prueba reproduce Rypar desde sus espectros ciegos y compara las propuestas y las 43 listas finales con los archivos congelados.

```powershell
$py = 'C:/Users/MSI/Documents/Codex/Proyectos/casmi26-molecule-id/.venv/Scripts/python.exe'
& $py -B exp14/competition_candidate/build.py
& $py -B exp14/competition_candidate/check_mount.py
& $py -B exp14/competition_candidate/check_rypar.py cuda:0
```

`build.py` regenera el notebook con el dataset v1 en solo lectura. `check_mount.py` prueba el mismo código de carga con el montaje expandido de Kaggle, el ZIP local y una copia con un miembro alterado. El recibo queda en `mount_parity.json`.

Para otras adquisiciones, usa parquet con `molecule_id`, `spectrum_id`, `adduct`, `precursor_mz`, `instrument_type`, `ms2_mzs` y `ms2_normalized_intensities`. El CSV debe tener esos mismos IDs una vez por molécula y las columnas `molecule_id,smiles`. Si el parquet contiene un subconjunto, filtra a sus IDs tanto el CSV como el JSON VT.

```powershell
$artifact = (Resolve-Path exp14/competition_candidate/dataset).Path
$scratch = (New-Item -ItemType Directory -Force exp14/competition_candidate/replay_local).FullName
Expand-Archive -LiteralPath "$artifact/casmi26_exp14_inference.zip" -DestinationPath $scratch -Force
$env:PYTHONPATH = (Resolve-Path exp11/site).Path
& $py -B "$scratch/run_exp14.py" --query QUERY.parquet --base BASE.csv --vt VT.json `
    --checkpoint "$artifact/mist_msg_aug.ckpt" --output "$scratch/submission.csv" `
    --receipt "$scratch/receipt.json" --proposals "$scratch/proposals.csv" --device cuda:0
```
