# Exp76 · Máscaras MAGMa para negativos y sodio

Los tres shards públicos contienen máscaras atómicas para espectros negativos y sodiados. La comprobación por masa en CPU recuperó más coincidencias entre máscaras y picos del mismo registro que con picos donantes. El exportado carece de correspondencia explícita pico–máscara y de aristas padre–hijo. Cerramos con una comprobación de formato y de masa. Quedan sin medir la discriminación de isómeros y la mejora sobre los replays. [Parte 1](https://www.kaggle.com/datasets/barnobarno/casmi26-magma-part-1) · [Parte 2](https://www.kaggle.com/datasets/barnobarno/casmi26-magma-part-2) · [Parte 3](https://www.kaggle.com/datasets/barnobarno/casmi26-magma-part-3-full)

## Censo de las tres partes publicadas

| Aducto | Espectros con estado OK | Identidades InChIKey14 |
|---|---:|---:|
| `[M+H]+` | 935.886 | 182.289 |
| `[M-H]-` | 335.862 | 73.512 |
| `[M+Na]+` | 96.535 | 18.351 |
| `[M+K]+` | 12.960 | 3.006 |
| `[M+NH4]+` | 39.334 | 6.615 |
| `[M+Cl]-` | 18.528 | 4.998 |

El censo comprende 1.904.706 filas de estado, con identidades disjuntas entre partes. La preparación del autor enumera cuatro partes, de las cuales pude confirmar tres publicaciones. Otras 32.301 vistas sodiadas y 13.499 desprotonadas están marcadas `no_tree`. Las 62.345 filas de formiato están marcadas como aducto no soportado. La columna `annotation_entries` cuenta registros por energía de colisión. [Censo y hashes](census.json) · [Parámetros publicados en parte 3](part3_summary.json)

## Lectura de datos y comprobación de masa

La parte 3 directa respondió a HTTP Range. El prefijo local de 4 MiB contiene 469 registros serializados distintos, 135 `[M-H]-` y 4 `[M+Na]+` entre ellos. Las 13.460 entradas de fragmento contienen solo un entero `frag` que codifica los índices de átomo. El registro conserva por separado `root_canonical_smiles`, `raw_spec`, `adduct` y `collision_energy`. Hubo máscaras múltiples en 135/135 vistas desprotonadas y 3/4 sodiadas. Otra lectura dirigida abrió tres claves HDF5 de cada uno de esos dos aductos por sus IDs públicos de train. Cuatro de 24 claves consultadas quedaron sin resolver en esa pasada, y el intento de serializar el conjunto completo encontró valores NaN. [Auditoría del prefijo](physical_audit.json) · [Registro de la lectura dirigida](part3_probe.log)

El control local conserva el orden atómico del SMILES fuente, excluye la máscara intacta del padre y subgrafos desconectados o menores de tres átomos. Compara masas monoisotópicas con desplazamientos de hasta dos H según los enlaces de frontera, ramas de aducto retenido y transferencia de carga, y tolerancia de 20 ppm. En sodio también comprueba protonación como alternativa. Cada control usa picos de otro InChIKey14 del mismo aducto y con masa neutra lo más cercana posible, a por lo menos 1 Da. Se compara la misma cantidad de picos en ambos brazos. Una máscara única es la única compatible en ese registro con estos supuestos, incluso si la misma máscara tiene varias explicaciones de carga.

| Aducto | Moléculas independientes | Vistas emparejadas | Picos / brazo | Máscara única real | Máscara única donante | Solo aducto retenido real / donante |
|---|---:|---:|---:|---:|---:|---:|
| `[M-H]-` | 20 | 135 | 3.897 | 1.044 | 83 | 191 / 20 |
| `[M+Na]+` | 2 | 4 | 48 | 8 | 3 | 3 / 1 |

99/135 donantes negativos y 4/4 sodiados están a menos de 10 Da. Las vistas repetidas se contabilizan para inspeccionar la masa y se desglosa el número de moléculas independientes. La selección del prefijo es física y no aleatoria. MAGMa selecciona las máscaras a partir de esos mismos espectros en la fuente y conserva ancestros y fragmentos hermanos. La diferencia frente al donante comprueba la interpretación del formato y la compatibilidad de masas, pero es circular como prueba de capacidad predictiva. [Artículo MAGMa](https://pmc.ncbi.nlm.nih.gov/articles/PMC4321337/) · [Selección y expansión de máscaras en el código inspeccionado](../exp01/competition_candidate/audit/src/ms_pred/magma/run_magma.py#L338)

## Decisión

La vía incremental frente a Exp26/31/33/57/59 sería transferir subgrafos debidamente atribuidos de otras moléculas con el mismo aducto y consultar picos residuales para distinguir candidatos de igual fórmula. Requiere reconstruir y filtrar la atribución de cada pico, descartar máscaras ambiguas y probar sobre esqueletos separados. El prefijo proporciona 19 esqueletos negativos y dos sodiados, con donantes de distinta fórmula. Estas condiciones permiten el control anterior y dejan sin resolver la transferencia en masa ambigua. No se usaron etiquetas externas, replays, GPUs ni envíos. No se inició una descarga completa de los tres HDF5, cuyo tamaño anunciado conjunto es 16.514.212.094 bytes.

Repetición local de la comprobación, desde la raíz del proyecto y con el entorno que contiene RDKit. Lee solo el prefijo guardado y se ejecutó en menos de un segundo de CPU.

```powershell
& 'C:/Users/MSI/Documents/Codex/Proyectos/casmi26-molecule-id/.venv/Scripts/python.exe' -B exp76/physical_audit.py
```
