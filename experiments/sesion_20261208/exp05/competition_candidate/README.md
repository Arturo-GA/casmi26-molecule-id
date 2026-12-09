# Variante local 0,531 con PF1600 y LOTUS

`data/` contiene únicamente el índice público de espectros y extractos PF1600, las ocurrencias LOTUS, el manifiesto con sus hashes y la atribución. Ambos conjuntos se publican bajo CC BY 4.0. [PF1600](https://zenodo.org/records/10827917) · [LOTUS](https://zenodo.org/records/19360665)

`kernel/` conserva las 41 celdas de sanpier 0,531 y añade una al final de la inferencia oficial. La celda usa el `test.parquet` de la competición e indexa sus ventanas de precursor en el conjunto público PF1600. Aplica el brazo de anclaje y hasta tres posiciones de cola, conservando los empates por clave oficial. Deja la lista intacta cuando se abstiene. El resultado permanece en `submission.csv` y el cálculo es local durante el rerun. La regla de llevar un candidato al puesto cinco queda disponible para comparación local.

`data/dataset-metadata.json` documenta el nombre elegido para el archivo de datos si se publica más adelante. Los archivos del paquete no incluyen espectros, identificadores, estructuras ni parámetros elegidos a partir de los paneles de evaluación.

```powershell
$env:PYTHONPATH = 'exp05'
python exp05/competition_candidate/pf_index.py build --archive <pf1600_raw.tar.gz> --lotus <lotus_structures.parquet> --out <directorio-nuevo>
python exp05/competition_candidate/build.py --metric <metric_key.py> --kernel jarturo/casmi26-0531-pf1600-tail --dataset jarturo/casmi26-pf1600-lotus-index
```
