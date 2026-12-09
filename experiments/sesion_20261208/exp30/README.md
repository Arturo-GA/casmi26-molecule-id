# Exp30. Auditoría de referencias experimentales de TIMS-Bench

Se extrajeron cinco miembros por rangos HTTP del ZIP de 9,1 GB y se comprobó el CRC del ZIP y la huella local de cada archivo. El depósito declara CC BY 4.0. La auditoría usa archivos locales y publica aquí recuentos, huellas y candidatos de la comparación ciega. La biblioteca agregada y las tablas de anotaciones por similitud quedan fuera del análisis. [Depósito y licencia](https://zenodo.org/records/20816379) · [Inventario](data/inventory.json) · [Huellas](data/sha256.json)

| Miembro | Naturaleza de los datos |
| --- | --- |
| `plant_spikein_lib.pq` | Vectores MS/MS experimentales y claves de los analitos añadidos en el estudio vegetal. Cada fila incluye la etiqueta, el precursor y los fragmentos. La tabla carece de aducto y de metadatos de adquisición individual. |
| `reframe_spikein_lib.pq` y `reframe_ms2s_with_ccs.parquet` | Espectros experimentales de mezclas de fármacos del catálogo ReFRAME. MetaboScape asignó las señales a los compuestos conocidos de cada mezcla. Ambos archivos abarcan las mismas 7.219 parejas de clave y precursor. Se comparan como dos representaciones de una colección. |
| `reframe_smiles_list.csv` | Catálogo de estructuras y proveedores. Solo se usan estructuras ligadas a picos publicados. |
| `nist_srm_spikein_lib.pq` | Tabla de 80 estructuras y grupos de concentración, sin vectores MS/MS. |

[Procedencia de la biblioteca de ReFRAME](https://ccms-ucsd.github.io/GNPSDocumentation/gnpslibraries/) · [Notebooks que usan las bibliotecas](https://github.com/enveda/tims-bench/tree/main/notebooks)

La resolución de estructuras valida la conectividad publicada y exige una sola clave CASMI por bloque InChIKey. La primera compuerta elimina las conectividades exactas de train. El programa dispone de un censo canónico adicional de train y tres referencias congeladas para el remanente, incluida la normalización tautomérica. El remanente fue vacío. La consulta exige coincidencia del precursor medido a 10 ppm y el mismo modo de ionización. Los archivos carecen del aducto explícito. Se infiere `[M+H]+` o `[M-H]-` cuando una sola opción reproduce el precursor medido a 10 ppm a partir de la estructura etiquetada. El coseno directo usa intensidad de raíz cuadrada, tolerancia de fragmento de 0,02 Da, al menos seis fragmentos y coseno mínimo de 0,80. La búsqueda se ejecutó sobre los tres Parquet ciegos, con CPU.

```text
python -B exp30/fetch.py
python -B exp30/audit.py
python -B exp30/audit.py --unassigned-ion-bound
python -B exp30/audit.py --raw-block-census
```

## Alcance en los paneles

| Panel | Consultas | Plant con ventana de m/z | ReFRAME con ventana de m/z | Plant con concordancia espectral | ReFRAME con concordancia espectral | Propuestas nuevas elegibles |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rypar | 43 | 2 | 38 | 0 | 0 | 0 |
| CIeaD | 200 | 15 | 59 | 0 | 1 | 0 |
| Myco | 51 | 4 | 20 | 0 | 0 | 0 |

La tabla usa una cota deliberadamente amplia que admite cualquier fila con m/z medido, aun si no tiene aducto o polaridad verificable. La única concordancia, compartida por los dos archivos ReFRAME, fue SN-38 en CIeaD. Su identidad `FJHBVJOVLFPMQE` aparece en 75 filas de train. La evaluación posterior a congelar esa coincidencia identificó como verdad `KWUQFLSWWSXTSZ`, 12-etil-9-hidroxicamptotecina, con conectividad distinta. [Cota espectral](unassigned_ion_bound.json)

La comprobación más amplia por conectividad cruda detectó en train oficial las 39 de 39 claves publicadas en Plant y las 5.356 de 5.356 de ReFRAME. La cobertura de train basta para descartar novedad estructural en toda la colección de ambos archivos, incluso antes de aplicar las compuertas de aducto y fragmentos. Una nueva medición de una estructura conocida podría tener otro uso, fuera de la búsqueda de referencias estructurales nuevas de esta auditoría. [Censo de conectividades](raw_block_census.json)

Con las compuertas completas, Plant conservó 70 espectros de 26 identidades, con ventanas por panel 0/1/0. ReFRAME conservó 5.363 espectros de 4.775 identidades, con 24/35/19 consultas en ventana. La representación CCS conservó 5.629 espectros de 5.014 identidades, con 24/36/19 consultas en ventana. Las dos representaciones comparten 1.830 filas espectralmente idénticas y la única concordancia de CIeaD. Las 80 claves ReFRAME cuyo SMILES no se pudo resolver de forma inequívoca en el catálogo también figuran en train usando su bloque publicado. [Resumen estricto](summary.json) · [Auditoría de la única concordancia](sole_liberal_match.json)
