# Exp10. Evidencia botánica entre estudios

La prueba reutiliza las 43 consultas ciegas Rypar y las 200 consultas CIeaD. La colección de 337 extractos de la Farmacopea Coreana añade espectros MS/MS de otro estudio. La amplia biblioteca PF1600 permanece congelada. [Protocolo](PROTOCOL.md)

## Fuentes

MassIVE lista 337 MGF procesados en modo positivo, uno por extracto `KPxxx`, con 94.481.630 bytes en conjunto. La descarga directa de prueba respondió HTTP 429. Los cuatro lotes abiertos de Zenodo incluyen los vectores de picos, el precursor, la polaridad y el identificador de cada adquisición en RDF, y asocian el extracto con el nombre botánico declarado y un identificador de Wikidata. El índice verifica que cada identificador de adquisición corresponde al MGF experimental esperado. La ingestión excluye las anotaciones estructurales computacionales del grafo. [MassIVE MSV000093464](https://massive.ucsd.edu/ProteoSAFe/dataset.jsp?accession=MSV000093464) · [Publicación ENPKG](https://doi.org/10.1021/acscentsci.3c00800)

Los lotes publican 107.683.748 bytes comprimidos bajo CC BY 4.0. Los metadatos originales y los MD5 de cada archivo verifican la procedencia de los 337 extractos. [Lote 1](https://zenodo.org/records/10285076) · [Lote 2](https://zenodo.org/records/10285383) · [Lote 3](https://zenodo.org/records/10285452) · [Lote 4](https://zenodo.org/records/10285516) · [Colección original MSV000086161](https://massive.ucsd.edu/ProteoSAFe/dataset.jsp?accession=MSV000086161)

La búsqueda compara ventanas de precursor y espectros normalizados en CPU. Los datos KP337 disponibles en esta representación cubren la polaridad positiva. La ausencia de una propuesta en modo negativo carece de fuerza como contraprueba. Un género compartido representa una hipótesis documental para generar candidatos en LOTUS. La evidencia no atribuye procedencia geográfica ni taxonómica al estándar del panel.

## Ejecución local

```text
python exp10/fetch.py --out exp10/data/graphs --limit 337
python exp10/index_kp.py --graphs exp10/data/graphs --plan exp10/data/download_plan_337.json --out exp10/full_index
python exp10/compare.py --kp-index exp10/full_index --pf-coverage exp05/full/coverage.jsonl --pf-metadata exp05/competition_candidate/data/pf1600_extracts.json --lotus exp05/data/lotus_structures.parquet --queries rypar=exp03/panel/blind/casmi_blind_panel.parquet --queries ciead=exp03/panel/ciead/blind/casmi_blind_panel.parquet --out exp10/full
```

En los archivos de salida `genus` identifica KP337 y `anchored` identifica PF1600 + KP337. Sus controles se llaman `shuffled` y `anchored_shuffled`. Los campos `pf` y `pf_shuffled` reutilizan las decisiones congeladas de Exp05. `coverage.jsonl` conserva las concordancias espectrales KP337 y las adquisiciones que respaldan cada género compartido. `evaluate_frozen.py` verifica los SHA-256 antes de usar las etiquetas. El argumento opcional `--baseline` añade el contraste de la cola de tres puestos y de la promoción dentro del top 10, con la lógica ya probada en Exp05.

## Piloto

Se eligió un prefijo de 64 archivos mediante una permutación por hash de cada lote y recorrido alternado. El índice contiene 12.764 espectros de 64 muestras, 63 muestras con género resuelto y 62 géneros distintos. Rypar registró 28 ventanas de masa KP337 y ninguna concordancia espectral. CIeaD registró 97 ventanas de masa, tres concordancias y dos consultas con concordancias también en PF1600. El brazo cruzado abrió una ventana LOTUS en una consulta ajena a las cuatro del brazo original. KP337 solo y los controles no abrieron ventanas. [Resumen del piloto](pilot/summary.json)

## Colección completa

Se verificó el MD5 de los 337 archivos. El índice contiene 67.203 espectros positivos, 332 extractos con género resuelto y 255 géneros distintos. El indexado y la búsqueda de los dos paneles finalizaron en menos de 30 segundos una vez presentes los archivos. [Resumen ciego](full/summary.json)

| Panel | Consultas | Ventana KP por masa | Concordancia KP MS/MS | Concordancia en ambos estudios | Ventana LOTUS KP | Ventana cruzada | Ventana PF original |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rypar | 43 | 37 | 0 | 0 | 0 | 0 | 0 |
| CIeaD | 200 | 149 | 6 | 4 | 2 | 1 | 4 |

Las dos consultas que abrió KP337 son ajenas a las cuatro del brazo PF1600 original. Una de ellas también satisface el cruce PF1600 + KP337. La permutación congelada no abrió ventanas en ninguno de los brazos. SHA-256 del archivo de ventanas `a1dbbfb65b939725e0c2c4f058ca536590285d9f95a8f2a85b6e5d92b954bc8a`. [Ventanas congeladas](full/candidate_windows.jsonl)

- **ar-Turmerone.** KP337 propuso *Curcuma* tras tres concordancias experimentales de seis fragmentos y cosenos de 0,822 a 0,837. La identidad oficial figura entre tres candidatos empatados. LOTUS contiene ocurrencias citadas en varias especies de *Curcuma*. [Evaluación oficial de identidad](evaluation/ciead/standalone.json)
- **Cyclocurcumin.** Ambos brazos propusieron *Curcuma*. El respaldo cruzado corresponde a la misma vista positiva, con 40 fragmentos concordantes en KP337 (0,863) y 24 en PF1600 (0,951). La ventana de LOTUS contenía una identidad oficial, curcumina, con distinta conectividad. La molécula buscada sí tiene un aislamiento experimental publicado de *Curcuma longa* que confirma el género. [Aislamiento de Kiuchi et al.](https://pubmed.ncbi.nlm.nih.gov/8221978/) · [Evaluación oficial de identidad](evaluation/ciead/standalone.json)

La cota es un rescate exacto para KP337 y cero para la generación por el cruce. El rescate real y los posibles desplazamientos se calculan con el ranking íntegro de 0,531. La promoción de candidatos ya presentes en el top 10 se mide por separado.
