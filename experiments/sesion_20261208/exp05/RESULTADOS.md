# PF1600 y LOTUS. Resultados

El escaneo completo cubrió **1.600 extractos de 155 familias y 1.081.517 espectros experimentales MS/MS**. Tras congelar las propuestas, se comprobó la identidad oficial de las cuatro consultas CIeaD con candidatos LOTUS, con **4/200 aciertos exactos**. El control permutado y el panel Rypar produjeron cero propuestas. Se mantiene pendiente el cruce con las listas genuinas 0,531 para medir rescates exclusivos, ascensos y daños. [Cobertura completa](full/summary.json) · [Candidatas congeladas](full/candidate_windows.jsonl) · [Evaluación oficial](full/standalone_ciead.json)

| Consulta CIeaD | Género inferido | Resultado por conectividad oficial |
|---|---|---|
| Pennogenin | *Dracaena* | Primer puesto único |
| Sarracenin | *Strychnos* | Primer puesto único |
| Norartocarpetin | *Artocarpus* | Empate en los puestos 1–2 |
| Angoline | *Zanthoxylum* | Empate en los puestos 1–3 |

LOTUS documenta la conectividad exacta en los cuatro géneros inferidos. Las ocurrencias respaldan la compatibilidad botánica de las estructuras. La procedencia de los estándares comerciales queda sin verificar. El anclaje experimental alcanzó cuatro géneros en CIeaD. De las 256 permutaciones suplementarias, 239 dieron cero anclas, 16 dieron una y una dio dos, con media de 0,0703. [Evaluación de ocurrencia por caso](full/standalone_ciead.json) · [Distribución nula](full/summary.json)

El índice empaquetado reprodujo exactamente las 200 evidencias CIeaD y sus cuatro grupos de candidatos. En la confirmación prospectiva myco se evaluaron 51 consultas ciegas, de las cuales 50 tuvieron ventana de m/z y polaridad. Cero pasaron la compuerta espectral o generaron propuestas en ambos brazos. El índice consultó las 251 moléculas en 1,81 s en CPU. Un fixture de salida ejecutó la integración offline en 2,08 s e insertó las cuatro propuestas CIeaD sin alterar las 22 primeras posiciones. [Verificación](competition_candidate_verification/verification.json)

Kaggle registró el dataset privado v1 con cinco archivos que suman 358.039.708 bytes. El notebook de competición se mantiene local. [Recibo del dataset](competition_candidate/upload_receipt.json) · [Atribución y licencias](competition_candidate/data/NOTICE.md)

## Pilotos parciales

Se compararon 43 consultas Rypar y 200 CIeaD con espectros experimentales de extractos. El piloto de 640 MiB procesó 62.455 espectros de 90 extracciones independientes, con ambas polaridades representadas y 44 familias. La selección corresponde a un prefijo del archivo publicado y limita cualquier extrapolación al total. [PF1600, GigaScience](https://doi.org/10.1093/gigascience/giac124) · [Archivo procesado](https://zenodo.org/records/10827917)

| Panel | Consultas | Ventana m/z y polaridad | Coseno ≥0,80 y ≥6 fragmentos | Género con dos anclas independientes | Género con control permutado |
|---|---:|---:|---:|---:|---:|
| Rypar | 43 | 43 | 1 | 0 | 0 |
| CIeaD | 200 | 135 | 14 | 1 | 0 |

Los MGF de esos extractos registran precursor y carga sin indicar aducto explícito. El brazo estricto produjo cero vínculos. Dos extractos de *Afzelia* aportaron a la misma consulta CIeaD sendas coincidencias de 12 fragmentos, con cosenos 0,9414 y 0,9408. La permutación de esos extractos asignó géneros diferentes. La edición estructural LOTUS no contiene una ocurrencia de *Afzelia* en la ventana de masa de esa consulta. En el piloto, la cota de identidades nuevas para ambos paneles es cero. [Detalle por consulta](pilot640/coverage.jsonl) · [Cota LOTUS](pilot640/full_lotus_bound.json) · [Edición LOTUS](https://zenodo.org/records/19360665)

El resultado GNPS citado por el artículo tiene como única entrada un MGF positivo alineado y su archivo de recuentos por muestra devuelve `No Output`. La matriz de áreas por extracto es un archivo independiente de MassIVE. La descarga directa se limitó a un fragmento del MGF y el servidor devolvió HTTP 429 al continuar. Se usa la alternativa de espectros por extracto en el archivo procesado de Zenodo. [Tarea GNPS](https://proteomics2.ucsd.edu/ProteoSAFe/status.jsp?task=3197f70bed224f9ba6f59f62906839e9) · [Inventario de archivos MassIVE](https://massive.ucsd.edu/ProteoSAFe/dataset_files.jsp?task=b753bf1e39cb4875bdf3b786e747bc15)

Un punto de control de 1.280 MiB amplió la cobertura a 180 extracciones, 73 familias y 125.526 espectros. Pasaron la compuerta espectral una consulta Rypar y 22 CIeaD. *Afzelia* siguió siendo el único género con anclaje y siguió sin una estructura LOTUS en ventana. De 256 permutaciones, 250 no produjeron ningún género anclado en CIeaD y seis produjeron uno. Esta comparación mide la señal taxonómica y deja pendiente la comparación de estructuras frente al ranking 0,531. [Auditoría de 180 extractos](checkpoint1280/summary.json) · [Cota LOTUS](checkpoint1280/full_lotus_bound.json)

El punto de control de 2.560 MiB cubrió 361 extracciones, 97 familias y 244.456 espectros. Pasaron la compuerta espectral 2 consultas Rypar y 27 CIeaD. Los cuatro géneros anclados en CIeaD fueron *Afzelia*, *Artocarpus*, *Piper* y *Stadmannia*. El control permutado fijo produjo cero y ninguna de las 256 permutaciones suplementarias pasó de uno. Una consulta CIeaD con anclaje en *Artocarpus* tiene dos conectividades LOTUS en ventana. Es el único rescate posible antes de conocer su presencia en la lista 0,531. [Auditoría de 361 extractos](checkpoint2560/summary.json) · [Candidatas congeladas](checkpoint2560/candidate_windows.jsonl)
