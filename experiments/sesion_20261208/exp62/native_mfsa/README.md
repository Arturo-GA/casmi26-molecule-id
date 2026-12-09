# Base nativa .531 en MFSA

El ranking final de .531 permanece sin medir en las 40 consultas MFSA. El dataset ciego privado incluye 79 espectros públicos de MFSA y el notebook está listo para ejecutarlo. Kaggle confirmó que el dataset estaba listo. El primer intento de ejecución fue rechazado porque las dos plazas simultáneas de GPU estaban ocupadas. El estado 404 posterior corroboró que no se creó la versión del notebook. [Preparación sellada](setup_freeze.json) · [Estado del dataset](dataset_status.log) · [Respuesta de Kaggle](kernel_push.log) · [Dataset público original de MFSA](https://doi.org/10.5281/zenodo.15503081)

El notebook original de Sanpier sigue con SHA-256 `69a1ae445005887b6e0d622436d09770d1ebd2b2ac977ed78e78747f0737c239`. El replay preparado tiene 44 celdas. Las 42 celdas sin guardas de cardinalidad son idénticas al replay Myco verificado y las otras dos fijan la cohorte en 40 consultas. Mantiene el mismo Docker, acelerador y montajes base. El archivo de espectros tiene SHA-256 `80d14a873d253f6442353745fc3ed0e1807660686b013556671d53988a36eb5c`. Solo el parquet ciego y su manifiesto se incluyeron en el dataset. [Notebook público original](https://www.kaggle.com/code/sanpier/casmi26-lb-0-531-neural-rank-1-swap)

## Viabilidad local

La GPU RTX 5070 Ti tiene 16.303 MiB. El límite local es el entorno. WSL no está instalado y no se encontró Docker. El replay verificado empleó Python 3.13.16, dos instalaciones diferentes de RDKit de ruedas manylinux, PyTorch 2.11 CUDA 13 y dos Tesla T4. Un puerto Windows tendría que adaptar arranque y procesos Linux, y demostrar la paridad antes de usarse como base nativa. El replay Myco de 51 consultas tardó unos 100 minutos de GPU una vez lanzado. [Recibo de Myco](../../exp07/base531/results/v43_execution_receipt.json)

Un commit de Kaggle sin GPU tampoco ejecuta el mismo ranking. El notebook exterior exige CUDA para el scorer neural y vuelve a la base .465 si el scorer falla. El notebook interno también pide CUDA para ICE y GLACIER y tiene rutas de salida que conservan listas con menos capas cuando fallan. Se mantiene el notebook preparado para GPU en espera detrás de Exp64. [Scorer de .531](../../baseline/kaggle_v1/source_decoded/cell_08.py) · [ICE y GLACIER](../../baseline/kaggle_v1/source_decoded/frozen_0465/cell_41.py)

| Insumos | Bytes |
|---|---:|
| Archivos inventariados en el montaje verificado, sin los dos archivos propios del panel Myco | 104.973.111.025 |
| Bloques de huellas PubChem que el código recalcula en cada ventana | 68.841.287.145 |
| Archivos inventariados verificados localmente | 5.697.845.599 |
| Envolvente de archivos inventariados pendientes, deduplicada por tamaño y digest | 23.396.637.375 |
| Archivos listados por los 18 datasets adicionales que quedan fuera del recibo V43 | 5.896.727.769 |
| Subtotal conservador de ambos inventarios | 29.293.365.144 |

El sondeo de 32 MiB transfirió 8,0 MB/s por HTTP 206. A esa tasa, el subtotal llevaría unos 61 minutos de transferencia continua. Incluye archivos montados que podrían sobrar y todavía excluye la salida del notebook dependiente `popwenman/casmi26-scorer-train-v80`. El inventario identifica tamaño, hash disponible y copia local verificada archivo por archivo. Entre los insumos pendientes están los 6,37 GB de offsets y SMILES PubChem, el ranker y las huellas de Engine 1, los pesos y ejemplos de Engine 2 y los 4,54 GB del almacén VT sin contar sus tablas de prior. [Inventario por archivo](local_inventory.json) · [Sondeo HTTP](transport_probe.log)

## Daphnepedunin H

La ventana PubChem principal de la base congelada contiene cuatro filas que se deduplican a una conectividad oficial exacta. Los SMILES se recuperaron directamente del almacén original por rangos HTTP y se verificaron las cabeceras y colas de 4 MiB contra el recibo de montaje. El margen de ±10 ppm contiene 2.414 estructuras de la fuente principal y una fila adicional del delta. La mejor coincidencia de masa oficial tiene +0,626 ppm. El puesto final después de ranking y fusión sigue pendiente. [Ventana PubChem exacta](pubchem_window_receipt.json) · [Catálogo PubChem original](https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-pubchem-popularity-prior)

El contrafactual post hoc reproduce la decisión de Exp61 sobre el control Full1 + Exp19 y elige la misma estructura sobre Full1 top 25, fresh ICE de Exp19 top 25 y al añadir las 59 estructuras de Full1 a la unión de huellas. La estructura llega al puesto 25 con el espectro real en las cuatro listas. El Atlas la ordena primera entre 113 por espectro real y quinta por huella. Con el espectro donante quedó 46.ª y el consenso se abstuvo. [Contrafactual](counterfactual.json) · [Código](counterfactual.py)

Al puntuar los SMILES auténticos de la ventana PubChem con Full1 f.z, daphnepedunin H ya ocupa el séptimo puesto antes de consultar el Atlas. El consenso del Atlas se abstiene con el espectro real y con el donante, y conserva ese puesto. Esta sensibilidad usa los candidatos originales y sustituye el ranking de PubChem, que en .531 combina los dos modelos v3, Fold0 y un prior de popularidad. El resultado confirma que la ganancia observada sobre el control sin PubChem depende de la lista inicial. [Sensibilidad PubChem + Full1](counterfactual.json)

## Extensión ciega a las 40 consultas

Se recuperaron 59.915 pares consulta–fila del almacén PubChem original, 54 del delta y 6 del crecimiento. La descarga de 34 pares de intervalos agrupados y las verificaciones de extremos sumaron 21.996.406 bytes. Se conservan los brazos originales de uno y de hasta tres puestos del Atlas, con una sensibilidad que vuelve a exigir acuerdo de fórmula entre los tres mejores candidatos de la nueva base. El cruce con etiquetas requiere los dos recibos sellados de predicciones. [Protocolo](BLIND_PUBCHEM_PROTOCOL.md) · [Recibo de ventanas](blind_pubchem/catalogue_freeze.json)

```powershell
python -B exp62/native_mfsa/blind_pc_fetch.py
python -B exp62/native_mfsa/blind_pc_rank.py
python -B exp62/native_mfsa/blind_pc_tail.py
python -B exp62/native_mfsa/blind_pc_evaluate.py
```

Las 40 verdades están en las ventanas del núcleo PubChem original. Full1 f.z lleva 27 al top 25 y 6 al primer puesto, con MRR de 0,24850. La unión con delta, growth y el pool principal conserva los mismos recuentos, con MRR de 0,24829. De las 40 consultas, 36 tenían ventana del Atlas ya seleccionada y en 32 se mantuvo el acuerdo de fórmula entre los tres primeros candidatos de ambas bases.

| Regla del Atlas sobre PubChem + Full1 | Listas cambiadas | Rescates | Pérdidas | ΔMRR sobre 40 |
|---|---:|---:|---:|---:|
| Consenso espectro y huella, 1 puesto | 0 | 0 | 0 | 0 |
| Solo espectro, 1 puesto | 36 | 4 | 1 | +0,00300 |
| Solo espectro, hasta 3 puestos | 21 | 6 | 1 | +0,00539 |
| Solo espectro, hasta 3 puestos con acuerdo de fórmula | 18 | 5 | 1 | +0,00430 |
| Donante, hasta 3 puestos | 26 | 1 | 1 | +0,00009 |

Las dos bases dieron los mismos resultados para estas reglas. *Daphnepedunin H, D* y *F* ya estaban en los puestos 7, 11 y 3. *Daphnepedunin C* quedó en el 41 con el núcleo PubChem y en el 42 con la unión de catálogos. El Atlas la llevó al 24 con la regla de hasta tres puestos y el control donante no la recuperó. La pérdida de *edgeworthianin G* se produjo con espectros reales y con el donante. [Evaluación por consulta](blind_pubchem/evaluation.json) · [Sello del consenso](blind_pubchem/predictions_freeze.json) · [Sello de la cola](blind_pubchem/tail_freeze.json)

La evaluación conjunta sobre las 36 ventanas es una sensibilidad retrospectiva. La regla de hasta tres puestos corresponde a Exp62 y solo se aplica en su cohorte. Las cuatro consultas fuera de ambas cohortes ya estaban en el top 25 y conservaron sus puestos.

| Cohorte y regla | Consultas | Omisiones iniciales | Rescates / pérdidas | Aciertos netos | ΔMRR en la cohorte |
|---|---:|---:|---:|---:|---:|
| Piloto Exp61, consenso y Atlas de un puesto | 8 | 5 | 0 / 0 | 0 | 0 |
| Confirmación Exp62, Atlas hasta tres puestos | 28 | 8 | 6 / 1 | +5 | +0,00770 |
| Confirmación Exp62, hasta tres puestos con acuerdo de fórmula | 28 | 8 | 5 / 1 | +4 | +0,00615 |
| Confirmación Exp62, donante hasta tres puestos | 28 | 8 | 1 / 1 | 0 | +0,00012 |

En las dos bases y en las tres variantes de cola, la pérdida fue *edgeworthianin G*, que salió del top 25 desde el puesto 25. El único rescate donante fue *daphneodorin E*, recuperada también con el espectro real. La guardia de fórmula retuvo cinco de los seis rescates y dejó fuera *pimelea factor P2*. [Desglose sellado y rangos](blind_pubchem/evaluation.json)
