# La competencia en una página

Fuente: páginas *Overview* y *Data* de la competencia (consultadas el 17-sep-2026).

## Tarea

Dado el conjunto de espectros MS/MS de una molécula desconocida, predecir su
estructura 2D como SMILES. Se permiten hasta **25 candidatos por molécula**,
ordenados del mejor al peor.

## Métrica: MRR@25

`MRR@25 = (1/U) · Σ 1/rank_u`, donde `rank_u` es la posición del primer acierto.
Acertar en la posición 1 vale 1.0; en la 2, 0.5; en la 25, 0.04; no acertar, 0.

Un candidato es correcto si **coincide la conectividad atómica**: ambas estructuras
pasan por la canonicalización de tautómeros de RDKit (fijada en 2026.03.3) y se
reducen al primer bloque del InChIKey (InChIKey14). No penaliza equivocarse en
estereocentros ni en la forma tautomérica.

No hay penalización por un candidato equivocado más allá del lugar que ocupa: **hay
que usar siempre los 25**.

## Formato del envío

```
molecule_id,smiles
m_0014ef,CC1=CC(=O)C=CC1=O;OC(=O)c1ccccc1O;CN1C=NC2=C1C(=O)N(C)C(=O)N2C
```

Se rechaza el envío si falta alguna columna, si hay nulos, si un `molecule_id` se
repite o si alguna fila trae más de 25 candidatos separados por `;`.

## Restricciones de ejecución (code competition)

- Se envía **desde un notebook/script de Kaggle**, no por CSV.
- CPU ≤ 9 h, GPU ≤ 9 h.
- **Sin internet** en tiempo de ejecución.
- Se permiten datos externos públicos y gratuitos, incluidos modelos preentrenados.
- El archivo de salida debe llamarse `submission.csv`.

## Fechas

| Fecha | Hito |
|---|---|
| 14-sep-2026 | inicio |
| 7-dic-2026 | límite para aceptar las reglas y para fusionar equipos |
| 14-dic-2026 | límite de envíos |

Premios: 50 000 USD en total (16 000 al primero).

## Datos

| Archivo | Contenido |
|---|---|
| `train.parquet` | ~2.5 M espectros MS/MS de ~275 k estructuras, con la estructura dada. Una fila por espectro (3 GB) |
| `test.parquet` | espectros a identificar, sin estructura. El visible son ejemplos de train; se reemplaza por el test oculto en el re-run |
| `sample_submission.csv` | envío válido de ejemplo |

**Test:** ~1 500 espectros de ~400 moléculas (1–16 espectros por molécula, mediana 3),
todos en un Bruker timsTOF. Masas monoisotópicas de 157 a 1 159 Da (mediana 348).

**Aductos del test (10):** `[M+H]+`, `[M+NH4]+`, `[M-H2O+H]+`, `[M-2H2O+H]+`,
`[M+Na]+`, `[M+K]+`, `[M-H]-`, `[M-H2O-H]-`, `[M+CH2O2-H]-`, `[M+Cl]-`.
En train hay muchos más.

### Las tres clases de novedad (ocultas durante la competencia)

| Clase | Definición | Qué la puede encontrar |
|---|---|---|
| 1 | tiene espectros de referencia públicos | búsqueda en librería espectral |
| 2 | estructura conocida (PubChem/COCONUT) pero sin espectros | recuperación de base de datos + ranking |
| 3 | estructura no está en PubChem | *de novo* |

### Columnas

`test.parquet` (12): `molecule_id`, `spectrum_id`, `ms2_mzs`,
`ms2_normalized_intensities`, `base_peak_intensity`, `adduct`, `ionization_mode`,
`instrument_type`, `precursor_mz`, `collision_energy_ev`, `collision_energy_orig`,
`collision_energy_orig_units`.

`train.parquet` (18): las anteriores más `normalized_smiles` (la etiqueta),
`inchikey`, `inchikey14`, `molecular_formula`, `ingest_lib`, `adduct_orig`,
`precursor_error_ppm`, `num_peaks`.

Los picos vienen como dos arreglos alineados; las intensidades están normalizadas
para que el pico base sea 1.0.

### Librerías de origen (`ingest_lib`)

| Librería | Espectros | Estructuras | Nota |
|---|---|---|---|
| enveda-180 | 1 153 785 | 182 941 | mismo timsTOF que el test, pero química sintética tipo fármaco |
| pluskal_ms2 | 527 581 | 46 821 | MSnLib, Orbitrap, protocolo consistente |
| riken | 347 171 | 15 892 | metabolitos especializados de plantas |
| gnps | 220 849 | 45 750 | la mayor colección pública de productos naturales; muy heterogénea |
| massbank | 101 727 | 9 180 | consorcio curado |
| mona | 92 416 | 11 681 | MassBank of North America |
| spectraverse | 50 933 | 9 631 | agregación reciente y armonizada |
| msdial | 40 765 | 9 127 | colecciones de MS-DIAL |
| drug_plus | 2 545 | 2 539 | ~2 500 fármacos, un espectro cada uno |
| enveda-np-examples | 1 151 | 250 | **lo más parecido al test**: mismos instrumentos y pipeline |
| masaryk | 652 | 416 | estándares de RECETOX |

### Limpieza que ya trae el test

- Se descartaron espectros cuya masa de precursor era inconsistente con la estructura.
- Se descartaron espectros con pico base por debajo de 1 000 cuentas.
- Se quitaron picos por encima de precursor + 2 Da.

### Energía de colisión

Usar `collision_energy_ev`, que es la columna convertida a la convención del test.
`collision_energy_orig` es el valor crudo de cada fuente (eV, NCE, voltios o nada).

## Aclaraciones posteriores (al 4-oct-2026)

Tomadas de las reglas y de respuestas del anfitrión en el foro; el detalle y los números
de hilo están en [FORUM.md](FORUM.md).

**Reglas operativas.** Equipos de hasta 5; 5 envíos por día; 2 envíos finales. El
leaderboard público usa ~33 % del test (~130 moléculas) y el privado el resto. Entrenar
fuera de Kaggle y traer los pesos está permitido. Las GPU P100 están retiradas.

**Métrica.**

- Las soluciones se guardan sin estereoquímica antes de canonicalizar. La clave de la
  métrica puede cambiar según se escriba o no la estereoquímica, así que conviene enviar
  y deduplicar con SMILES sin estéreo.
- Las entradas vacías se descartan antes de asignar rangos (`A;;B` deja a B en el
  puesto 2).
- En el scorer publicado (v13) un intento que RDKit no puede leer solo consume un puesto.
  Aun así hay un reporte de 0.000 al rellenar con cadenas basura; el anfitrión lo está
  investigando. Usar los 25 puestos, pero solo con candidatos reales.

**Clases.** La clase 3 está ausente de PubChem y también de COCONUT. Las proporciones
siguen ocultas; las estimaciones que circulan (16 / 45 / 39) salen de sondear el
leaderboard.

**Datos.** El test no incluye CCS ni movilidad iónica, a propósito. El `test.parquet`
visible está hecho con filas de enveda-180. Hay una fuga pendiente de corrección: el test
oculto parece reutilizar los `molecule_id` del visible.

**Datos y modelos externos.** Prohibido todo lo entrenado con NIST. Permitidos
explícitamente: estructuras de PubChem y COCONUT, CFM-ID 4, MassSpecGym y los modelos
entrenados con él (incluidos ICEBERG y GLACIER con esos pesos), el release de Enveda-180
en Zenodo y cualquier modelo abierto entrenado con `train.parquet`. Tabla completa en
[RESOURCES.md](RESOURCES.md).

