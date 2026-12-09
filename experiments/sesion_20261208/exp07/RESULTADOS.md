# Cohorte prospectiva fúngica de CASMI

MycoMSBase del Helmholtz Centre for Infection Research ofrece MS/MS experimental de metabolitos fúngicos. La API identifica la versión como `2026.06.1` y devuelve 478 registros MS² positivos. La cifra de metadatos de 447 se refiere al campo de recuento espectral del servicio. La auditoría trabaja sobre los 478 registros obtenidos. La cohorte se seleccionó sin predicciones, listas de candidatos ni puntuaciones de modelos. [MycoMSBase](https://mycomsbase.helmholtz-hzi.de/MycoMSBase/), [API de metadatos](https://mycomsbase.helmholtz-hzi.de/MycoMSBase-api/metadata), [exportación de registros](https://mycomsbase.helmholtz-hzi.de/MycoMSBase-api/records).

## Selección y procedencia

- Se exigió un registro de 2026 de titularidad HZI, licencia declarada CC BY, exportación de biblioteca Bruker MetaboScape, DOI de compuesto, organismo fúngico y MS² `[M+H]+`. Se excluyeron 120 registros del lote de conversión MSP con titular desconocido y otros 255 fuera del estrato de ionización y aducto.
- El SMILES depositado debía reproducir la conectividad del InChIKey depositado. La identidad fúngica se cotejó con el DOI de aislamiento de NPAtlas por conectividad o con la identificación del compuesto aislado en el artículo primario. Se excluyeron 11 registros sin corroboración. Los 92 registros con evidencia pasaron el filtro espectral habitual de Exp03. Cinco mostraron discrepancias de precursor y uno carecía de fragmento útil. Quedaron 86 espectros y 75 claves antes de auditar solapamientos. [Referencia NPAtlas v2024_09](https://doi.org/10.5281/zenodo.13756408), [artículos primarios corroborados](myco_primary_literature.json), [evidencia por espectro](myco_provenance.json).
- Se usó la clave canónica oficial de CASMI con RDKit 2026.03.3. Se excluyeron coincidencias con el entrenamiento, cada una de las tres referencias exactas de la reproducción 0,531, las 243 moléculas CIeaD/Rypar y la reserva de cuatro. Por molécula se eligió el primer ID de espectro admisible ordenado alfabéticamente. [Manifiesto de selección](myco_panel/manifest.json).

## Panel congelado

El panel contiene 51 conectividades y 51 espectros MS² de producto fúngico en modo positivo. De las 75 claves aptas, 24 coincidieron con entrenamiento y ninguna de las 51 restantes coincidió con las referencias o los paneles anteriores. En 40 de las 51 etiquetas coinciden el DOI depositado y el DOI de aislamiento corroborado. En las otras 11 la verificación del origen se apoya en otro DOI de aislamiento asociado a la misma conectividad. El parquet y el manifiesto ciego contienen identificadores aleatorios y el esquema oficial. Se verificaron ese esquema, la unicidad de los 51 IDs, las tres auditorías de referencia y los SHA-256 de los archivos del manifiesto. Las estructuras, los IDs de fuente y el cruce de procedencia quedan en los archivos de auditoría, fuera de la carpeta ciega. [Parquet ciego](myco_panel/blind/casmi_blind_panel.parquet), [manifiesto ciego](myco_panel/blind/blind_manifest.json).

Los perfiles publicados son picos tandem de la biblioteca experimental. El artículo de HZI describe el uso de estándares fúngicos auténticos en una biblioteca interna y el mismo instrumento y software. La API no enlaza cada ficha con una corrida o un vial de estándar. Se puede comprobar el aislamiento a nivel de etiqueta, pero la vinculación del espectro con esa muestra específica se apoya en la procedencia institucional del depósito. La exportación positiva se restringió al aducto protonado y el panel de hongos cambia la distribución química de CIeaD y Rypar. [Método de HZI](https://doi.org/10.1038/s41598-026-52958-x).

Los m/z de precursor se tomaron del campo `PRECURSOR_M/Z` de MycoMSBase. Los 51 están a menos de 0,05 ppm de la masa teórica del ion, lo que apunta a valores calculados o corregidos por estructura. La cohorte sirve para probar transferencia de fragmentación experimental bajo precursor nominal de referencia. No preserva el error experimental habitual de masa de precursor. También faltan unidades comparables de energía de colisión en la exportación, por lo que solo se conserva su valor original.

## Otras fuentes revisadas

| Fuente | Claves de metadatos legibles | En entrenamiento | Ausentes tras referencias y paneles previos | Observación |
|---|---:|---:|---:|---|
| MycoMSBase | 157 | 38 | 119 | Censo previo al filtro de procedencia y calidad |
| WineDB Orbitrap | 171 | 170 | 1 | Banco de compuestos de vino, no alcanza por sí solo |
| WineDB QTOF | 166 | 166 | 0 | Comparte identidades con Orbitrap |
| ZenoTOF esteroides | 43 | 37 | 6 | Techo que incluye compuestos sintéticos |
| WFSR | 953 | 952 | 1 | Techo que incluye otras clases de seguridad alimentaria |
| ExpoLib, protonado y desprotonado | 166 | 148 | 15 | Techo que incluye xenobióticos y productos sin estándar |

Los conteos por fuente incluyen cruces de la misma conectividad entre fuentes. CyanoMetDB documenta 150 estructuras, pero solo 32 tienen adquisición sobre material de referencia puro en la versión publicada. El estudio reciente de poliporos distribuye medidas de extractos y anotaciones tentativas. El repositorio de WUR está marcado restringido y la solicitud de descarga de la institución requiere completar un formulario. Se identificó la edición MassBank 2026.11, que mezcla nuevos aportes de seis instituciones; su índice recursivo público se trunca y no se estimó un techo de estándares fúngicos verificados con ese índice. [Censo de metadatos](all_census.json), [GNPS2](https://library.gnps2.org/libraries), [WineDB](https://doi.org/10.25345/C51J97P0M), [ExpoLib](https://zenodo.org/records/20715576), [CyanoMetDB](https://doi.org/10.1021/acs.jnatprod.6c00107), [poliporos](https://doi.org/10.1038/s41597-026-09018-w), [WUR](https://zenodo.org/records/20552933), [MassBank 2026.11](https://doi.org/10.5281/zenodo.24082491).

## Reproducción

```powershell
python exp07/prepare_myco.py exp07/raw/myco_records.json exp07/raw/np_atlas_2024_09.tsv.download --primary-literature exp07/myco_primary_literature.json --output exp07/raw/myco_screened.jsonl --provenance exp07/myco_provenance.json
python exp03/panel/build.py --output exp07/myco_panel_reproduction --references-new-only --exclude-labels exp03/panel/labels.json --exclude-labels exp03/panel/ciead/labels.json --exclude-labels exp03/panel/reserve_shortlist/labels.json --external-jsonl MycoMSBase exp07/raw/myco_screened.jsonl https://mycomsbase.helmholtz-hzi.de/MycoMSBase-api/records 'HZI 2026 CC BY Bruker MetaboScape experimental MS2, deposited identity with fungal isolation corroborated by NPAtlas or primary literature.' MycoMSBase
```

La selección molecular es reproducible con el material fijado. Una nueva ejecución genera otros identificadores anónimos, por lo que las predicciones deben usar el parquet congelado y comprobado por SHA-256.

| Entrada | SHA-256 |
|---|---|
| `raw/myco_records.json` | `06cf3759ea6aa6761f666623b0228695df537c20666f99a8732850507fed2961` |
| `raw/myco_metadata.json` | `7138ff9257e25d0a4b7f8c89561697a03ca2e6cced424fd30c446128e7a11532` |
| `raw/np_atlas_2024_09.tsv.download` | `d35e7353ba40ca890ee58579485d51a524df5b4e989fa772378c893831e83fe0` |
