# Ronda 89 — Existe un panel planta + timsTOF, y es del propio Enveda

Fecha: 12-dic-2026. Consecuencia directa de la ronda 88: si el test es vegetal y medido en timsTOF,
y nuestras únicas 74 listas de timsTOF son fúngicas, ¿existe algo público que llene ese hueco?

## Dato

**TIMS-Bench** (bioRxiv 2026.05.23.724673): estándares comunitarios para evaluar herramientas de
metabolómica no dirigida con movilidad iónica atrapada. El código está en
**github.com/enveda/tims-bench**, o sea que es trabajo del propio Enveda.

Conjuntos con verdad conocida, medidos en **Bruker timsTOF Pro 2**:

| Accesión MassIVE | Contenido | Verdad |
|---|---|---|
| **MSV000101619** | **45 estándares de productos naturales de planta** (50, 100 y 200 ng en columna) | precisión, recall y F1 completos |
| MSV000098263 | biblioteca de fármacos ReFRAME, 4 723 fármacos en 753 muestras | precisión, recall y F1 completos |
| MSV000101615 | plasma humano SRM 1950 con 126 metabolitos añadidos | solo recall y cuantificación |

Además, diez conjuntos públicos de timsTOF (cinco timsTOF flex y cinco Pro/Pro 2) que cubren
plantas, tejidos animales, muestras ambientales, microorganismos, líneas celulares, estándares y
humanos, con **2 898 estructuras anotadas únicas** por InChIKey14 según MZmine (1 764 y 1 814 según
MetaboScape y MS-DIAL).

## Por qué importa

`MSV000101619` es exactamente lo que al panel le falta: **planta + timsTOF + verdad conocida**, y
medido por la misma empresa y la misma familia de instrumento que el test. Es el «panel del dominio
correcto» que venía arrastrando en la lista de después del cierre, y ahora tiene accesión.

## Compuerta antes de invertir nada

Cuántos de esos 45 InChIKey14 están ya en `train.parquet`. Los que estén son clase 1 por
construcción y no sirven para medir cobertura; los que no estén son candidatos a consultas nuevas.
Con 45 el tamaño es pequeño, así que sirve para detectar roturas groseras, no para medir deltas de
dos décimas de milésima.

## Caveats

- El artículo **no declara licencia** de datos ni de código; hay que mirarlo en la propia accesión.
- «NIST SRM 1950» es un material de referencia de plasma, no la biblioteca espectral de NIST: no
  hay problema de reglas por ahí. Conviene decirlo explícitamente para que nadie se alarme.
- El artículo da 126 compuestos añadidos en métodos y 120 en resultados, sin explicación.
- Es un recurso para construir instrumento de medida, no un modelo ni un canal nuevo: no mueve el
  puntaje por sí mismo.

## Fuente

- https://www.biorxiv.org/content/10.64898/2026.05.23.724673v1.full

## Addenda (23:54 UTC) — ya estaba evaluado y aplazado

Experimentos informa que TIMS-Bench ya se miró esta semana y se descartó por coste: se distribuye
como un único zip de 9,1 GB, y además convertir los 45 estándares en panel obliga a ejecutar el
pipeline completo sobre ellos, como se hizo para el replay de 607, con GPU de Kaggle y horas de
cola. Queda como tarea de después del cierre.

Un matiz que dejo anotado por si sirve entonces: `MSV000101619` es una accesión de **MassIVE**, y
MassIVE permite descarga selectiva por archivo (FTP y navegador), así que el zip de 9,1 GB no tiene
por qué ser el camino obligado. El coste real del carril es el segundo, el de reejecutar el
pipeline, no el de la descarga.

## Apéndice — las accesiones, que el artículo deja en una tabla suplementaria no publicada

Leídas de `benchmarking/constants.py` del repositorio (`DATASET_DESCRIPTORS`):

- Conjuntos públicos de timsTOF: **MSV000090327, MSV000091642, MSV000095813, MSV000097967,
  MSV000097015, MSV000096291, MSV000096189, ST002402** (Metabolomics Workbench), **MSV000084402**,
  **MTBLS12332** (MetaboLights).
- Con verdad conocida: `MSV000098263` (ReFRAME), `plant_spikein` (los 45 de planta, accesión
  MSV000101619), `NIST_SRM` (SRM 1950).

Dos detalles que valen: el repositorio fija **Python ≥ 3.13.5**, o sea la misma serie que Kaggle, y
los tres métodos de anotación que comparan son **entropía espectral, coseno y similitud DreaMS**, lo
que dice que el propio Enveda considera DreaMS competitivo en su instrumento.

Guardado también en `investigacion/timsbench_accesiones.json`.
