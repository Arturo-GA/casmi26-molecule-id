# Una identificación recuperada con el atlas público de ICEBERG

En 32 consultas fijadas antes de ver las respuestas, la lista de referencia omitía 14 identidades. El espectro del atlas y la huella de Full1 coincidieron lo suficiente para recuperar **daphnepedunin H** en la última plaza. Ocho listas cambiaron y se conservaron todos los aciertos previos. La ganancia media de MRR@25 fue **+0,00125**. El control con espectros de otras moléculas del mismo panel cambió doce listas y recuperó cero. La regla del atlas por sí sola cambió las 32 listas y recuperó la misma identidad. La prueba secundaria de ascenso al primer puesto no activó ningún cambio. [Resultados con todas las descargas](extended_results.json) · [Ensayo de primer puesto](extended_head_results.json) · [Código de puntuación](rank_atlas.py)

| Colección | Consultas | Omisiones de referencia | Omisiones con estructura en el atlas | Omisiones en top 25 del atlas | Rescatadas / perdidas en el envío simulado |
|---|---:|---:|---:|---:|---:|
| Rypar | 8 | 6 | 1 | 1 | 0 / 0 |
| CIeaD | 8 | 4 | 3 | 0 | 0 / 0 |
| Myco | 8 | 0 | 0 | 0 | 0 / 0 |
| MFSA | 8 | 4 | 4 | 4 | 1 / 0 |

La fórmula elegida coincidió con la fórmula neutra en las 32 consultas. Se exigían una masa compatible y acuerdo de dos de los tres primeros candidatos de la referencia para entrar en el ensayo. La fórmula correcta todavía dejaba fuera del atlas a seis de las catorce respuestas omitidas. En CIeaD, incluso incorporar las seis grandes descargas al análisis conjunto no produjo otro rescate. Se comparó con Exp19 sobre la base reproducida en los tres primeros paneles y sobre el control Full1 local de MFSA. [Selección y comparadores](prepare.py) · [Análisis con el límite inicial](results.json) · [Archivos y verificaciones](atlas/cohort_verification.json)

| Molécula omitida de MFSA | Candidatas distintas | Rango por espectro real | Rango usando donante | Rango por huella en la unión evaluada |
|---|---:|---:|---:|---:|
| daphnepedunin H | 113 | 1 | 46 | 5 |
| edgeworthianin E | 32 | 2 | 28 | 13 |
| daphnepedunin A | 113 | 5 | 56 | 17 |
| pimelea factor S7 | 232 | 11 | 26 | 30 |

Los cuatro compuestos proceden de una misma colección de diterpenoides. El patrón motivó una prueba adicional en las demás consultas elegibles, más tres colecciones de otra procedencia. Las predicciones del atlas proceden del servicio público por fórmula y aducto. [Ensayo de confirmación](../exp62/PROTOCOL.md) · [Colección experimental de MFSA](https://doi.org/10.5281/zenodo.15503081) · [Atlas público](https://iceberg-ms.mit.edu/) · [Confirmación de Enveda](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745134#3556263)

Una comprobación posterior recuperó los SMILES de las 2.414 filas de la ventana del PubChem usado por la base. Cuatro corresponden a daphnepedunin H. Al ordenar esa ventana con Full1, la identidad ya quedó **séptima sin atlas**. El rescate que daba el control más estrecho desaparece con este segundo comparador. El canal original combina también fold0 y un prior, de modo que su posición final exacta sigue dependiendo del replay de 0,531. [Ventana original verificada](../exp62/native_mfsa/pubchem_window_receipt.json) · [Comparación de controles](../exp62/native_mfsa)
