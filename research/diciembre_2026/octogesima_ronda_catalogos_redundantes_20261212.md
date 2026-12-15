# Ronda 80 — ¿Queda algún catálogo de productos naturales que no tengamos?

Fecha: 12-dic-2026. Pregunta: 40 de las verdades fuera del top-25 no tienen estructura en ningún
catálogo nuestro. ¿Sirve de algo añadir más bases de productos naturales?

## Dato: casi todas ya están dentro de COCONUT

COCONUT 2.0 (Nucleic Acids Research, PMC11701633) agrega **63 colecciones** y **695 133
estructuras únicas** en el release de septiembre de 2024. Entre sus fuentes actualizadas están
**NPAtlas, KNApSAcK y SuperNatural 3**. Descarga en coconut.naturalproducts.net y en Zenodo
(10.5281/zenodo.13692394).

**Inferencia.** Añadir NPAtlas, KNApSAcK o SuperNatural a nuestro catálogo es redundante: ya
están. Y como la clase 3 se define justamente por estar ausente de PubChem y de COCONUT, ampliar
con más bases de productos naturales no puede rescatar esas 40 verdades. El carril «más
catálogos» se cierra.

## La única excepción visible: LOTUS

LOTUS (Rutz et al., eLife 2022, PMC9135406): **290 000+ estructuras únicas**, 750 000+ pares
estructura-organismo validados, 40 000+ organismos, **licencia CC0**, alojado en Wikidata con
copia congelada en Zenodo. **No aparece en la lista de fuentes de COCONUT 2.0.** Con el cuidado
debido: que no aparezca en esa lista no demuestra que COCONUT no ingiera Wikidata por otra vía.

Esto se junta con la ronda 78 de forma cómoda: el archivo de ISDB que ya propuse trae las claves
de LOTUS **y** sus espectros predichos. Un solo censo responde las dos preguntas: cuántas
estructuras nuevas aporta LOTUS al pool, y qué cobertura de espectros predichos tendría el canal
de reordenación.

## Qué queda para ampliar cobertura, entonces

1. **Catálogo generado** (G73): el conjunto de 67 M estructuras tipo producto natural del LSTM
   entrenado con COCONUT. Es el único que puede contener estructuras que ninguna base publica.
   Coste: diluye el pool (±20 ppm a m/z 350 añade ~940 candidatas frente a una mediana actual de
   70, unas diez veces más).
2. **LOTUS/Wikidata**, con el censo de arriba.
3. Nada más. Las bases de productos naturales abiertas que quedan ya están dentro de COCONUT.

## Fuentes

- https://pmc.ncbi.nlm.nih.gov/articles/PMC11701633/ (COCONUT 2.0, 63 colecciones, 695 133)
- https://pmc.ncbi.nlm.nih.gov/articles/PMC9135406 (LOTUS, 290 000+, CC0)
- Ronda 78: investigacion/septuagesimoctava_ronda_espectros_in_silico_isdb_20261212.md
