# Ronda 61 — MSnLib: espectros públicos de referencia en modo negativo

Fecha: 2026-12-12. **Dato** = verificado con fuente; **inferencia** = mía.

## Por qué miro aquí

**Dato (nuestro).** La biblioteca de referencia que usan A y B es train positivo + ExtLib sin
NIST14. En las **33 listas ciegas en modo negativo** el canal de referencia no aporta nada,
y el conjunto ciego rinde MRR 0.296 frente a 0.447 de las cubiertas.

**Dato (ronda 58).** El modelo abierto de FIORA está entrenado precisamente con **MSnLib v7**,
lo que me llevó a mirar qué es esa biblioteca por sí misma, no como dato de entrenamiento.

## Lo que es MSnLib (dato)

*MSnLib: efficient generation of open multi-stage fragmentation mass spectral libraries*,
**Nature Methods** 2025 (s41592-025-02813-0; PMC12510872):

- **Más de 2.3 millones de espectros MSn y más de 357 000 espectros MS2, sobre 30 008
  moléculas pequeñas únicas.**
- Polaridad: **más de 12 200 compuestos detectados solo en positivo, más de 3 400 solo en
  negativo y unos 14 300 en ambos.**
- Instrumento: **Thermo Orbitrap ID-X** con inyección de flujo. **No hay timsTOF.**
- Licencias: archivos crudos y mzML en Zenodo bajo **CC BY 4.0**; las bibliotecas espectrales
  (.mgf y .json) en Zenodo bajo **CC BY 4.0**; en MassIVE (MSV000094528) bajo **CC0 1.0**;
  código y metadatos en GitHub bajo **MIT**.
- En GNPS están publicadas como **MSNLIB-POSITIVE** y **MSNLIB-NEGATIVE**.
- Origen químico: siete colecciones **comerciales de cribado** — MCEBIO, MCESCAF y MCEDRUG
  (MedChemExpress), ENAMDISC y ENAMMOL (Enamine/Molport), OTAVAPEP (OTAVAchemicals) y
  **NIHNP**, una colección de productos naturales del NIH.

**Procedencia: limpia.** Nada de NIST, licencias explícitas y permisivas.

## La objeción que hay que decir antes de proponer nada

**Inferencia.** El espacio químico es el problema. Seis de las siete colecciones son
bibliotecas de cribado farmacéutico; nuestro test es de productos naturales de Enveda. Es
plausible que la intersección con nuestras verdades sea pequeña, y la única colección
afín (NIHNP) es una parte menor. Además el instrumento es Orbitrap, no timsTOF.

Por eso **no** propongo meterla a la cola por delante de F57, G58 y X55. La propongo como
candidata con censo primero, y el censo es lo que decide si vale la pena.

## Propuesta L61 (censo primero, barata, sin entrenamiento)

1. **Censo (minutos, decide todo).** Descargar en la PC las bibliotecas .mgf de MSnLib
   (CC BY 4.0) y contar, por InChIKey14: cuántas de las **357 verdades limpias** están en
   MSnLib; cuántas de las 33 negativas ciegas; y cuántos **candidatos** de nuestros pools
   aparecen en MSNLIB-NEGATIVE. Si las verdades son ~0 y los candidatos pocos, la línea se
   cierra con el número escrito y no se gasta nada más.
2. **Solo si el censo da cobertura de candidatos.** Añadir MSNLIB-NEGATIVE como espectros de
   referencia **únicamente** para las 33 listas negativas, como canal de analogía (no de
   identidad): la verdad casi seguro no está, lo que puede estar es un vecino.
3. Fusión con la convención Iter17 (z dentro de la lista sobre finitos, media de columna al
   ausente), una sola λ elegida en una mitad estratificada y leída en la otra. Sin filtrar.
4. **Criterio:** ΔMRR con IC95 > 0 en la mitad no usada, y control en las listas cubiertas
   para verificar que no daña.

**Encaje con X55.** Si X55 (MS2DeepScore 2, que cruza polaridad) llega a medirse, MSnLib
cambia su alcance: hoy el cruce de polaridad proyecta desde una biblioteca **positiva**; con
MSNLIB-NEGATIVE habría vecinos en la **misma** polaridad que la consulta, que es el caso en
el que el modelo fue validado y rinde mejor. **Inferencia:** L61 es más valiosa como insumo
de X55 que por sí sola.

## Fuentes

- MSnLib, *Nature Methods* 2025, https://www.nature.com/articles/s41592-025-02813-0 y
  https://pmc.ncbi.nlm.nih.gov/articles/PMC12510872/
- Depósitos citados en ese artículo: Zenodo (CC BY 4.0), MassIVE MSV000094528 (CC0 1.0),
  GNPS MSNLIB-POSITIVE / MSNLIB-NEGATIVE.
- Nota operativa: Zenodo y MassIVE están bloqueados desde mi entorno; la descarga va a la PC.
