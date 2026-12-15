# Ronda 32 — Quién cubre la cola de masa alta del test

Fecha: 2026-12-12 (hora de Perú). Hilo: "Averiguar cómo es el test oculto".
Continúa la ronda 31 (el test llega a 1.159 Da). Sin navegador: todo leído con búsqueda y lectura
web directa sobre hosts permitidos.

## La pregunta

El test tiene masas monoisotópicas de **157 a 1.159 Da** (dato oficial, ronda 31). Nuestro pool son
tres canales: **COCONUT**, **PubChemLite** y las estructuras de `train.parquet` (más ChEBI/LMSD).
¿Cuál de los tres cubre la banda de 700 a 1.159 Da?

## PubChemLite: sesgado **en contra** de la cola alta, por construcción

**[dato]** Su propia página (`pubchemlite.lcsb.uni.lu`) dice que es *"un subconjunto de 470.275
compuestos de PubChem"*, **seleccionado por las categorías principales de la página de Tabla de
Contenidos (TOC)**: información agroquímica, fármacos y medicación, seguridad y peligros,
toxicidad, entre once categorías. Va anotado con recuentos de literatura (PMID) y de patentes.
**No declara ningún corte de peso molecular ni de número de átomos.**

**[inferencia]** El criterio de selección **no es químico, es de anotación**: entra lo que tiene
literatura, patentes y fichas de seguridad. Eso favorece fármacos, agroquímicos y contaminantes, y
**excluye estructuralmente** justo lo que el test busca: productos naturales oscuros, y sobre todo
**glicósidos grandes**, que casi no tienen patentes ni fichas de toxicidad. O sea que PubChemLite
no es solo "más pequeño que PubChem": está sesgado en la dirección contraria a la del test.

**[dato, accionable]** Son **470.275** compuestos hoy, y nuestro canal usa **385.760**.
Hay una versión más nueva y más grande (+22 %), y el reglamento permite datos públicos externos.
Es una ampliación barata, **pero con el sesgo de arriba**: no esperar de ella la cola alta.

## COCONUT: es el único que puede cubrirla, y trae dos regalos

Del artículo de COCONUT 2.0 (PMC11701633):

**[dato] No declara ningún corte de masa ni de número de átomos.** De ~1,5 millones de entradas
importadas quedaron 1.022.536 en la tabla y **695.133 estructuras únicas** en la versión de
septiembre de 2024.

**[dato] Dos cosas que nos sirven directamente:**

1. **Los azúcares no se filtran**, y COCONUT calcula como descriptor **"la presencia o ausencia de
   restos de azúcar"**. Es una **etiqueta gratis para priorizar glicósidos**, igual que
   `npclassifier_pathway` lo es en HSQC-Atlas (ronda 27). Si la cola alta del test son glicósidos,
   ese campo permite ordenar candidatas en la banda 700-1.159 Da sin calcular nada.
2. **COCONUT elimina las entradas de varios componentes.** Esto confirma por el otro lado la ronda
   23: las candidatas con contraión (fallo garantizado bajo la métrica) **no vienen de COCONUT**;
   vienen de PubChemLite o de las estructuras de train. Acota dónde buscar el problema de C-9/C-10.

**[dato] Lo que COCONUT descarta por política** y que ya anoté en la ronda 17: compuestos
sintéticos como los fluorados, las sulfonamidas, los derivados de fármacos y las entradas de varios
componentes. Y: *"las estructuras con estereocentros completamente indefinidos que tenían variantes
estereoquímicas bien definidas de otras fuentes fueron eliminadas"*. **Esto último nos da igual**:
la métrica borra el estereo (rondas 28 y 30), así que esa poda no nos quita ninguna identidad.

## Lo que cambia en la medición M-1

La ronda 31 pedía el histograma de masas del pool. Con esto, la medición se afina y se vuelve más
informativa:

1. **Por encima de 700 Da, qué fracción de las candidatas del pool viene de cada fuente**
   (COCONUT / PubChemLite / train / ChEBI-LMSD). La predicción es que es **casi todo COCONUT**.
   Si resulta que en esa banda el pool es raquítico, el problema no se arregla ampliando
   PubChemLite.
2. **Cuántas de las candidatas por encima de 700 Da tienen el descriptor de azúcar de COCONUT.**
   Si la mayoría lo tiene, la inferencia de la ronda 31 (glicósidos) queda apoyada con datos
   nuestros, y el descriptor pasa a ser una perilla de orden utilizable.
3. Lo demás de M-1 sigue igual: MRR estratificado por masa y revisar que ninguna etapa tenga un
   corte superior por debajo de 1.159 Da.

## Lo que esto NO dice

- **No he medido nada del pool**: no tengo el catálogo en este contenedor. Todo lo de arriba es
  lectura de las fuentes y una inferencia sobre el sesgo de PubChemLite, explícitamente marcada.
- El recuento de 470.275 sale de la página de PubChemLite (copia almacenada del 12-dic); **no he
  verificado qué versión exacta usa nuestro canal de 385.760** ni si la diferencia son compuestos
  nuevos o un recuento distinto.
- COCONUT no publica recuentos por clase química, así que no puedo contrastar el perfil de la
  ronda 27 contra COCONUT.
- No se tocó ningún archivo del repositorio ni ninguna submission, ni se usó el navegador.

Fuentes: [PubChemLite](https://pubchemlite.lcsb.uni.lu/) ·
[COCONUT 2.0 (PMC11701633)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11701633/)
