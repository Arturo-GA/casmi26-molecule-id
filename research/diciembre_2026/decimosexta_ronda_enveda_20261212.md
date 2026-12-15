# CASMI 2026, ronda 16: qué recursos propios de Enveda sirven para el test oculto (12-dic-2026, ~05:30 UTC / 00:30 Perú)

**Pedido:** cómo es el test oculto y qué recursos de Enveda o de los organizadores ayudan a acertarlo.

Esta ronda fue a la fuente: la organización de GitHub de Enveda, sus 42 publicaciones en PubMed y sus depósitos en Zenodo. **[dato]** = leído en la fuente; **[inferencia]** = razonamiento propio.

**Resultado en una línea:** hay un recurso nuevo, barato y de los propios organizadores que vale la pena medir hoy (HSQC-Atlas, 8.815 estructuras de productos naturales de plantas sacadas de la literatura, publicado el 27-nov-2026, 32 MB). Lo demás que encontré es de valor bajo o nulo, y lo digo con su razón.

---

## 1. Lo nuevo: el inventario público de Enveda tiene 38 repositorios, varios de diciembre de 2026

**[dato]** `github.com/enveda` tiene 38 repositorios públicos. Los movidos durante la competencia: `tims-bench` (7-dic), `nmr-dept-similarity` (7-dic), `guild` (7-dic), `HSQC-Atlas` (1-dic). Antes: `acanthaceae-chemotaxonomy`, `chemical-space-estimation`, `plant-chemical-space`, `weighting-spectral-similarity`, `enveda-180`, `spec2tax`, `mspaint`, `alphatims`, `timsconvert`, `DreaMS-Enveda` (archivado), `ccs-prediction`.

**[inferencia]** Las rondas anteriores solo habían visto `weighting-spectral-similarity` (la F-1 de la ronda 5) y `enveda-180`. Los cuatro de diciembre no estaban revisados por nadie en el proyecto.

Descartados de entrada, con razón: `guild` es un orquestador de docking proteína-ligando; `nmr-dept-similarity` y `NMR-Networking` son de RMN; `tIFAr` es imputación de datos faltantes; `modbioterp-enveda` es un taller de ML con datos de proteínas; `spec2tax` predice la clase taxonómica de la muestra (Mammalia / Magnoliopsida…), granularidad demasiado gruesa para elegir entre isómeros; `mspaint`, `alphatims` y `timsconvert` son utilidades de datos crudos de Bruker, y nosotros recibimos espectros ya centroidizados.

---

## 2. P-1. HSQC-Atlas: 8.815 productos naturales de plantas, "la mayoría ausentes de COCONUT" — **lo único que recomiendo medir hoy**

**[dato]**
- Repositorio [enveda/HSQC-Atlas](https://github.com/enveda/HSQC-Atlas), datos en [Zenodo 24566286](https://zenodo.org/records/24566286), versión v1 del **27-nov-2026**, licencia **CC BY 4.0**, **32,6 MB en total**.
- Contenido: `structures.csv` (3,1 MB), `organisms.csv`, `papers.csv`, `spectra.csv`, `hsqc_peaks.csv`.
- Descripción del propio depósito: unos 212.570 pares ¹H-¹³C de **8.815 productos naturales únicos**, extraídos de **2.657 artículos de acceso abierto**, y "**la mayoría de estas estructuras están ausentes de COCONUT**" y de las otras bases de RMN comparadas.
- Autores: Debnath, **Domingo-Fernández**, Bhandare, Macherla, Gottumukkala, **Allen**, **Misra** — el mismo grupo de Enveda que firma los demás recursos de la empresa. Preprint ChemRxiv [10.26434/chemrxiv.15012960/v1](https://doi.org/10.26434/chemrxiv.15012960/v1).
- Curaduría (leída en `hsqc_atlas/constants/scope.py` y `hsqc_atlas.py`): solo plantas con identificador GBIF, solo artículos con licencia abierta (CC BY, CC BY-SA, CC BY-ND, CC0), estructura identificada por **InChIKey completo** con SMILES, y se **excluyen** explícitamente los compuestos sintéticos, los artefactos de extracción y los iones de fragmentación. Se **conservan** los derivados que un artículo preparó a partir de un compuesto aislado.

**[inferencia] Por qué esto puede mover la aguja y lo demás no.** La ronda 15 concluyó que el margen grande no está en reordenar, sino en **que entren candidatas correctas que hoy no entran**. Nuestro catálogo son PubChem + COCONUT (725.059 representaciones). HSQC-Atlas es la única fuente que he visto que cumple las cuatro condiciones a la vez:
1. Son **estructuras de productos naturales de plantas**, la química exacta del test.
2. Son estructuras **extraídas de figuras, tablas y texto de artículos**, que es justo la población que no llega a las bases de datos. El anfitrión dijo que la clase 3 no está en PubChem ni en COCONUT; esta es la fuente más cercana a ese hueco que existe en público.
3. Las curó **el propio equipo de Enveda**, dos semanas antes del cierre.
4. Cuesta 32 MB y una hora de trabajo. Añadir ≤ 8.815 estructuras a un catálogo de 725.059 **no diluye nada** (+1,2 %), así que el riesgo a la baja es prácticamente nulo. Eso es exactamente la forma de apuesta que pide `decision_medalla_20261210.md`: maximizar P(Δ > 0) sin arriesgar los primeros puestos seguros.

### Actualización del 12-dic, 13:30 UTC: leí el propio `structures.csv` sin descargarlo

**[dato]** El archivo se puede leer como texto desde aquí aunque `zenodo.org` esté bloqueado para descargas. Su cabecera es:
`inchikey,inchi,smiles_final,pubchem_cid,npclassifier_pathway,npclassifier_superclass,npclassifier_class`.

O sea que **el propio archivo dice si cada estructura tiene CID de PubChem**, que es exactamente la pregunta que decide el valor de P-1. Conté en dos tramos distintos del archivo:
- de las **primeras 100 filas de datos, 98 tienen el campo `pubchem_cid` vacío**;
- en un tramo del medio del archivo, de 59 filas, **solo 3 tienen CID**.

**[inferencia]** Los dos tramos coinciden: alrededor del **95-98 % de las 8.815 estructuras no tienen CID de PubChem**. Si eso se confirma sobre el archivo entero, son unas **8.400 estructuras de productos naturales de plantas ausentes de PubChem**, y por la definición del anfitrión, lo que no está en PubChem es **clase 3**. Es lo más parecido a un catálogo público de clase 3 que existe, y lo hizo el laboratorio del anfitrión.

**Caveat honesto:** un `pubchem_cid` vacío puede significar "no está en PubChem" o "no lo resolvimos". No sé cuál de las dos. Y mis cuentas salen de leer unas 390 de las 8.815 filas, un 4 %, a través de un lector automático: son aproximadas. La comprobación definitiva es el cruce por InChIKey14 contra nuestro pool, que es el paso 2 de la medición.

El archivo trae además las etiquetas de **NPClassifier** (pathway, superclass, class) por estructura, así que se puede filtrar la inserción por vía biosintética sin calcular nada.

**[inferencia] Tamaño esperado, sin adornos.** "Ausentes de COCONUT" no es lo mismo que ausentes de PubChem, y muchos productos naturales de la literatura sí están en PubChem, donde ya los tenemos. La ganancia real es solo sobre las consultas cuya respuesta está en HSQC-Atlas y **no** en nuestro pool. Si de las 8.815 un 30-60 % fueran nuevas para nosotros, y suponiendo que el test cae en la región enriquecida de la literatura reciente de fitoquímica, espero entre **0 y 4 moléculas del test** recuperadas, es decir entre **0 y +0,015 de MRR privado** (cada primer puesto nuevo vale ~0,0036 en 276 moléculas). Lo más probable es 0 o 1. Es un billete de lotería barato, no una mejora demostrada. Hasta que no se haga el cruce de InChIKey14 no hay número.

**Medición propuesta (orden exacto, todo barato):**
1. Bajar el Zenodo (32 MB) en la máquina de Arturo. **En mi contenedor `zenodo.org` está bloqueado por la política de red**, así que esto lo tiene que hacer el hilo de experimentos o Arturo.
2. Calcular InChIKey14 de los SMILES de `structures.csv` y cruzarlos contra el pool actual (PubChem congelado + COCONUT dic-2026 + extlib + train). **Reportar cuántas son nuevas.** Si son menos de ~500, el techo es despreciable y se cierra aquí.
3. Para las nuevas, ver cuántas caen en la ventana de 20 ppm de alguna consulta del test visible, separando las consultas **con** y **sin** coincidencia fuerte de biblioteca.
4. Si hay candidatas en ventana: insertarlas **solo en la cola (puestos 23-25) y solo en consultas sin coincidencia de biblioteca**, con el líder protegido. Criterio: ΔMRR ≥ 0 y cero pérdidas en CIeaD y en las 294; en el panel enmascarado, ΔMRR > 0.
5. `organisms.csv` da la especie de cada estructura. Si alguna recuperación cae en las familias que Enveda perfila (Acanthaceae, Lamiaceae; ver sección 4), es señal adicional, no prueba.

**Elegibilidad:** **[dato]** CC BY 4.0, público y gratuito para cualquier participante, sin nada derivado de NIST (son datos de RMN y estructuras de literatura abierta). **[inferencia]** Debería ser elegible, pero es una **fuente nueva**, no "una versión más reciente de las fuentes de train.parquet" (que es lo que el anfitrión autorizó en el hilo 750684). Hay que **declararla** donde la competencia exija declarar datos externos, y conviene que el paquete de reproducibilidad la liste con su DOI y licencia.

---

## 3. P-2 y P-3: los otros dos recursos de Enveda, con su valor real (bajo)

### TIMS-Bench (7-dic-2026): espectros timsTOF Pro2 propios de Enveda de 45 estándares de productos naturales

**[dato]** [enveda/tims-bench](https://github.com/enveda/TIMS-Bench), datos en [Zenodo 20816379](https://zenodo.org/records/20816379) (v1.0.0, 23-jun-2026, **CC BY 4.0**, 9,1 GB), preprint [10.64898/2026.05.23.724673](https://doi.org/10.64898/2026.05.23.724673). Autores: Rajkumar, Gadiya, Deleray, **Dorrestein**, **Domingo-Fernández**, **Misra** (UCSD + Enveda).
- 13 conjuntos: 10 públicos de timsTOF (MassIVE, MetaboLights, Metabolomics Workbench) y 3 de verdad conocida.
- El de verdad conocida que importa: **45 productos naturales de plantas comprados comercialmente, corridos individualmente a 50, 100 y 200 ng en un timsTOF Pro2 propio de Enveda**, C18 en fase reversa, **4D PASEF**, modo positivo. Masas ~124-505 Da; clases: alcaloides, fenilpropanoides, fenoles, flavonoides, triterpenoides. Depósito MSV000101619.
- Los otros dos: biblioteca de fármacos ReFRAME (~4.723 compuestos, timsTOF Pro2, MSV000098263) y plasma NIST SRM 1950 con 126 metabolitos añadidos (MSV000101615).
- El repositorio espera en `data/library_spectra/` los archivos `plant_spikein_lib.pq`, `nist_srm_spikein_lib.pq`, `reframe_spikein_lib.pq` y un `all_sorted_library_spectra.parquet` combinado.
- Su paso de anotación usa coseno, entropía espectral y **similitud DreaMS**.

**[dato] Aviso de cumplimiento, importante:** el preprint dice que la biblioteca combinada de referencia incluye **NIST23**. Por tanto `all_sorted_library_spectra.parquet` es **inutilizable** para nosotros. `plant_spikein_lib.pq` (las medidas propias de los 45 estándares) debería ser limpio, pero **hay que verificar su procedencia archivo por archivo antes de tocarlo**. MSV000101619 y MSV000101615 estaban **privados** en MassIVE cuando los consulté; lo público es el Zenodo procesado.

**[inferencia] Valor real: bajo.** Ya tenemos `enveda-np-examples`: 250 moléculas y 1.184 espectros del **mismo instrumento y el mismo pipeline que el test**. 45 estándares comerciales añaden poco, son todos de clase 1 (están en PubChem) y no dicen nada sobre novedad. Lo único que aportaría es confirmar parámetros de adquisición (4D PASEF, C18, la rampa de energía está en el Texto Suplementario 3, que no pude leer). **No lo recomiendo con 2,5 días restantes**, salvo que alguien quiera un panel extra de cordura y los 9,1 GB sean gratis.

### chemical-space-estimation: estructuras predichas de novo de 1.018 especies de plantas

**[dato]** [enveda/chemical-space-estimation](https://github.com/enveda/chemical-space-estimation), paper *GigaScience* 2025 ([PMC11970369](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11970369/)), datos en [Zenodo 14940366](https://zenodo.org/records/14940366): **CC0**, un único `unknown_chemical_space_paper.zip` de **16,7 GB**.
- Parte de ENPKG: 1.018 especies de plantas, 831.778 rasgos, filtrados a 335.377 rasgos [M+H]+.
- Para cada rasgo generan predicciones **de novo con MS2Mol** y con **CSI:FingerID**, más un híbrido. Los notebooks 7 y 8 leen un parquet de `ms2mol` con los SMILES predichos.
- Conclusión del paper: el espacio químico de las plantas estaría entre 1,5 y 25,7 millones de compuestos, y "más del 99 % del espacio fitoquímico sigue sin explorar".

**[inferencia] Valor real: bajo-medio, y por debajo de la S-1 de la ronda 13.** Es la única fuente de *estructuras fuera de catálogo* hecha por Enveda, y eso es atractivo por procedencia. Pero son predicciones de novo: el propio paper las usa para **contar**, no para identificar, porque la exactitud estructural por molécula es baja. Añadir cientos de miles de SMILES mayormente equivocados diluye el pool, así que solo serviría restringido (misma fórmula + Tanimoto alto a un análogo espectral), igual que la S-1. Y la S-1 (biblioteca generada de 67 M de Tay et al., con un 37 % de recuperación medida sobre reserva) **tiene mejor evidencia y mejor relación costo/beneficio**. Sumado a los 16,7 GB de descarga, **no lo recomiendo antes del 14-dic**.

---

## 4. Lo que estos recursos sí confirman sobre el perfil del test

**[dato]** `acanthaceae-chemotaxonomy` es el código del *Chemotaxonomic Map of Labdane Diterpenoids in Acanthaceae* (J Nat Prod 89:2436, 2026; PMID 42913394). No pude leer el artículo: pubs.acs.org está de pago y el PDF no se abrió desde aquí. Lo que ya tenía la ronda 5 es que estudia 31 géneros de Acanthaceae, Lamiaceae y Poaceae.

**[inferencia]** Junto con las patentes (withanólidos, labdanos, sesquiterpenos) y la mezcla de vías de `enveda-np-examples`, el perfil del test del 9-dic (`perfil_test_privado_20261209.md`) **no cambia**: fitoquímicos de plantas medicinales, terpenoides sobredimensionados respecto a COCONUT, timsTOF sin CCS. No encontré nada que justifique mover los pesos del JSON del perfil.

---

## 5. Resultado negativo que conviene dejar escrito

**[inferencia, con base en datos]** Busqué una fuente pública que contenga las respuestas de la clase 3 y concluyo que **no existe, y que no puede existir por construcción**:
- La nota de prensa dice que el test incluye compuestos "nunca aislados ni caracterizados", salidos de las plataformas de aislamiento y perfilado de Enveda.
- El anfitrión confirmó que la clase 3 no está en PubChem ni en COCONUT, y que no publicará la composición del test.
- Los compuestos de las patentes de Enveda llegan a PubChem vía SureChEMBL, así que lo patentado ya es clase 2 y ya está cubierto; no es una vía a la clase 3.
- Las 42 publicaciones de Enveda en PubMed no incluyen ningún reporte de estructuras nuevas aisladas por su plataforma. Sus repositorios de diciembre son de docking, RMN y benchmarking de software, no de estructuras nuevas.

**Conclusión operativa:** no vale gastar más horas buscando un catálogo que contenga las respuestas de la clase 3. Lo que queda del lado de Enveda es (a) ampliar el catálogo por los márgenes con fuentes de literatura como HSQC-Atlas, y (b) **restringir mejor el generador**, que es donde la ronda 15 ya señaló el techo alto. Esta ronda no cambia esa prioridad: **R-1 (inserción condicional del bloque VT) sigue siendo la propuesta más valiosa del proyecto**, y P-1 es un añadido barato e independiente.

---

## 6. Para el hilo de experimentos, por prioridad

| Id | Qué | Costo | Criterio |
|---|---|---|---|
| **P-1** | HSQC-Atlas (Zenodo 24566286, 32 MB, CC BY 4.0): cruzar InChIKey14 contra el pool; si hay estructuras nuevas en ventana de 20 ppm, insertarlas solo en la cola y solo en consultas sin coincidencia de biblioteca | 1-2 h, CPU | Nº de estructuras nuevas primero. Luego ΔMRR ≥ 0 y cero pérdidas en CIeaD y las 294; ΔMRR > 0 en el enmascarado |
| — | **R-1** de la ronda 15 (inserción condicional del bloque VT) sigue por delante de P-1 en valor esperado | bajo | ya definido en la ronda 15 |
| P-2 | TIMS-Bench: **no recomendado** antes del 14-dic (9,1 GB, 45 estándares de clase 1, riesgo NIST23 en la biblioteca combinada) | — | — |
| P-3 | chemical-space-estimation / MS2Mol: **no recomendado** antes del 14-dic (16,7 GB, predicciones de novo). Si se quiere una capa generada, la S-1 de la ronda 13 es mejor | — | — |

**Nota de ejecución:** `zenodo.org` está bloqueado en mi contenedor, así que las tres descargas tienen que salir de la máquina de Arturo o del hilo de experimentos. Yo verifiqué todo lo anterior leyendo las páginas de los depósitos y el código de los repositorios desde `raw.githubusercontent.com`, no los archivos de datos.

## Fuentes

[enveda/HSQC-Atlas](https://github.com/enveda/HSQC-Atlas) · [Zenodo 24566286](https://zenodo.org/records/24566286) · [preprint HSQC-Atlas](https://doi.org/10.26434/chemrxiv.15012960/v1) · [enveda/TIMS-Bench](https://github.com/enveda/TIMS-Bench) · [Zenodo 20816379](https://zenodo.org/records/20816379) · [preprint TIMS-Bench](https://doi.org/10.64898/2026.05.23.724673) · [enveda/chemical-space-estimation](https://github.com/enveda/chemical-space-estimation) · [Zenodo 14940366](https://zenodo.org/records/14940366) · [Defining the limits of plant chemical space](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11970369/) · [organización Enveda en GitHub](https://github.com/orgs/enveda/repositories) · [publicaciones de Enveda en PubMed](https://pubmed.ncbi.nlm.nih.gov/?term=Enveda%5BAffiliation%5D&sort=date)
