# CASMI 2026, tercera ronda: ingeniería inversa de los equipos de arriba (9-dic-2026, ~22:15 UTC)

Esta ronda es solo investigación: no se lanzó ningún notebook ni envío.

**Fuentes de esta ronda:**
- Tablero público leído en vivo desde el navegador de la PC (top 100 con número de envíos).
- Los 277 temas del foro con todos sus comentarios, filtrados por los usuarios de los 40 primeros equipos.
- Las listas públicas de datasets de esos usuarios.
- El repo (`exp/sesion-8-dic`).
- La web, más un barrido de GitHub y Hugging Face.

## 1. Datos duros

**Tablero (9-dic, ~21:45 UTC).** En la tabla, "envíos" es el total de envíos del equipo.

| Puesto | Equipo | Público | Envíos |
|---|---|---:|---:|
| 1 | Shehab Alshehabi | 0,578 | 384 |
| 2 | Terry and democat | 0,578 | 353 |
| 3 | pjmathematician | 0,575 | 415 |
| 4 | Aneesh & Yash & Vamshi | 0,569 | 171 |
| 5 | trust CV !! | 0,562 | 221 |
| 7 | Oikantik Basu | 0,561 | 85 |
| 9 | trust LB | 0,559 | 168 |
| 10 | **SpectraAI** | 0,558 | **25** |
| 14 | istinetz | 0,552 | 89 |
| 16 | Ben van Dugteren | 0,550 | 71 |
| 27 | DragonDu | 0,546 | 244 |
| 29 | **Harveen Singh Chadha** | 0,545 | **17** |
| 31 | yangxiao1999 (origen de FRNet) | 0,545 | 367 |

El puesto 25 (corte de oro/plata) está en 0,546. El 100, en 0,537.

**Lo que declaran los de arriba en el foro** (las únicas huellas públicas de los 40 primeros):
- **SpectraAI** (n.º 10, hilo [765430](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/765430)): usan el **mismo paquete público que todos** (0,524 rerank, v66ag, scorer v80, sanpier v1, FPNet fold-safe, FR3-25, scorers de bgunshui e ishankarnick, bibliotecas GNPS/MassBank, priors de dmitriigluzdov). Además, un **modelo propio de fragmentación forward (estructura → espectro), preentrenado con MassSpecGym y afinado con `train.parquet`**. Es el único componente que no está en el paquete común.
- **DragonDu** (n.º 27, hilo [765672](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/765672)): el mismo paquete común, más ICEBERG/GLACIER de MassSpecGym, ISDB-LOTUS como fuente de candidatas y "pequeños modelos de reordenamiento propios, entrenados solo con train.parquet".
- **istinetz** (n.º 14, hilo [760387](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/760387)): preguntó por afinar un LLM pequeño. El anfitrión exige que su procedencia sea trazable. Tiene un dataset público `istinetz/v7c-100mol-val` (una validación de 100 moléculas).
- **Shehab Alshehabi** (n.º 1): solo un mensaje sobre las declaraciones de datos, sin contenido técnico.
- Los demás del top 40 no tienen mensajes ni datasets públicos de esta competencia (ninguno de los 27 usuarios revisados, salvo los citados).
- CHU1PC (según la nota del coordinador): GLACIER afinado. No encontré su mensaje en esta pasada.

**Lo que ya hay en nuestro repo:**
- **Los scorers públicos entrenados con train.parquet ya están dentro de la base 0,531** (sanpier v1, popwenman v80, jnliang v7-crossphys / v7-xinst / v9 y v10 fwdfrag / v11-isomercross, ishankarnick x1full / vt*, bgunshui). Verificado en `kernel-metadata.json`.
- **Nunca afinamos un modelo forward con los espectros timsTOF de train.parquet.** Lo más cercano es exp57: un adaptador superficial de intensidades de ICEBERG, entrenado con 2.278 espectros de 1.142 estructuras de Enveda-180 (de 1,15 M espectros y 183 k estructuras disponibles). Optimizaba coseno, no discriminación. El coseno del espectro verdadero subió (0,427 → 0,438), pero la discriminación entre isómeros **empeoró** (primeros puestos 114 → 108 de 190).
- FRNet, la única capa que gana de forma robusta (Exp64, +0,028), es **un modelo discriminativo condicionado al candidato y entrenado con train.parquet**.
- Los modelos propios de R32–R39 eran codificadores de espectro (espectro → huella o recuperación), no modelos forward. Quedaron retirados.

**Literatura que conecta:** GLACIER (Coley lab, [arXiv 2606.29161](https://arxiv.org/abs/2606.29161), NeurIPS 2026) reporta que el **afinado contrastivo** sube la recuperación top-1 en NIST'20 de 38,5 % a 52,5 % (en MassSpecGym, de 69,7 a 70,0). El código está en `coleygroup/ms-pred`, que ya usamos. Los pesos de GLACIER que tenemos son los de MassSpecGym, sin ese afinado sobre nuestros datos.

## 2. Hipótesis ordenadas por evidencia

### H1. La brecha es un modelo forward afinado de forma discriminativa con los espectros timsTOF de train.parquet — evidencia media, la más fuerte disponible
- **Datos que la apoyan:**
  - SpectraAI llega a 0,558 con solo **25 envíos**, así que no es un ajuste al tablero. Declara exactamente esto como su único componente propio.
  - CHU1PC declara GLACIER afinado.
  - El paper de GLACIER muestra que el afinado contrastivo es lo que más sube la recuperación cuando el dominio de prueba difiere del de entrenamiento (NIST: +14 puntos).
  - Nuestra única ganancia robusta (FRNet) es del mismo tipo: discriminativa, condicionada al candidato y entrenada con datos de la competencia.
  - Nuestro adaptador de exp57 falló justamente por optimizar coseno y no discriminación.
- **Inferencias:**
  - Enveda-180 está medido en **el mismo timsTOF** que el test. ICEBERG y GLACIER de MassSpecGym nunca vieron timsTOF ni modo negativo.
  - Un modelo forward afinado puntúa estructuras que no tienen espectro (clases 2 y 3), algo que la búsqueda en bibliotecas no puede hacer.
- **Mecanismo concreto (2,5–3 días):** afinar GLACIER (8 veces más rápido que ICEBERG) desde los pesos de MassSpecGym con:
  - (a) pérdida espectral sobre espectros timsTOF de Enveda-180 [M+H]+ y, si el código lo permite, [M-H]-;
  - (b) **pérdida contrastiva**: por espectro, la estructura verdadera frente a 15–30 isómeros de la misma fórmula sacados de PubChem / COCONUT;
  - separación por InChIKey14 y esqueleto; las 250 de `enveda-np-examples` quedan fuera del entrenamiento como validación.
  Después se usa como votante adicional en la capa de cabeza de Exp64, con la misma protección.
- **Recursos:** `coleygroup/ms-pred` (MIT) con los checkpoints MassSpecGym que ya están en Kaggle (`ahmedberatozer/casmi26-glacier`), la RTX 5070 Ti local o RunPod, y train.parquet.
- **Objeción más fuerte:**
  - Enveda-180 es química sintética tipo fármaco, no producto natural. El afinado puede aprender el instrumento pero también sesgos de esa química.
  - El tiempo es justo: quedan 5 días de cupo y un fallo de ingeniería come 1–2.
  - No sabemos cuánto de los 0,558 de SpectraAI viene de su modelo y cuánto del paquete común.
  - Hay que confirmar que el código contrastivo de ms-pred esté publicado para GLACIER. Si no, se escribe la pérdida a mano (InfoNCE sobre el coseno entre el espectro predicho y el observado).

### H2. Más modelos discriminativos tipo FRNet, entrenados con nuestros propios datos y semillas — evidencia baja a media
- **Datos:** DragonDu llega a 0,546 con "pequeños reordenadores propios". Exp74 mostró que dos FRNet distintos, usados como compuerta de acuerdo, no rescatan nada, pero la mezcla publicada dio +0,0017 (IC cruza cero).
- **Inferencia:** reentrenar FRNet con el script público (`taeyangg4/casmi26-fr3to25-clean`, que trae `fr_train_clean_v1.py`) con 3–5 semillas y promediar logits reduce la varianza del margen de promoción. Los ensambles profundos son lo más robusto ante cambios de dominio ([Ovadia et al. 2019](https://arxiv.org/abs/1906.02530)).
- **Objeción:** más del mismo tipo aporta poco si las semillas comparten sesgos, y es una ganancia menor que H1.

### H3. Los de arriba ajustan al tablero público — evidencia de que pasa, no de cuánto
- Los tres primeros tienen 350–415 envíos (5 por día desde septiembre). El público son ~125 moléculas, y un "+0,005" aparece el 45 % de las veces por ruido ([762779](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/762779)).
- **Inferencia:** parte de la ventaja de 0,575–0,578 sobre 0,531 desaparecerá en el privado. Equipos con pocos envíos y puntaje alto (SpectraAI con 25, Harveen Singh Chadha con 17, Oikantik Basu con 85) son más creíbles como "método real".
- **Implicación:** superar 0,531 en el privado vale medalla aunque el público no lo refleje del todo. No hay que perseguir 0,578.

### H4. Nada más que haya encontrado
- Los perfiles de Kaggle de los 40 primeros no tienen datasets ni notebooks públicos de esta competencia (salvo istinetz). La API de notebooks por usuario está cerrada (401).
- La web no da nada técnico sobre ellos.
- **No hay historial público de puntajes de otros equipos.** Kaggle solo expone el último. El repo tiene instantáneas del tablero del 8 y 9-dic, que muestran pocos saltos. Hacen falta más instantáneas para detectar cambios de método.

## 3. Decidir cuándo confiar en un cambio de primer puesto (pedido del coordinador)

Con ~25 eventos de cabeza en 357 consultas, ningún método estadístico aprendido puede garantizar nada: la predicción conforme y Learn-then-Test ([Angelopoulos et al. 2021](https://arxiv.org/abs/2110.01052)) darían cotas vacías con ese tamaño. Dos ideas que no requieren más etiquetas:
1. **Anclas del propio test como detector de desplazamiento.** Las moléculas del test con coincidencia de biblioteca ≥0,8 (clase 1, quizá 60–110 en el privado) tienen un primer puesto casi seguro *en el dominio real*. Dentro del notebook se mide si FRNet, o el modelo de H1, pone esa respuesta arriba entre sus isómeros. Si la concordancia baja de un umbral fijado en los paneles, se apagan las promociones. Es el mismo principio de Percolator (los aciertos de alta confianza sirven de positivos), y el anfitrión permite procesar el test en conjunto (752297). *Objeción:* la clase 1 es más fácil que la 2 y la 3, y primero hay que medir en los paneles la precisión del líder con coincidencia ≥0,8.
2. **Ensamble de semillas (H2) y abstención si las semillas no coinciden en el ganador.** Es barato si H2 se hace.

## 4. GitHub y Hugging Face (barrido de repos reutilizables)
- **CMSSP** ([CIB-MSLab/CMSSP](https://github.com/CIB-MSLab/CMSSP), Apache-2.0): modelo contrastivo espectro-estructura con **pesos separados para negativo y positivo**. Los datos de entrenamiento no aparecen en el repo; hay que leer el artículo (Anal. Chem.) para descartar NIST antes de probarlo como votante del modo negativo.
- **Receta de preentrenamiento con espectros simulados** ("Separability Is Not Alignability", [arXiv 2610.37979](https://arxiv.org/pdf/2610.37979)): en MassSpecGym, el MRR pasa de ~0,23 a 0,46–0,57 preentrenando con espectros simulados de 5,9 M moléculas. Los propios autores advierten que parte es prior de candidatos. Encaja con H1 como fase previa, pero no cabe en 4 días junto con H1.
- **SpecBridge, MADGEN, DiffMS, MS-BART, MVP:** se apoyan en DreaMS, MIST o generación, líneas ya cerradas, o no tienen pesos localizables. Su valor extra es bajo.
- **"MassSpecGym in the Wild"** ([harrylau/msms-models](https://huggingface.co/harrylau/msms-models)) advierte que varios checkpoints aprenden atajos del pool de candidatos. Refuerza que cualquier modelo nuevo se valide con el control de espectro donante.

## 5. Recomendación
1. **H1 ahora**, en la GPU local o RunPod: afinado contrastivo de GLACIER con Enveda-180 timsTOF y señuelos isómeros. Día 1: datos y señuelos. Día 2: entrenamiento con validación en las 250 de Enveda y los paneles. Día 3: integración como votante protegido en Exp64. Criterio: ganar a Exp64 en el panel ponderado a Enveda con el control de donante por debajo.
2. En paralelo, si sobra GPU: **H2** (3 semillas de FRNet).
3. Mantener Exp64 como final seguro, sea cual sea el resultado.

## Anexo (22:05 UTC): datos de entrenamiento de CMSSP
- El README no los declara. La carpeta `data/` del repo ([enlace](https://github.com/CIB-MSLab/CMSSP/tree/main/data)) contiene `gnps_posl`, `gnps_negl`, `massbank_posl`, `massbank_negl`, `CASMI2016` y `CASMI2017`. Eso apunta a un entrenamiento con GNPS y MassBank (positivo y negativo), con CASMI como prueba. **Es una inferencia, no un dato.**
- No pude abrir el artículo (pubs.acs.org bloquea el acceso automático con una verificación anti-bot).
- **Antes de un envío final**, Arturo o alguien con acceso debe leer la sección de métodos (DOI 10.1021/acs.analchem.4c03724) y confirmar que no hay NIST en el preentrenamiento. Mientras tanto, usarlo solo como experimento local en modo negativo.
