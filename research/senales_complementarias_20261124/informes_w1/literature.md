# Barrido de literatura externa (24-nov-2026): señales complementarias a la línea pública

Solo lectura. Marcas: **[H]** = hecho medido o declarado por la fuente citada; **[I]** = interpretación mía.
Contexto propio usado: `research/nist_update/PAPERS.md` (corte 4-oct), `research/review_20261123/FORO.md`, notebook público 0,509 (`research/external/public_bases_20261124/ishankarnick_.../*.ipynb`) y `research/external/extlib_gnps_full/ext_meta.parquet`.

## Resumen

1. La palanca con mejor relación coste/medición es la **clase 1 entre instrumentos**: el overlay de biblioteca externa es la única capa de primer puesto que ganó en público (umbral de coseno 0,85→0,80: +0,006 [H]), y usa solo coseno. Entropía/Flash, MS2DeepScore 2.0 y DreaMS-ssl son alternativas permitidas que nadie usa en público.
2. Para el ~40 % de respuestas ausentes: un **segundo generador (MS-GPT)** para exigir consenso con FRIGID antes de insertar en el puesto 2, más dos fuentes físicas que la línea pública no usa: el **atlas ICEBERG de PubChem** (permitido como biblioteca) y la **ISDB CFM-ID 4** de productos naturales, que tiene modo negativo.
3. Checkpoints **entrenados con productos naturales (NPLIB1)** ya publicados y sin probar por nosotros: `mist_canopus_*`, `iceberg_canopus_*` y el adaptador NPLIB1 de MS-GPT.
4. Las cifras de los benchmarks están infladas: FRIGID revisó a la baja sus números (13,3 % en NPLIB1, no 25 %).

Filtro del anfitrión [H] (FORO.md): están **prohibidos** NIST, los pesos derivados de NIST y SIRIUS/CSI:FingerID. Están **permitidos** MassSpecGym y los modelos entrenados con él, MIST, CFM-ID 4 y sus espectros simulados, DreaMS `ssl_model.ckpt`, COCONUT, NPAtlas y ChEBI, y el atlas ICEBERG como biblioteca si se incluye el código de descarga.

## Lista corta priorizada (valor complementario esperado para un test cargado de productos naturales)

**1. Emparejamiento de biblioteca robusto entre instrumentos (clase 1)**
- *Qué aporta:* tres comparadores alternativos al coseno: búsqueda por entropía/Flash "hybrid" (fragmentos más pérdidas neutras), MS2DeepScore 2.0 (similitud aprendida, también entre polaridades) y embeddings de DreaMS `ssl_model.ckpt`. Sirve para recuperar aciertos timsTOF→Orbitrap/QTOF que el coseno pierde.
- *Evidencia [H]:* la entropía superó a 42 métricas en 434k espectros (Li et al. 2021, https://www.nature.com/articles/s41592-021-01331-z). MS2DeepScore 2.0 predice Tanimoto dentro de una polaridad y entre ellas (https://www.biorxiv.org/content/10.1101/2024.03.25.586580). No encontré ningún estudio timsTOF frente a Orbitrap.
- *Licencia y datos:* MS2DeepScore es Apache-2.0 (modelos en https://zenodo.org/records/17826815); las páginas que leí no dicen con qué datos se entrenó el modelo dual. DreaMS es CC BY 4.0 (https://zenodo.org/records/10997887) y está preentrenado con GeMS (MassIVE). `embedding_model.ckpt` no declara sus datos, así que no usarlo: el permiso del anfitrión cubre solo `ssl_model.ckpt`.
- *Coste:* CPU, milisegundos por consulta; DreaMS necesita GPU.
- *¿En la línea pública?* No: el notebook 0,509 usa coseno (46 menciones) y ninguna de entropía.
- *Prueba [I]:* el panel natural es enveda-np-examples (timsTOF, el mismo pipeline que el test; el 86 % tiene referencias públicas) contra las bibliotecas públicas, con FDR fijo. Si encuentra 1–2 aciertos más de clase 1 en el leaderboard, eso equivale a +0,004–0,016.

**2. Segundo generador para consenso en GEN-INSERT: MS-GPT** (https://github.com/VIKI623/MS-GPT)
- *Qué aporta:* un decodificador distinto (SAFE-GPT de 150,1 M de parámetros, con adaptadores LoRA alineados al posterior de MIST), que consulta una banda de umbrales y ordena por consenso de frecuencia. Insertar solo cuando FRIGID y MS-GPT coinciden.
- *Evidencia [H], README actual con los MIST oficiales:* NPLIB1 top-1/top-10 17,09/27,59 %; MassSpecGym 10,22/13,21 %. FRIGID-base revisado da 13,31/20,15 y 8,21/9,82 (https://github.com/coleygroup/FRIGID). Las cifras del paper (29,76/23,91) están superadas.
- *Licencia y datos:* Apache-2.0. Datos declarados: MassSpecGym, NPLIB1 y 100 M de moléculas sin espectro; no menciona NIST.
- *Pesos:* paquete en SJTU Cloud; espejos en Hugging Face (`nielsr/MS-GPT-SAFE-GPT-Base`, `-MLM`, adaptador MassSpecGym). El adaptador NPLIB1 parece estar solo en el paquete (sin verificar).
- *Coste:* no publicado; 100 muestras por espectro (20 consultas × 5). Referencia: FRIGID-base tarda 6,6 s por espectro en una RTX 6000 Ada.
- *¿En la línea pública?* No.
- *Alternativas:* MS-BART (pesos en Figshare, admite `mist_msg.pt`/`mist_canopus.pt`, 7,45 % en NPLIB1; https://github.com/OpenDFM/MS-BART); DualLGD (código y pesos en https://github.com/du-lab-data-science/DualLGD; dice 34,37 % NPLIB1 y 23,89 % MassSpecGym, pero arranca del MIST publicado con DiffMS, el señalado por el error de máscara → cifras dudosas); DiffMS (MIT, Zenodo 23542112; 131 s por espectro, no cabe en la corrida).
- *Lectura [I]:* aporta precisión, no cobertura: en productos naturales nuevos acertamos 1 de 22.

**3. Atlas ICEBERG de PubChem** (https://iceberg-ms.mit.edu/)
- *Qué aporta [H]:* espectros predichos para 91.424.208 estructuras de PubChem, sin las de NIST'23. Según el hilo del anfitrión (D/745134) el modelo está entrenado con NIST'23; la página no lo dice. Es un juez físico independiente y probablemente mejor que los ICEBERG/GLACIER entrenados con MassSpecGym que usa la línea pública.
- *Evidencia [H]:* ICEBERG 2025 en NIST'20 `[M+H]+`: top-1 40,0 %, 33,5 % en el split por andamio (https://www.biorxiv.org/content/10.1101/2025.05.28.656653). No hay cifras en productos naturales timsTOF.
- *Límites [H]:* solo `[M+H]+` y `[M−H]−`; NCE de 5 a 100 % en Orbitrap; la página no indica licencia. El WebDAV devolvió 401 sin cuenta hoy, así que hace falta una cuenta (decisión de Arturo). El tamaño de la descarga masiva es desconocido (un `.mgf` por fórmula con todos los isómeros).
- *Uso [I]:* precalcular solo para las estructuras del pool, emparejar NCE con los eV de timsTOF y usarlo como "segunda señal" del grupo de isómeros, no como juez único. **No** entrenar modelos con esas predicciones: podría leerse como derivado de NIST.
- *¿En la línea pública?* No.
- *Primer paso:* bajar 3 fórmulas, medir tamaño y tiempo, y decidir si sigue o no.

**4. ISDB: espectros CFM-ID 4 de productos naturales** (https://zenodo.org/records/14887271)
- *Qué contiene [H]:* v5.0.0 (19-feb-2025), CC BY 4.0. LOTUS energySum: positivo 939 MB, negativo 724 MB; Wikidata energySum: 4,4 y 3,4 GB. Unos 1 M de predicciones, con 3 energías más la suma.
- *Qué aporta:* una tercera familia de modelo directo, específica de productos naturales y **con modo negativo**. La línea pública no tiene modelo directo negativo: FIORA-OS se probó y dio −0,014 offline.
- *Evidencia [H]:* CFM-ID con metadatos superó a los ganadores de CASMI 2012–2016 (https://pmc.ncbi.nlm.nih.gov/articles/PMC7345619/). En CASMI 2016, el consenso de 6 herramientas superó a cada una. Por separado, CFM-ID queda por debajo de los modelos neuronales.
- *Datos:* el anfitrión aprobó CFM-ID 4 y sus espectros simulados.
- *Coste:* CPU, búsqueda por entropía en la ventana de masa.
- *¿En la línea pública?* No (0 menciones).
- *Uso [I]:* señal del grupo de isómeros y de las listas con solo espectros negativos.

**5. Checkpoints públicos entrenados con productos naturales (NPLIB1/CANOPUS)**
- *Qué hay [H]:* `mist_canopus_aug/noaug.ckpt` (72,3 M de parámetros; la versión aug lleva 2 M de espectros GLACIER; Zenodo 23303289, https://github.com/coleygroup/MIST); `iceberg_canopus_model{1,2}.ckpt` (dentro del archivo FRIGID, Zenodo 23543494); MIST-CF (NPLIB1, solo positivo, MIT; los pesos NIST solo se dan a quien tenga licencia; https://github.com/samgoldman97/mist-cf); el adaptador NPLIB1 de MS-GPT.
- *Qué aporta:* química de productos naturales. Hoy solo usamos la variante MassSpecGym (M050).
- *Coste:* el mismo que los modelos actuales.
- *¿En la línea pública?* No.
- *Riesgo [I]:* memoria de productos naturales conocidos, como pasó con el 86 % de MassSpecGym. Medir solo en productos naturales fuera de NPLIB1 y de MassSpecGym.

**6. Localizar el sitio de la modificación (ModiFinder)** para los derivados del nivel virtual y de `derive.py`
- *Qué aporta:* elegir el isómero posicional correcto con el espectro del análogo de biblioteca (picos desplazados frente a no desplazados). Es justo donde actúa el nivel de 0,509 (biblioteca ≥ 0,825).
- *Evidencia [H]:* en 12.909 pares, supera al azar en el 81 %; 0,625 frente a 0,652 con oráculo (JASMS 2024, 35(11):2564).
- *Licencia [H]:* el paquete PyPI usa la "Academic Software License © 2024 UCR" (https://pypi.org/project/modifinder/). Es un riesgo con premio de por medio [I]: reimplementar desde el paper.
- *Coste:* CPU, sin entrenamiento.
- *¿En la línea pública?* No: `derive.py` enumera y FPNet decide.

**7. Aumentación con espectros simulados del pool de productos naturales**, para el codificador; usarlo solo para rescatar candidatos del pool al puesto 2
- *Evidencia [H]:* MIST con candidatos simulados por un ICEBERG entrenado solo con train: hit@1 de 9,57 % a 53,76 % (https://arxiv.org/abs/2606.19624). Según https://arxiv.org/abs/2610.37979 (27-oct-2026), los espectros simulados rinden más que la geometría congelada.
- *Datos:* simular con GLACIER/ICEBERG de MassSpecGym o CANOPUS, nunca con el atlas.
- *Coste:* GLACIER 1,3 ms por espectro → 700k × 3 energías ≈ 1,6 h de GPU, más unas horas de ajuste fino en RunPod. En la corrida cuesta lo mismo que ahora.
- *¿En la línea pública?* No: el MIST aug simula 4 M de moléculas genéricas, no el pool.
- *Riesgo [H]:* el FPNet reentrenado público perdió en sus 7 envíos.

**8. Base de 67 M de estructuras tipo producto natural** (Sci. Data 2023; 67.064.204 estructuras; CC BY 4.0; https://springernature.figshare.com/collections/6482266)
- *Qué es [H]:* salida de un LSTM entrenado con COCONUT; regenera el 37 % de los productos naturales retenidos. Es un espacio distinto de los 47,7 M derivados de un paso.
- *Uso:* la pertenencia sirve de prior de plausibilidad para lo que generan FRIGID y MS-GPT, o como nivel propio con compuerta. No está en la línea pública ni en nuestros catálogos (`experiments/g0_*`).
- *Coste:* CPU, como el nivel virtual.
- *Lectura [I]:* que las "productos naturales hipotéticos" del test vengan de un espacio así es especulación.

**9. Biblioteca de sospechosos de GNPS (vecino más cercano)** (Bittremieux et al., Nat Commun 2023, https://doi.org/10.1038/s41467-023-44035-y)
- *Qué es [H]:* 87.916 espectros experimentales de desconocidos anotados como "conocido + Δm". Comprobé que no está en la ExtLib: 0 filas de origen "SUSPECT".
- *Uso [I]:* evidencia para el nivel virtual: si la consulta casa con un sospechoso, preferir los derivados de ese padre con ese Δm.
- *Coste:* CPU. La licencia no está verificada.

**10. Escalado en inferencia de FRIGID** (re-enmascarado guiado por ICEBERG, ya incluido en el código)
- *Evidencia [H], cifras revisadas:* en NPLIB1, top-1 de 13,31 a 14,16 % y top-10 de 20,15 a 25,27 %; 41,3 s por espectro con 10 rondas.
- *Lectura [I]:* poco valor para el puesto 2; algo más si se usa el top-10 como consenso. Usarlo con `iceberg_canopus`.

**11. Modelos directos aumentados por recuperación (MARASON, SPARC)**
- *Qué aportan:* usan el espectro del análogo más parecido, lo que encaja con la clase 2 de productos naturales.
- *Evidencia [H]:* MARASON da top-1 28 % frente a 19 % de ICEBERG (ICML 2025, https://arxiv.org/abs/2502.17874; benchmark NIST'20). No tiene pesos (ms-pred solo trae scripts, para 2 GPU de ≥ 24 GB). SPARC (https://arxiv.org/abs/2609.35649) no publica cifras ni código.
- *Lectura [I]:* no cabe en 20 días; el sustituto barato es el punto 6.

**12. MultiMS2** (GigaScience, jun-2026, https://academic.oup.com/gigascience/article/8705428)
- *Qué es [H]:* 43.728 espectros de 2.899 compuestos (~3.000 tipo producto natural), CID y EAD, ambas polaridades.
- *Uso:* cruzar con train y ExtLib y añadir solo las estructuras nuevas. Las ampliaciones de biblioteca anteriores dieron 0,000 en el leaderboard [H].

**13. Reglas de biotransformación ampliadas** (Pickaxe/MINE, BioTransformer)
- *Qué aporta:* más química que las 45 transformaciones de `derive.py`.
- *Evidencia [H] (foro, D/753400):* generan la respuesta en el 46 / 32 / 16,5 % de los casos, pero el MRR de clase 3 queda en 0,03–0,08. El cuello de botella es ordenar, no generar. Valor bajo.

## Ya cubierto o sin valor (con motivo)

- **SIRIUS, CSI:FingerID, CANOPUS, COSMIC, MSNovelist:** prohibidos por el anfitrión; MSNovelist depende de huellas CSI.
- **Spec2Mol:** NIST.
- **MassGenie:** sin pesos.
- **MADGEN:** 1,31 % en MassSpecGym con andamio predicho.
- **Modelo de lenguaje ajustado en test** (https://arxiv.org/abs/2510.23746): sin código; 3,16 % en MassSpecGym.
- **CoRe-Gen:** usa el checkpoint de DiffMS.
- **MARLIN** (https://arxiv.org/abs/2607.04774): sin código encontrado.
- **FlowMS.**
- **MassFormer, ESP, GrAFF-MS, 3DMolMS, NEIMS:** sin pesos públicos libres de NIST; ms-pred solo da scripts (https://github.com/coleygroup/ms-pred).
- **FraGNNet:** no encontré pesos.
- **Probados en público sin ganancia:** FIORA-OS negativo (−0,014 offline), DreaMS como reordenador por análogos (0,500 → 0,472), prior taxonómico de LOTUS y red molecular para ordenar el nivel virtual (0,000).
- **Priors de popularidad y documentación, NPClassifier, NP-likeness:** ya cubiertos por la línea pública (APRIOR, NPX, E180X); nuestro DOCLEAD restó −0,027.
- **Fórmula (MIST-CF, BUDDY/msbuddy):** no es el cuello de botella; la fórmula del líder es correcta en el 76–80 % de las listas sin respuesta. Según su preprint, BUDDY entrena su ranking con NIST20 [H]: riesgo de cumplimiento.
- **LSM-MS2** (Matterworks; patentado; https://arxiv.org/abs/2510.26715) y **PRISM, MS2Mol y MS2Prop** (Enveda): sin pesos. No encontré publicaciones de Enveda de 2025–2026 sobre identificación por MS/MS; lo único público es Enveda-180 (Zenodo 21346580).
- **Modelos fundacionales de proteómica** (InstaNovo-FM): fuera de dominio.

## Cifras de benchmarks que conviene recordar

- **MassSpecGym in the Wild** (https://arxiv.org/abs/2606.19624): al menos 17 de 26 trabajos tienen fallas. Publica la v1.5. MIST corregido con las 5 mejores fórmulas de MIST-CF: 32,4–35,4 % de hit@1.
- **FRIGID:** su README declara superadas las cifras de 25 % / 18 % por una selección del codificador informada por el test.
- **CASMI 2022:** la mejor estructura 2D correcta fue del 38 % (500 compuestos, 16 participantes; `docs/PAST_COMPETITIONS.md`). La página dio 403 hoy.

## Lo que no pude verificar

- **Atlas ICEBERG:** datos de entrenamiento (solo lo dice el hilo del anfitrión), licencia, tamaño masivo y acceso sin cuenta.
- **MS-GPT:** tiempo en T4 y si el paquete de SJTU es descargable.
- **Datos de entrenamiento:** del modelo dual de MS2DeepScore 2.0 y de `embedding_model.ckpt` de DreaMS.
- **Pesos de FraGNNet.**
- **Si DualLGD hereda el error de máscara.**
- **Licencias:** la definitiva de ModiFinder y la de la biblioteca de sospechosos.
- **Datos de msbuddy.**
- **Páginas bloqueadas:** la nota de prensa de Enveda y la página de CASMI 2022 (403); el preprint del simulador basado en un LLM generalista (bioRxiv 2025.11.10, dominio bloqueado); el leaderboard interactivo de MassSpecGym, que no leí.
