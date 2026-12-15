# Notas crudas ronda Kaggle 12-dic (UTC ~03:00-)
Fuente: navegador en la nube, sin sesión. L = leído; I = inferido.

## Tablero (L, 12-dic ~03:20 UTC)
1 Aneesh&Yash&Vamshi 0.591 (era 0.569 el 9-dic) | 2 Shehab 0.578 | 3 Terry&democat 0.578 | 4 pjmathematician 0.575
5 Ignis in Specu 0.569 | 6 Need luck. 0.569 | 7 SpectraAI 0.566 (37 envíos) | oro corta 0.550 (puesto 24) | 7289 equipos
Plata corta puesto ~362 (cosmorin, 766558). 0.531 era bloque de 1118 equipos.

## Notebooks públicos (L)
- Máximo público por score: 0.532 (mizeroluckygall twelve-model, banany338 "0.532 explained + small experiments", cosmorin).
- cosmorin ledger: code/cosmorin/casmi26-claimed-vs-reproduced-scores-verified
  * hewulayu MASS-TOP8 (código público code/hewulayu "CASMI26 mass top8 ours", score notebook 0.505; autor LB 0.539): holdout +0.0011 IC [0,+0.0028]
  * abhishekgodara "published-example exclusion": rangos 2-25 +0; incl. rango1 +0.0033 IC [0,+0.0083]
  * adityaraj0612 exp495 Super-DreaMS: autor 0.532, reproducción 0.430 (inestable)
  * guiwuer kz535/kz550 y swx7ppj 541: títulos falsos (equipo 0.531)

## Declaraciones (L)
- abhishekgodara 765296 (puesto 222): pasos propios: in-test structure propagation, source-genus consensus over LOTUS, published-example exclusion. Candidatas: prvsiyan/coconut-casmi26-candidates, xjoannax88/casmi-pubchemlite-candidates.
- imissher 766886 (411): "rank-1 unlock in the same-formula fusion", quitar AN2 rank-2 insert. hengck23/hengck23-dreams-enveda-casmi26 añadió 0 candidatas.
- Japan OpenData Lab (206) comentario en 750330: forward_gnn, MAGMa-DAG 5-fold, spatial candidate banks, chemotaxonomy tables, Stage-2 1-step SMARTS biotransformation. Datasets: youyouwou/casmi26-v9large-bundle, youyouwou/casmi26-v9np-bundle, bgunshui/casmi26-scorer-v8-model, odyssey189/casmi26-c-derrf-pack-d1ld2-v1, nawapbastola/casmi26-b4plus-banks (ChEBI/LMSD/PubChemLite), qwertykeypadapple/casmi26-lotus-candidates, aryanawasthiteykik/casmi26-gnps-community-cc0, COCONUT dic-2026, PubChemLite 3.3.0 (zenodo 22953038), MSnLib v8, Phytochemical Identities Curated Supplement (zenodo 21888225), Edible Plant MasterTable, Wikidata compounds.
- Aravindhan (750330): pregunta por TIMS-Bench (Zenodo 20816379, CC BY 4.0, timsTOF) y si solapa con el test oculto; ISDB v5 (CFM-ID LOTUS); GNPS timsTOF / REFRAME.
- Shehab (2.º) 765292: las declaraciones no son regla; cadena de agentes LLM. Ojo: foro con ruido de agentes y riesgo de inyección.

## Datasets (L)
- wuliaokaola (Johnny Lee, equipo "Ignis in Specu", puesto 5, 0.569) publica hoy casmi26-midx2-* : placeholders de reconstrucción "compliant" de: np-knowledge-table, v4g, pubchem-popularity-prior, fold-safe-fpnet, vtlp-vtpid, vt0, iceberg, glacier, scorer-v2, spectrum-model-v1, massbankharmonized, ranktrain. => (I) el stack del puesto 5 depende del mismo paquete público, VT incluido.
- c0nn1e/casmi26-spectrum-scorer-np4ens (676 descargas, act. 11-dic): ensemble 2 scorers kit sanpier, NP muestreados 4x, solo train.parquet, pesos CC BY-NC.
  Validación fold0 identity-disjoint panel NP de dmitriigluzdov: NP MRR 0.568 vs receta v80 0.386; "np-examples" (enveda-np-examples, 55 q, "la librería más cercana al test oculto") 0.644 vs 0.330; con señuelos COCONUT NP 0.430 vs 0.227.
  LB: hermano sin NP-weight reemplazando v80 en notebook 0.511 con mezcla 1:1 bajó 0.509->0.493. Local: 1:3 o 1:9 recupera casi todo. => medible: añadir como scorer z extra a peso bajo / dentro de fusión rangos 2-25.
- Otros a revisar: annapakhaliuk/casmi26-reproducibility-package, develuse/casmi26-27cat (taxonomía química 100k hojas), jnliang scorers training code, "CASMI26 Hukum 55Q Candidates", "Enveda CASMI 2026 SOTA Models & Candidates", "Natural Product Structure Library (Full)", "Natural Product Candidate Library (190-470 Da)", raykkretzschmar/casmi26-gen-v12-rrkm, oxfffs/casmi26-msbuddy-v212, oxfffs/casmi26-p2-clean-speclib, amca2892/casmi26-glacier-next-v5x2-rankers, saiprakashnayak/casmi26-dreamsfp-d3-full.

## banany338 "0.532 explained + small experiments" v8 (L)
- v1 C2_CAP 15->20: 0.531 (sin cambio). v2 C2_LIB_GUARD .825->.70: 0.531. v3 C2_AGREE_A=3 de 4: 0.531.
- v6 = v3 + cap 40: 0.527 (-0.004, demasiados swaps de líder). v7/v8 = código cosmorin 0.532 sin cambios -> 0.532.
- (I) Las perillas del swap neural rank-1 están saturadas; no gastar envíos en ellas.

## Respuestas del anfitrión no citadas antes (L)
- 742274 (David Healey, host): "Class 3 is absent from both PubChem and COCONUT." Entradas vacías A;;B se descartan (B = rango 2). Métrica: kaggle.com/code/metric/casmi-mean-reciprocal-rank.
  - (I) Para clase 3, cualquier candidato que esté en PubChem o COCONUT es seguro incorrecto. Los VT/generados que caen en COCONUT no aportan a clase 3. Filtro útil: en listas sin match fuerte de librería, los candidatos generados que NO están en PubChem/COCONUT son los únicos que pueden acertar clase 3.
- 750684 (Marie Killian, host): no publicarán info de clases; "You are welcome to use more recent updates of the data sources used in train.parquet."
  - (I) Permiso explícito para usar versiones más nuevas de las 11 librerías de ingest_lib (MassBank, GNPS, MSnLib...). Versiones nuevas podrían traer espectros de moléculas que hoy son clase 2.
- 741815: sin respuesta del anfitrión (solo participantes).

## Datasets revisados ronda 2 (L)
- wuliaokaola/casmi26-midx2-np-knowledge-table: placeholder (README 536 B); reconstruye dmitriigluzdov/casmi26-natural-product-knowledge-table (ya lo usamos). Sin valor nuevo.
- raykkretzschmar/casmi26-gen-v12-rrkm (CC0, 187.6 MB, 385 descargas/30 d, act. 11-dic): modelo FORWARD estructura->espectro "CombFrag-GNN-DAG" (GINE 4 capas + DAG de fragmentación combinatoria, 14 canales iónicos, condicionado por aducto, CE, polaridad, is_tims, m/z precursor), construido sobre el kit jnliang v10_fwdfrag. Pesos v12_ep18, v12b_ep14, v12c_ep24, rrkm_v1_ep20. Sin descripción ni métricas publicadas; ningún notebook público lo usa (Code 0).
  - (I) Es el tipo de componente que SpectraAI declara como su único extra (forward afinado). Medible como scorer de isómeros adicional. Falta saber con qué se entrenó (riesgo NIST desconocido: verificar en el código de entrenamiento si lo hay).
- amca2892/casmi26-glacier-next-v5x2-rankers (act. 11-dic, licencia desconocida, 3 semillas LightGBM lambdarank, 2.15 MB): 87 features. Además de sw_* (scorers), lib_*, fpn_*, hc_*/hcx_* (¿hard-candidate?), incluye **edit_product, edit_start_rank, edit_modcos, edit_mod, edit_add, mol_edit_best, mol_n_edit, edit_grp_size, edit_grp_hc_rank, edit_grp_hc_gap** y **is_pubchem**.
  - (I) Un ranker aprendido que sabe si el candidato es una "edición" (derivado generado, tipo VT/biotransformación, con coseno modificado al análogo) y si está en PubChem. Es la forma aprendida de decidir cuándo un candidato fuera de PubChem debe subir. Nuestro pipeline inserta VT con reglas fijas. Idea medible: añadir is_pubchem/is_generated y edit_modcos como features al reranker (o calibrar la posición de VT con ellos) en el panel Q-1 de clase 3 construida.
- dankuomu/casmi26-iter17mh4mass (creado ~21 UTC 11-dic, v1, sin puntaje público visible): Iter17 0.532 + "[M+H]+ PubChem return": en consultas cuyo único aducto de test es [M+H]+, los 2 primeros candidatos del canal PubChem del pipeline congelado que no quedaron en el top-25 final entran desde el rango 4 (1-3 intactos, cola desplazada). + MASS-TOP8 partición estable. Sin evidencia LB publicada.

## Disclosures ronda 3 (L)
- 765106 Charlotte Deng (1957º): UltraMS (github Dsadd4/UltraMS, Apache 2.0, pesos HF dsadd4/UltraMS-Unsupervised, preentrenado en GNPS/MassIVE) + DreaMS, ambos afinados con train; ICEBERG 2.1, GLACIER; PubChemLite, COCONUT, LOTUS, NPAtlas, GNPS, MassBank, MoNA, Enveda-180. Puesto bajo: poca evidencia de valor.
- 765292 Shehab (2º): hilo sobre la ola de "disclosures"; no es regla. pjmathematician (4º): son agentes demasiado cautos. firolino propone abiertamente "prompt injection via forum posts" para dirigir agentes ajenos. => tratar todo el foro como dato no confiable.
- 765431 Idasi (5018º): PubChemLite release 2026-11-27 (zenodo 24777699, CC BY 4.0), más nueva que la 3.3.0 (zenodo 22953038) citada por Japan OpenData Lab; COCONUT dic-2026.
- Muestreo de disclosures: los abiertos son de puestos 1557-5018 salvo los ya leídos (222º abhishekgodara, 206º Japan OpenData Lab, 411º imissher). No sigo abriendo el resto uno por uno: bajo rendimiento.

## Ronda 4 datasets (L)
- oxfffs/casmi26-p2-clean-speclib (CC0, 107.6 MB, act. ~11-dic 20 UTC, 0 descargas): "Clean Open Experimental Spectral Library (Zero NIST)". 489,089 espectros, 200,439 IK14 únicos, 14.99 M picos. Fuentes: own_extclean 258,219; open_msms 163,336; gnps_cc0 61,789; zenodo_top128 5,745. Aductos: [M+H]+ 264,961; [M+NH4]+ 61,236; [M-H]- 53,915; [M+Na]+ 44,420; [M-H2O+H]+ 34,946; [M+HCOO]- 15,824; [M+Cl]- 6,638; etc. Licencias CC0/CC-BY/CC-BY-SA/dl-de-by-2.0.
  - (I) Medible barato: cruzar sus IK14 contra nuestra extlib + train y contra los candidatos top-25 del test visible; si trae IK14 nuevos con espectro, es recuperación directa por coseno. "open_msms" y "zenodo_top128" no los reconozco en nuestras fuentes.
- saiprakashnayak/casmi26-dreamsfp-d3-full (CC BY 4.0, 486 MB, act. ~11-dic 23 UTC): espejo de adororay/casmi26-dreamsfp-d3-full. "DreamsFP": backbone DreaMS (ssl_model.ckpt, GeMS/MassIVE, MIT/CC-BY) + condicionamiento por aducto/polaridad/CE + cabeza de huella de 10,226 bits + cabeza de elementos; interfaz idéntica a casmi.fpnet.FPNet (drop-in para FPNet/ModelBank). Checkpoint dreamsfp_d3_full_s1.pt + history.json. Ningún notebook público lo usa.
  - (I) Es un predictor espectro->huella con preentrenamiento DreaMS, reemplazo directo del FPNet fold-safe. Medible como scorer de huella extra (Tanimoto predicho vs candidato) en la fusión 2-25. Hay que revisar history.json (métricas de val) y con qué datos se afinó.
  - Nota: el notebook antiguo de wangpenghua (base V29) ya menciona "DreamsFP views" en su motor v1. Falta confirmar si el stack 0.531/0.532 actual lo usa; si ya está, no es nuevo.

## Ronda 5 (12-dic ~03:30 UTC)
- (L) LB público top: 0.591 (Aneesh & Yash & Vamshi, 181 envíos); oros visibles ≥0.575; filas 5-20 entre 0.569 y 0.551.
- (L) Hilo 752846 (Marco Pereira) + comentario cosmorin: holdout disjunto de 300 moléculas del train (fuera de biblioteca y espectros de referencia) → stack público 0.531 da MRR 0.7353 local vs 0.531 LB. El split visible está dentro de train.parquet (autograding ~0.99). cosmorin: 9 claims reproducidos al 3er decimal; un "0.532" volvió 0.430.
- (L) Marco Pereira cita respuesta del host del 2026-11-22: descalificar una final no arrastra a la otra; él elige "mejor artefacto + uno sin pesos de terceros". (No localicé el post original del host; I: tratar como dato de segunda mano.)
- (L) Hilo 750330, host Marie Killian (~20 d): "You may use a publicly shared checkpoint, but you remain responsible for ensuring that the training code and permitted data are available and that the model and final solution are reproducible, with reasonable allowance for variability due to random seeds." Pregunta previa: prvsiyan casmi26-fp-models-v2 (usado por casi todo >0.46) tiene linaje checkpoint↔comando marcado como no probado.
- (L) annapakhaliuk/casmi26-reproducibility-package: plantilla completa de paquete de procedencia (tabla por archivo, witness retrain de prvsiyan que pasó su gate, GLACIER/ICEBERG bit-idénticos a release oficial ms-pred MassSpecGym, PubChemLite reconstruido byte a byte desde Zenodo). Sus puntajes son 0.42: valor solo de cumplimiento, no de score.
- (L) dennis6886 "Parent Spectrum Reranking" (0.517, gold 162 votos): es el módulo VT/parent spectra ya en el linaje; "retener top-4 y restaurar candidatos de retrieval en la cola" +0.0058 en 413 holdout IC[+0.0037,+0.0080]. Probablemente ya en stack (I).
- (L) gaozheng123 "531 mqs10": copia de sanpier 0.531, nada nuevo.
- (L) Pestaña Models: mejor 0.447 (kingdamon WSP), nada útil.
- (L) lbophc/v5-full-artifacts: slug no existe (404).

## Ronda 6 (12-dic ~03:40 UTC)
- (L) Notebooks por puntaje: ninguno público >0.532 (tope: mizeroluckygall, banany338, cosmorin, todos 0.532). Creados en las últimas 48 h: solo dankuomu iter17mh4mass (ya visto).
- (L) amca2892: 3 datasets de rankers (v5k, v5flag, v5x2), 3 archivos/~0.94 MB cada uno, 2-5 descargas, sin notebooks públicos ni código de features. (I) No integrable sin reconstruir sus 87 features (edit_*, is_pubchem…) de un pipeline privado "glacier-next".
- (L) Hilo 765989 (Ahmad Abdul Aziz, hace 4 d): pide al host aclarar la elegibilidad de casmi26-iceberg, casmi26-glacier, analog_ranker3.txt y los scorers V66AG/6-Scorer (NIST y reproducibilidad). 0 respuestas por ahora. Vigilar.
- (L) Divulgación TsingyuL (765915, puesto 555): mismo stack público + rankers LightGBM/CatBoost "pure-physics" propios entrenados solo en train.parquet + FR 3-25 reranker + NP Knowledge Base (ya en nuestro linaje).
- Programada revisión del foro a las 06:40 UTC.

## Métrica oficial (L) — kaggle.com/code/metric/casmi-mean-reciprocal-rank (v14, Apache-2.0), enlazada desde Overview > Evaluation
canonicalize_smiles_to_ik14(smiles):
  mol = Chem.MolFromSmiles(smiles); None si falla
  Chem.RemoveStereochemistry(mol)            # ANTES de tautómeros (añadido a propósito; test de regresión: C=C(C)C1CCC2CCC(=O)C=C2C1 vs su versión con [C@@H] ahora casan; antes UMCVTKGFWFSNGJ vs PUSIBJUZNMNGHT)
  canonical = rdMolStandardize.TautomerEnumerator().Canonicalize(mol)   # parámetros por defecto
  return Chem.MolToInchiKey(canonical)[:14]
  excepciones (ValueError, RuntimeError, TypeError) -> None (no acierto)
- RDKit fijado 2026.03.3 (aviso, no error, si difiere). Sin desalado / sin LargestFragment / sin neutralizar.
- La solución admite VARIAS SMILES aceptadas por molécula separadas por coma: accept_ik14s es un conjunto.
- Filtro previo por composición de átomos pesados (sin H, ignora carga): si no coincide, no se canonicaliza (no cambia puntaje). Una sal/contraión añade átomos pesados → falla el filtro → no acierto.
- Candidatos: split por ';', strip, se descartan vacíos; >25 = error.

## Ronda 7 (12-dic ~13:10 UTC)
- (L) Discusiones por actividad reciente: lo único nuevo es 766651 "Running Kaggle with AI agents" (charla general, sin recurso medible). El resto ya estaba registrado.
- (L) Hilo 765989 (elegibilidad de ICEBERG/GLACIER/analog_ranker3/V66AG): 0 comentarios, sin respuesta del anfitrión.
- (L) Notebooks por puntaje público: el máximo sigue en 0.532 (mizeroluckygall Twelve-Model Fusion, banany338 explained, cosmorin Reach Silver; los tres actualizados hace 2 días). Siguen 0.531 (Six-Model Fusion de hace 5 días, evgendvorkin EDA, "Casmi26", "0.522 explained ICE/GL rank-1 lock", "LB 0.531 Neural Rank-1 Swap"). No hay nada nuevo por encima de 0.532.
- (L) Respondido al hilo de test oculto: en el scorer la coma separa SMILES aceptadas solo en la solución; en el envío los candidatos se separan únicamente por ';'.
- (I) Sin nada medible nuevo para experimentos en esta ronda.

## Ronda 8 (12-dic ~17:35 UTC, sin navegador)
- Las salidas del CLI todavía no llegan del hilo de experimentos (la carpeta cli/ no existe aún). WebFetch no ve la lista de discusiones de Kaggle (la página es JS).
- NUEVA FUENTE: repos de GitHub de competidores (WebSearch). Copias guardadas por la herramienta de lectura, con fechas entre oct y nov:
  - (L) senanurcetin/enveda-casmi26 (89 commits, trabajo detenido el 8-oct): D1-D4 + LambdaRank, solo 0.309; con fusión v4n 0.422. Isomer head DreaMS: MRR 0.69 en Enveda-180, pero al azar en candidatos reales; no se envió. Por debajo de la base.
  - (L) akkki8844/envida-casmi-kaggle (24 commits, copia del 22-nov): v4 propio 0.263. Capa kaggle_layers/extlib_overlay.py: "external measured-library rank-1 overlay (GNPS multiplex rebuild + MassBank)". Quita las 117 filas GNPS-NIST14-MATCHES y el subconjunto CASMI de MassBank. Precisión en moléculas timsTOF del train: TAU 0.80 (público) dispara 56%, precisión 93%; TAU 0.70 66%, 92%; TAU 0.70 + precursores registrados de MassBank 70%, 91%. También trata espectros pooled anotados con hasta ~150 isómeros, donde la regla pública promovía uno arbitrario. Sin LB de la capa.
    - (I) Incremento marginal 0.80→0.70: ~10 pp más disparos con precisión de ~86% en esos disparos extra. Vale la pena medirlo si nuestra etapa pre_apex_extlib usa TAU 0.80.
  - (L) BowenJin0105, sinhaaditya5 (0.916 local en clase-1, sin LB), squareSphere29 (vendor haideptry 4 canales, sin resultados): sin valor medible.

## Ronda 9 (12-dic ~23:40 UTC, sin navegador)
- Las salidas del CLI siguen sin llegar (no existe cli/).
- 13 repos nuevos de competidores en GitHub (WebSearch + WebFetch, copias guardadas de sep a dic). Los relevantes:
  - (L) khangtruong-ui/enveda-casmi-2026 (Fase 8 del 10-dic; base xuchentao 0524-strat-nobg y sanpier 0.531):
    - Su rebase del 0.531 dio 0.519 en LB. Lo atribuyen a que al kernel de Kaggle le faltaban 7 de 23 inputs (scorers e160 e ICEBERG/GLACIER) y el pipeline "degrades silently". Lo arreglaron con notebooks que fijan todos los inputs y fallan rápido si falta uno.
    - "Swap-knob tweaks of the 0.531 all tie publicly": las variantes de perillas del swap empatan en el público.
    - keep1=True en ICE+GL (rerank de 2-25 con rank 1 fijo) y quitar el rollback STRAT en "weak": +0.0096 local.
    - ExtLib overlay NIST-free con valores 0.85/0.75/ov0.95 (no dicen qué controla cada uno).
    - Advierten que val_all no sigue al LB (Spearman −0.67, p≈0.10).
  - (L) zohebwaghu/molecule-id-from-mass-spectra (equipo SJSU, mejor 0.343): degradar las estructuras sintéticas de enveda-180 al final del top 25 en vez de quitarlas; el control que las quita dio 0.277 (−0.066, pero no aislado). Dejar que las coincidencias de biblioteca de train fijen el rank 1 costó −0.061 en validación para respuestas sin espectros de train. Clave oficial vs la dada: difieren en ~1.5% de las estructuras.
  - (L) Satsuki-Tam/CASMI2026 (0.328): desacuerdo de clave del scorer en COCONUT 10.44% local vs 10.42% de terceros; dos notebooks públicos reejecutados quedaron 0.011 y 0.105 por debajo de lo anunciado.
  - (L) Sin valor (LB < 0.47 o sin LB): christianmcb (0.229), Samanyu-dev (0.366 fork v4f), sweeden-ttu, AayanShabbir, pixelrahulnotfound (envío pendiente), Isaackjoshua (0.063), OfficialBhattacharya (0.176), billylu24 (0.328), nghianguyen7171 (E0 0.464). OmerFarukMerey no cargó.
- (I) Lo más accionable es el riesgo de degradación silenciosa: verificar en los finales que cada input esté adjunto y que cada etapa haya corrido de verdad.

## Ronda 10 (13-dic ~07:40 UTC, sin navegador)
- Las salidas del CLI siguen sin llegar.
- khangtruong-ui: submission_5..12 todavía "no LB score yet"; no hay Fase 9.
- OmerFarukMerey: vuelve a fallar en la carga.
- (L) researchforgehq.com (vendedor, autodeclarado, al 10-dic): líder 0.591. Cortes públicos: oro 0.549 (rank 24), plata 0.532 (rank 362), bronce 0.531 (rank 724), con 7,240 equipos.
- (L) NUEVA FUENTE: taichiiiiiiii/molecule-id-from-mass-spectra. Bitácora diaria en issues (en japonés) con CSV del LB y auditorías de notebooks. Issue #469 (11-dic 01:10 UTC):
  - N=7,257.
  - Exactamente 0.532: 422 equipos, ranks 293–714 (+191 en 6 h). ≥0.532: 714 equipos.
  - 0.531: 1,102 equipos, ranks 715–1816. El límite 725/726 cae en 0.531.
  - Discusiones: el anfitrión no responde en 762314, 765989, 765548 ni 766605.
  - popwenman/casmi26-scorer-train-v80 V6 = 0.532 (neural rank-1 swap, 24 datasets): no lo adoptaron; ya está en nuestra base.
  - arXiv: 0 nuevos al 9-dic.
- (I) Con el bronce en ~rank 726 (10% de ~7,260) y el bloque de 0.532 creciendo ~30 equipos por hora, el 0.532 público probablemente ya no tiene medalla segura en el público. Un empate en 0.532 con >700 equipos se desempata por fecha de envío. Para medalla en el privado hace falta superar la base, no empatarla.

## Ronda final (14-dic ~12:05 UTC, sin navegador)
- cli/ sigue sin existir: las salidas del CLI nunca llegaron.
- taichiiiiiiii: la copia de la lista de issues que devuelve la herramienta de lectura es del 16-nov; no consigo los issues del 12 al 14-dic.
- khangtruong-ui: sin cambios desde el 10-dic (submission_5..12 sin LB).
- (L) CLIST (copia del 13-dic ~16:39 UTC, con 31 h restantes): top a 2 decimales 0.59, 0.59, 0.58, 0.58, 0.57×4, 0.56 en los puestos 9–21, 0.55 en los puestos 22–30. Oro (~puesto 24) ≈ 0.55. No muestra los cortes de plata ni de bronce.
- Mathys-Gouverneur: copia del 23-oct, sin valor.
- Fin de las rondas programadas.

## Revisión urgente (14-dic ~14:30 UTC, pedida por Arturo; navegador + agente web)
- (L) Discusión 767847 de cosmorin, "How We Reached 0.535 Using Only Public Data": envío 59836658 = 0.535 público, con UNLOCK W=3 de khangtruong (Fase 9, submission_6=V11).
  - Notebook completo: cosmorin/how-to-reach-0-535-in-casmi26-w3-rule-full-code (v3, 24 inputs).
  - Explicador con la receta: cosmorin/how-to-move-casmi26-0-532-to-0-535-rank-1-guard.
  - Detalles de la receta: guarda de librería ≥0.825; se salta el grupo weak; cobertura de ≥2 canales; retador con la misma fórmula y otro IK14; el bloque de modelos pesa 3× frente al prior RR; solo se promueve un candidato; va antes de STRAT/C2; base sin NEON17.
  - El proxy local de 382 dio −0.0031 y el preview de 400 filas tuvo 0 promociones.
- (L) Hilo 767339: según cosmorin, dos reproducciones independientes también dieron 0.535. Reenviar el mismo notebook 11 veces no movió el puntaje (es determinista).
  - Negativos medidos: swap en modo positivo 0.531 (×5); ICE/GL en la fusión 2-25 0.531; swap estricto 0.532; swap agresivo 0.527; pool tipo LOTUS +0.0002; reranker GBDT con CI negativo.
- (L) raunakdey07 "Multi-Stage Retrieval" 0.532: copia verbatim de cosmorin con una verificación de inputs. Nada nuevo.
- (L) Notebooks "kz550/kz535/541" con nombres engañosos: puntajes reales 0.496 y 0.456.
- (L) Agente GitHub: logic77lhl, la fusión RRF de los 3 kernels públicos de 0.532, no ganó nada. Acceleratorer reprodujo 0.532. Discusiones "Your CV is lying" y "top-2 may be the same bet twice".
- Discusiones nuevas que no leí: 767910 (pasos "agent-ready" de cosmorin, −14 votos), revelaciones de datos externos (Kurapapa, Jue, robhubacz) y 767829 (preflight checker).
