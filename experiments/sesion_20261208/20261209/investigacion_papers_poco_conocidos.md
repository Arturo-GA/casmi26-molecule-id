# Investigación: papers poco conocidos (2023–2026) aplicables a CASMI 2026

Fecha: 2026-12-09. Método: búsqueda web (estándar + extendida), arXiv, bioRxiv, ChemRxiv, Research Square, PMC, repositorios de tesis (USP, UNESP, UCR eScholarship) y GitHub. No se ejecutó nada en Kaggle.

**Advertencias generales**
- Varios hallazgos son preprints de arXiv de sept.–dic. de 2026 (IDs 2609.x–2612.x). Son muy recientes, sin revisión por pares, y en algunos casos el código está "preparado para publicación" pero no verificado. Los marco con **[evidencia: fuerte / media / débil]**.
- Recordatorio de lo que se sabe del formato de la competición (según la nota de prensa citada por READMEs públicos): unas 400 moléculas de test, ~2.500 espectros (unos 6 por molécula), MRR@25 a nivel de molécula, con InChIKey14 tras canonicalizar tautómeros con RDKit. Que haya **varios espectros por molécula** importa mucho para las ideas 2 y 5.
- Ninguno de los 8 primeros necesita datos NIST para la parte que proponemos usar. La excepción son los pesos publicados de MARASON/ICEBERG-NIST (ver punto 4).

---

## Top 8 ordenado por (impacto esperado × viabilidad)

### 1. MS-AGG: learning-to-rank de scores de anotación + features de vecindario espectral/estructural  **[evidencia: media-fuerte]**
- **Autores / institución:** Yinkai Wang, Yan Zhou Chen, Soha Hassoun (Tufts University, Hassoun Lab). arXiv 2611.40614, nov. 2026. Licencia del paper: CC BY 4.0.
- **Link:** https://arxiv.org/abs/2611.40614 · código anunciado: https://github.com/HassounLab/MS-AGG (dice "assembled for release"; hay que comprobar que el repo esté vivo).
- **Idea:** Los anotadores (ICEBERG, FLARE, JESTR) se dejan fijos. Se entrena un ranker por query (LightGBM lambdarank / CatBoost YetiRank / MLP listwise) con 19 features: los scores de los anotadores; la Tanimoto entre el fingerprint del candidato y los fingerprints predichos desde DreaMS (Morgan r2/r3, Avalon, AtomPair); y, sobre todo, **features de vecindario**:
  - **Vecinos de la query:** las 100 moléculas de referencia más cercanas por coseno de embedding DreaMS. Feature: Tanimoto máx./media del candidato con ellas (K=10/30/100).
  - **Vecinos del candidato:** las 20 referencias más parecidas en estructura al candidato. Feature: coseno espectral máximo con la query, y coseno ponderado por Tanimoto.
  - **Features conjuntas:** máx.(coseno × Tanimoto) y similares.
- **Ganancia reportada:** en MassSpecGym con pools por fórmula, Hit@1 sube a **46,98 %**, frente a 35,94 % del mejor anotador solo (ICEBERG). Los métodos de fusión fijos quedan muy por debajo: RRF 22,99 %, rank product 26,20 %, z-score medio 30,37 %. La regresión logística pointwise da 40,38 %.
  - Con pools por masa: 54,66 % (MLP) frente a 46,15 % de ICEBERG.
  - En Spectraverse (otro dataset, más OOD): 41,73 % frente a 18,74 % del mejor anotador solo y 25 % de RRF.
  - El IC95 por clusters de moléculas de la mejora sobre el mejor anotador es [6,2; 12,8] pp.
  - Ablación: solo scores da 37,9 %; solo features derivadas 24,1 %; todo junto 47,0 %. Es decir, **las features de vecindario aportan unos +9 pp encima de los scores**.
  - Un oráculo que elige la mejor feature por query llega a 66 %, así que aún queda margen.
- **Código / pesos:** anunciado en GitHub. Pero el método es trivial de reimplementar: LightGBM + RDKit + embeddings DreaMS que ya tenemos.
- **¿NIST?** No (MassSpecGym + Spectraverse).
- **Cómo enchufarlo (≤9 h, T4, offline):**
  1. **Offline, antes de enviar:** generar scores *out-of-fold* de nuestros ~6 scorers sobre un conjunto de validación etiquetado (train de la competición + GNPS/MassBank no-NIST) con split **por molécula/scaffold**, para imitar el shift del privado. Basta con 2–5 k queries.
  2. Añadir las features de vecindario usando nuestra librería de referencia (GNPS/MassBank/train). Solo cuestan búsquedas kNN sobre embeddings DreaMS ya calculados más Tanimoto con RDKit: minutos en CPU.
  3. Entrenar LightGBM lambdarank, optimizando NDCG/MRR directamente. **Sustituye nuestro RRF actual.**
  4. Inferencia: segundos.
- **Riesgos:** sobreajuste a la distribución de validación. Mitigarlo con `min_data_in_leaf` alto (ellos usan 200), pocas hojas, y selección por CV agrupada. Conviene incluir features "de régimen" (¿hay match de librería con coseno > 0,7?, tamaño del pool, clase NPClassifier) para que el modelo aprenda cuándo fiarse de cada scorer. Es la idea con mejor relación impacto/coste del informe.

### 2. MVP: "aggregate-then-rank" con espectro consenso por molécula  **[evidencia: media]**
- **Autores / institución:** Yan Zhou Chen, Soha Hassoun (Tufts). bioRxiv 2025.11.12.688047; versión publicada en Analytical Chemistry 2026 (según citas posteriores).
- **Link:** https://www.biorxiv.org/content/10.1101/2025.11.12.688047 · PMC: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12642559/ · código: https://github.com/HassounLab/MVP (visto solo a través de mirrors; verificar). La licencia del código no está verificada.
- **Idea:** contrastivo con cuatro vistas (grafo, fingerprint, espectro individual, **espectro consenso**). El hallazgo clave para nosotros: **agregar los espectros de una molécula antes de rankear es claramente mejor que rankear cada espectro y fusionar rankings**.
- **Ganancia reportada:** en MassSpecGym, rank@1 por masa sube de 26,37 % con espectros individuales a **35,99 % con el consenso**. Por fórmula, de 11,10 % a 13,96 %. La ablación confirma que aggregate-then-rank > rank-then-aggregate.
- **¿NIST?** No.
- **Cómo enchufarlo:** el test tiene unos 6 espectros por molécula (varias energías y aductos). Si hoy hacemos fusión de rankings por espectro, conviene:
  - (a) construir un espectro consenso por molécula y aducto: unión de picos alineados a ±10 ppm, intensidad = media normalizada, más el número de espectros en que aparece cada pico como peso;
  - (b) pasarlo a DreaMS, MIST, FRNet y librería además de los espectros individuales;
  - (c) para los simuladores forward (ICEBERG/GLACIER/FraGNNet), **sumar log-scores por energía** (comparando cada espectro con la predicción a su energía) en vez de fusionar rankings;
  - (d) meter ambas versiones como features en el LTR del punto 1.
  - Coste: bajo, porque es preprocesado. Es posible que ya lo hagamos en parte; si no, la ganancia puede ser grande.

### 3. Auditoría de pipelines de dos etapas: features de "mass-feasibility" y cobertura de picos relativa al candidato  **[evidencia: media]**
- **Autores:** Jiaqi Xue, Yutong Wu, Qiang Zhang. arXiv 2611.28096, nov. 2026.
- **Link:** https://arxiv.org/abs/2611.28096 (no se encontró código).
- **Idea:** pipeline de dos etapas: shortlist con DreaMS + fingerprints, y después un reranker con scores de par, cobertura de picos relativa al candidato y features de factibilidad de masas.
- **Ganancia reportada:** en MassSpecGym v1.5, Recall@1 = 31,05 %, **+10,05 pp** sobre el ensemble de la etapa 1. Las features de mass-feasibility mejoran R@1 más allá de score y cobertura; las similitudes aprendidas pico–fragmento no superan a una cobertura constante.
- **Hallazgos de robustez que importan para el shakeup:**
  - Con un espectro "medio" del train como query se obtiene un 13,75 % de R@1: una parte grande de la señal es *prior*, no espectro.
  - Quitar los vecinos cercanos del train hunde el recall de la shortlist.
  - Los errores se agrupan por molécula.
- **Cómo enchufarlo:** dos features baratas para el LTR del punto 1:
  - (i) fracción de intensidad explicada por subfórmulas del candidato teniendo en cuenta el aducto y las pérdidas neutras permitidas;
  - (ii) cobertura por fragmentos combinatorios del candidato (rotura de 1–2 enlaces al estilo MAGMa, rápida en RDKit), que sí discrimina isómeros.
  - Además, usar su protocolo (validación sin vecinos cercanos del train) para elegir los pesos de fusión de forma robusta al privado.

### 4. MARASON: simulación forward aumentada por recuperación con *neural graph matching*  **[evidencia: fuerte en NIST; incierta sin NIST]**
- **Autores / institución:** Runzhong Wang, Rui-Xi Wang, Mrunali Manjrekar, Connor W. Coley (MIT). ICML 2025.
- **Links:** https://arxiv.org/abs/2502.17874 · https://proceedings.mlr.press/v267/wang25dg.html · código: https://github.com/coleygroup/ms-pred (licencia MIT en ms-pred; verificar el subdirectorio de MARASON).
- **Idea:** ICEBERG + recuperación de un espectro de referencia de una molécula parecida. Un módulo de graph matching neuronal alinea los fragmentos objetivo↔referencia y transfiere las intensidades de los picos de referencia a la predicción.
- **Ganancia reportada:** top-1 en retrieval de **19 % (ICEBERG) → 27–28 %**, en NIST20.
- **¿NIST?** Los resultados y probablemente los pesos publicados son de NIST. **No usar esos pesos.** Habría que reentrenarlo con NPLIB1/MassSpecGym/GNPS. Es viable offline en días de GPU, pero no en el notebook.
- **Cómo enchufarlo:** si ya tenemos un ICEBERG entrenado sin NIST, el código de ms-pred permite entrenar MARASON con la misma base. En inferencia, para cada candidato hay que buscar en nuestra librería la referencia más similar por estructura (Tanimoto), así que el coste es parecido a ICEBERG y razonable en T4 para ~400 moléculas × ~200 candidatos. La ganancia debería ser mayor justo en productos naturales con análogos en GNPS. Riesgo: esfuerzo de reentrenamiento alto.

### 5. Propagación por red molecular entre espectros de test y librería (MS-Net, ConCISE, MetDNA3)  **[evidencia: débil-media para nuestro caso]**
- **MS-Net: Multi-Similarity based network annotation for untargeted metabolomics.** Research Square, dic. 2025, CC BY 4.0.
  - Link: https://www.researchsquare.com/article/rs-8174529/v1
  - Idea: se siembran anotaciones de alta confianza y se propagan por una red de similitud espectral. El "Link Score" combina Tanimoto entre candidatos vecinos × coseno MS/MS × confianza in silico.
  - Ganancia: **el 53 % de las anotaciones finales se rescatan de las posiciones 2–50 del ranking in silico**. No pude leer el PDF completo; las métricas exactas y los autores no están verificados.
- **MetDNA3** (Zhang, Zeng, Yin, Zhu; SIOC Shanghai). Nat. Commun. 2025.
  - Links: https://www.nature.com/articles/s41467-025-63536-6 · código: https://github.com/ZhuMetLab/MrnAnnoAlgo3
  - Idea: red de dos capas (reacciones metabólicas conocidas + similitud MS2) con propagación recursiva y estimación de FDR con espectros señuelo. Está orientado a metabolismo primario y es menos útil para productos naturales, pero la mecánica de propagación más la FDR por señuelos es reutilizable.
- **ConCISE** (Quinlan et al., 2022; ligeramente fuera de rango): https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9786801/. Hace consenso de clase CANOPUS dentro de subredes.
- **Cómo enchufarlo:**
  1. Construir un grafo sobre las ~400 moléculas de test: coseno modificado o coseno DreaMS por encima de un umbral, con aristas de diferencia de masa explicable (+O, +CH2, glicosilo, etc.).
  2. Añadir como nodos ancla los espectros de librería con estructura conocida.
  3. Score propagado: `s'(c,i) = s(c,i) + λ·Σ_j w_ij·max_{c'∈topk(j)} Tanimoto(c,c')·p(c'|j)`, iterando 2–3 veces.
  4. Meterlo como feature del LTR, no como regla dura.
  - Coste: minutos.
- **Riesgo:** si las 400 moléculas vienen de fuentes muy distintas, la red de test será escasa y la ganancia vendrá sobre todo de los anclajes de librería, que ya cubren las features de vecindario de MS-AGG. Hay que medirlo en validación antes de confiar en ello.

### 6. TIMA (tima-r 2.x): metascore taxonómico + consistencia estructural en el cluster  **[evidencia: media en el paper original (2019), débil sobre lo nuevo]**
- **Autores / institución:** Adriano Rutz, Pierre-Marie Allard y colaboradores (Universidad de Ginebra / Fribourg).
- **Links:** paper base https://www.frontiersin.org/journals/plant-science/articles/10.3389/fpls.2019.01329/ · software https://github.com/taxonomicallyinformedannotation/tima · docs https://taxonomicallyinformedannotation.github.io/tima/ (v2.12–2.13 en 2025–2026, licencia GPL-3; verificar).
- **Idea:** metascore = similitud espectral + distancia taxonómica entre el productor del candidato y el organismo de la muestra + **consistencia química dentro del cluster de la red molecular** (clase NPClassifier dominante entre los vecinos).
- **Ganancia reportada:** F1 de **×1,5 a ×7** sobre ISDB-DNP, MS-Finder y SIRIUS (2019). No encontré benchmarks nuevos de la versión 2025.
- **¿NIST?** No (usa LOTUS).
- **Cómo enchufarlo:** ya usamos priors taxonómicos. Lo nuevo sería la **consistencia de clase**: para cada candidato, la probabilidad de su clase NPClassifier según la distribución de clases de los top-k candidatos de los vecinos de red, más la clase predicha desde el espectro (CANOPUS-like, si tenemos un modelo de clase entrenado sin NIST). Otra feature para el LTR. Ganancia esperada moderada, porque solapa con lo que ya hay.

### 7. ModiFinder: localizar el sitio de modificación respecto a un análogo de librería  **[evidencia: media en su tarea; no probado en ranking]**
- **Autores / institución:** Mohammad Reza Zare Shahneh, Mingxun Wang y colaboradores (UC Riverside). bioRxiv 2024.02.17.580849; publicado en JASMS.
- **Links:** https://www.biorxiv.org/content/10.1101/2024.02.17.580849 · PyPI: https://pypi.org/project/modifinder/ · código del laboratorio en https://www.cs.ucr.edu/~mingxunw/tools/ (licencia del paquete no verificada).
- **Idea:** alinea el MS/MS del compuesto conocido con el de su análogo desconocido (con desplazamiento de precursor). Los picos desplazados indican subestructuras que contienen el sitio modificado, y de ahí sale una probabilidad por átomo de ser el sitio de modificación.
- **Cómo enchufarlo (isómeros):** cuando hay un hit análogo fuerte en GNPS/MassBank (coseno modificado alto, Δm explicable) y varios candidatos de la base de datos son "hit + modificación en distintas posiciones" (muy típico en flavonoides glicosilados, terpenoides hidroxilados y alcaloides metilados):
  1. Hacer una búsqueda de subestructura (MCS) del hit en cada candidato.
  2. Identificar en qué átomos está la modificación.
  3. Puntuar el candidato con la probabilidad ModiFinder de esos átomos.
  - Coste: CPU, segundos por par. Solo se aplica a un subconjunto de moléculas, pero es justo donde los scorers globales fallan con regioisómeros.

### 8. MS2LDA 2.0 + MotifDB: motivos de subestructura como evidencia para discriminar isómeros  **[evidencia: débil para el ranking]**
- **Autores / institución:** grupo de Justin van der Hooft (Wageningen) con Glasgow. bioRxiv 2025.06.19.659491; Nat. Commun. 2026.
- **Links:** https://www.biorxiv.org/content/10.1101/2025.06.19.659491 · https://pypi.org/project/ms2lda/ (v2.0.1).
- **Idea:** descubre Mass2Motifs (patrones recurrentes de fragmentos y pérdidas) y los anota automáticamente con Spec2Vec contra un MotifDB reconstruido y consultable con MassQL.
- **Ganancia:** solo reporta calidad de anotación de motivos (SOS medio 0,72), no mejora de retrieval.
- **Cómo enchufarlo:**
  1. Ajustar LDA offline sobre la librería GNPS/MassBank más los espectros de test (es transductivo, pero no necesita etiquetas).
  2. Para cada espectro de test, sacar los motivos presentes con peso alto y su subestructura SMARTS anotada en MotifDB.
  3. Feature del LTR: fracción de motivos anotados cuya subestructura está en el candidato.
  - Útil para isómeros con diferente esqueleto (aglicona distinta). Coste moderado (LDA en CPU: minutos a decenas de minutos). La ganancia es incierta.

---

## Ideas secundarias (vigilar, pero no prioritarias)

| Trabajo | Link | Por qué está aquí y no arriba |
|---|---|---|
| **GEMS**: búsqueda aprendida sobre el grafo de isómeros con ediciones 2-switch guiadas por fingerprints MIST (Acikalin, Schroeder, Gomes; Cornell), arXiv 2610.23617 | https://arxiv.org/abs/2610.23617 | Hit@1 de 29,6 % en NPLIB1 y 30,2 % en MassSpecGym sin el target en la inicialización, unos 3 min. Genera estructuras fuera de la base de datos; útil si la verdad no está en PubChem/COCONUT. No se encontró código. Los autores dicen que el cuello de botella es el error de fingerprint. |
| **SOUR** (Coley lab): datos sintéticos guiados por simulación forward + adaptación en test, arXiv 2612.12176 | https://arxiv.org/abs/2612.12176 · https://github.com/coleygroup/SOUR | SOTA según el resumen, sin números visibles. Entrenamiento caro; revisar los pesos y si se usó NIST. |
| **SPARC**: especialización en test del predictor de espectros usando referencias recuperadas, arXiv 2609.35649 | https://arxiv.org/abs/2609.35649 | Idea afín a MARASON (recalibrar las intensidades con vecinos de librería). Sin números ni código. |
| **Test-time tuned LMs** para de novo (Mismetti, Krause, Graziani; ETH/IBM), arXiv 2510.23746 | https://arxiv.org/abs/2510.23746 | El de novo sigue siendo muy flojo (3 % top-1 en MassSpecGym). Poco útil para MRR@25. |
| **GLMR** "Breaking the Modality Barrier" (AAAI 2026) | https://arxiv.org/abs/2511.06259 | Generación condicionada por los candidatos recuperados; dice +40 % de top-1 relativo. Requiere entrenar un LM: viable offline, pero con riesgo. |
| **LSM-MS2** (Enveda, Asher et al.), arXiv 2510.26715 | https://arxiv.org/abs/2510.26715 | Foundation model del propio organizador: +30 % en isómeros difíciles. No consta que haya pesos públicos. Interesa para entender el dominio del test. |
| **FIORA** (BAM/FU Berlin), Nat. Commun. 2025 | https://github.com/BAMeScience/fiora | GNN de fragmentación local que dice superar a ICEBERG y CFM-ID, y además predice RT y CCS. Prototipo. **Verificar si el entrenamiento usa NIST** (probable); si es así, no usar los pesos. Puede reentrenarse con datos públicos. |
| **MassKG** (Zhejiang Univ., grupo de Xiaohui Fan), CSBJ 2024 | https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11415640/ | Fragmentación basada en reglas de reordenamiento de H y BDE, específica de productos naturales. Solo como servidor web; no se encontró código. |
| **MS2DECIDE** (Mejri, Beniddir; Paris-Saclay), Chemistry–Methods 2025 | https://chemrxiv.org/engage/chemrxiv/article-details/674496997be152b1d0b876a0 | Agregación con teoría de la decisión de GNPS + SIRIUS + ISDB-LOTUS. Está orientado a priorizar novedad, no a ranking. LTR (punto 1) es superior para nuestro objetivo. |
| **Winnow** (recalibración de confianza en de novo de péptidos), arXiv 2509.24952 | https://arxiv.org/html/2509.24952 | Calibración de scores y FDR trasladables a la fusión: calibrar cada scorer (isotónica por régimen) antes del LTR. |
| **Tesis USP 2025** (Barros, quimiodiversidad de Fabaceae con GNPS + SIRIUS + NAP + MS2LDA) | https://www.teses.usp.br/teses/disponiveis/60/60138/tde-19082025-144305/ | Caso aplicado; no aporta un método nuevo. |
| **Tesis UCR 2025** sobre ModiFinder y sus extensiones | https://escholarship.org/uc/item/57j8j38k | Embargada hasta nov. 2026; quizá ya accesible. Puede tener extensiones de ModiFinder para ranking de candidatos. |

## Idea propia (no sacada de la literatura, evidencia nula, coste muy bajo)
- **Restricción uno-a-uno entre moléculas de test.** Si las ~400 moléculas de test son distintas (InChIKey14 único), una misma estructura no puede ser la respuesta de dos moléculas. Cuando dos moléculas de test comparten el top-1 (frecuente con isómeros), hay que bajarlo en la que tenga menos evidencia. Una asignación húngara suave sobre los top-k (temperatura ajustable) solo reordena las posiciones 1–3, que es donde MRR más pesa. Validarlo simulando "test sets" de 400 moléculas desde la validación. Riesgo: si el test contiene duplicados o estereoisómeros que colapsan al mismo InChIKey14, puede hacer daño.

## Lagunas de la búsqueda
- No encontré trabajos 2023–2026 en chino, japonés o coreano con un método de re-ranking para productos naturales que fuera claramente aplicable. Los resultados en chino fueron revisiones. MassKG es el único método chino relevante.
- No encontré una tesis de máster o doctorado reciente centrada en LTR o fusión para identificación MS/MS. Las de USP, UNESP y UCR son aplicadas o están embargadas.
- No hay solución pública ganadora de CASMI 2026 (la competición cierra el 14-12-2026).

## Recomendación de ejecución (orden)
1. **Espectro consenso + agregación de scores por molécula** (punto 2) y **features de cobertura y factibilidad** (punto 3): medio día.
2. **LTR estilo MS-AGG** con las features de vecindario, entrenado *out-of-fold* con split por scaffold, sustituyendo a RRF (punto 1): 1–2 días. Es la mayor ganancia esperada (+5–10 pp en top-1 según los benchmarks; en MRR@25 probablemente algo menos).
3. **Propagación en red** y **consistencia de clase** como features extra (puntos 5–6), aceptándolas solo si mejoran la CV agrupada.
4. ModiFinder y MS2LDA solo si hay tiempo. MARASON solo si ya tenemos la infraestructura de entrenamiento de ICEBERG sin NIST.
