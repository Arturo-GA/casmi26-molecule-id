# Hoja de ruta CASMI 2026: 25-nov → 14-dic

24-nov-2026, 12:55 Perú. Evidencia: los siete informes de `scratchpad/w1/` (history.md, public_base.md, headroom.md, assets.md, literature.md, kaggle_intel.md, inline_transductive_check.md), los tres jueces (refutador, factibilidad, valor) y una verificación mía de `w2/coverage/glyco_ceiling.csv` y `prop_hits.json`. "Estimación" marca una cuenta mía o de un juez, con la aritmética a la vista; "lectura" marca una interpretación. El envío 58833337 (GEN v1 sobre la 0,509) seguía pendiente en la última consulta (12:40 Perú).

## 1. Diagnóstico

- **Dónde se pierde.** ≈42 % de las moléculas públicas no tienen la respuesta en la lista (inferido de una sonda K=1; rango 32–48 %), ≈12 % la tienen en los puestos 2–25 (cola 0,034) y ≈46 % aciertan el líder (history.md §4, headroom.md §6).
- **Grupo débil** (todo positivo, biblioteca < 0,825, ExtLib sin cambio): 0,127 de 0,500, con la respuesta en el puesto 1 o ausente; invertir sus listas deja 0,006 (public_base.md §1).
- **Por qué fallamos.** 0 de 7 pares positivos en bases fuertes: reordenábamos las mismas candidatas con componentes más débiles que los de la base, validados en bancos de otra química que erraron el signo; tres tocaron el puesto 1, y borrar respuestas para simular ausencias infló los aciertos 3–5× (history.md §1–2).
- **Qué cambia.** La capa pública está saturada: desde el 22-nov todo prior nuevo en 2–25 dio ≤ 0 y solo sumó una fuente nueva de candidatas, la VT, +0,004 (kaggle_intel.md §6). Toca aportar solo candidatas nuevas, con el líder fijo y donde la lista está vacía, medidas antes con sondas de mucha señal, y elegir finales que superen al bloque que enviará la 0,509 tal cual.

## 2. Dónde está el margen

| Bolsillo | Cifra | Fuente | Incertidumbre |
|---|---|---|---|
| Ausentes | ≈42 % de las moléculas; techo de una inserción en el puesto 2 ≈ +0,21 (escalado al LB) | headroom.md §4, §6 | Composición inferida. Reparto de clases 16/45/39 o 28/20/52, sin verificar (history.md §4) |
| Cola 2–25 | 0,034; llevarla toda al puesto 1 daría ≈ +0,087 | headroom.md §6 | Todo lo nuestro que tocó el puesto 1 restó |
| Cola del grupo débil | ≈0,001. De los 0,006 que quedan al invertir, 0,005 son aciertos de puesto 1 caídos al 25 | celda 0 de la 0,509 (juez refutador) | Medido por su autor sobre 0,500. En R10b el grupo débil tiene un 29 % de respuestas en la cola (history.md §4) |
| Valor de un acierto | Público: puesto 1 ≈0,008, puesto 2 ≈0,004. Privado (~275 moléculas): 0,0036 por unidad de RR, 0,0018 por un puesto 2 | history.md §2; jueces | Ruido de reejecución ±0,002 |
| Familias dentro del test | 30 de 250 ejemplos NP (12 %) son una edición de uno de sus 3 vecinos espectrales (padre oráculo); 19–20 tienen ese vecino a coseno ≥0,7. Conjuntos de 1 a 22 candidatas, mediana 3–4; al azar se acierta el 39 %. Polaridad: 10 todo-positivas, 18 con ambas, 2 solo negativas | inline_transductive_check.md; prop_hits.json | Moléculas públicas y conocidas. En R10b, 1 acierto en 133. Densidad en el test oculto desconocida |
| Glucósidos | 40 de 250 (16 %). Cadena completa en 21 (8,4 %): 13 monoglucósidos (conjuntos de 1–6) y 8 disacáridos (4–55). Las 21 agliconas están en el pool; solo 2 cadenas son todo-positivas | glyco_ceiling.csv (verificado) | Compuestos conocidos; una aglicona nueva rompe la cadena |
| Generación de novo | 2,5 % donde la respuesta falta de verdad (4/160 en R10b); 1–3 de 22 NP no vistos | history.md §1 | 58833337 dirá si el grupo débil la paga |
| Clase 1 entre instrumentos | Umbral de ExtLib 0,85→0,80: +0,006, la única ganancia pública en el puesto 1 | literature.md §1; kaggle_intel.md §1 | El retador por entropía y la recuperación con espectros de train dieron +0,000 (alexchilton) |

**Lecturas (estimaciones):**

- **Insertar en el grupo débil casi no cuesta.** Con su cola en ≈0,001, insertar en el puesto 2 de todas sus listas cuesta como mucho ≈0,0003 en el público (cota: coste ≤ cola/3), menos de una décima de acierto (0,004). En el público, cualquier fuente que acierte una vez se paga. El riesgo está en el privado, si su grupo débil tuviera más cola, como R10b.
- **Lo alcanzable.** Sumando los centrales del juez de valor para S1–S4 sale ≈ +0,004 privado (0,0015 + 0,001 + 0,001 + 0,0007), sin garantía de que sean independientes.
  - El oro (≈0,517) pide +0,008 sobre 0,509: en el público, 1 acierto de puesto 1 o 2 de puesto 2; en el privado, ≈4–5 de puesto 2 (0,008 × 275 / 0,5).
  - Solo se llega si el test oculto tiene familias como los ejemplos NP (P ≈ 0,4–0,5 según el ideador) y varias fuentes aciertan a la vez.
  - El objetivo realista es un incremento privado positivo y acotado sobre la 0,509: un solo acierto neto pone por delante de todos los que envíen la base tal cual (juez de valor). El oro es el lado alto, no el plan.
- **La base pública se mueve.** El grupo de 0,509–0,515 subió +0,010–0,018 en cuatro días, al ritmo de la base (kaggle_intel.md §5, inferencia). Portar la pila a cada base pública mejor y verificada vale tanto como una capa nueva.
- **La cola** es el otro bolsillo grande, pero no hay ninguna idea con evidencia para atacarla en 20 días sin mover el líder.

## 3. Cartera priorizada

| Tramo | Id | Idea (origen) | Jueces R / F / V | Central privado | Señal en | Coste |
|---|---|---|---|---|---|---|
| AHORA | A1 | Censo de familias dentro del test + compuerta offline del motor (COV-1, fase 0) | ahora / ahora / ahora | 0 (sonda) | 1–2 días | 2–3 h + 0,5 d de CPU; 1 envío sacrificado |
| AHORA | A2 | Valor de la cola en el subgrupo N, con truncado K=1 (COV-3 reformulada) | siguiente / ahora / ahora | 0 (información) | 1–2 días | 1–2 h; 1 envío sacrificado |
| SIGUIENTE | S1 | GEN-INSERT v2 (COV-4); condicionada a 58833337 | siguiente ×3 | +0,0015 | 2–3 días | ~1 d; ≤2 USD; subir 289 MB |
| SIGUIENTE | S2 | Motor de ediciones, disparador "familias" (COV-1 completo); condicionada a A1 | ahora ×3 | +0,001 | ~3 días | 1,5–2 d |
| SIGUIENTE | S3 | Motor, disparador "sospechosos de GNPS" (COV-5); condicionada a la compuerta del motor y a su censo | después / siguiente / siguiente | +0,001 | 3–4 días | 1–1,5 d + descarga |
| SIGUIENTE | S4 | Motor, disparador "Y0 de glucósidos" (COV-2 reducida); la última | después / siguiente / siguiente | +0,0007 | 3–4 días | 1,5–3 d |

### Cómo se decidió

- **COV-1** tiene la unanimidad, pero la parto en dos. La fase 0 (A1) mide antes la única incógnita que la decide, la densidad de familias en el test oculto, como pedía el refutador. La sonda lee ≈0,004 por padre acertado, mientras que la capa completa espera ~0,5–1 acierto público: así no se invierten 1,5–2 días a ciegas.
- **COV-3** entra en AHORA, con el truncado que proponen refutador y factibilidad: unas 3–4 veces más señal que el metano en el mismo envío sacrificado. S1 en N, S2 y S4 necesitan ese precio, y la sonda es disjunta de GEN, así que se lee limpia contra 58833337.
- **COV-2 y COV-5** (después / siguiente / siguiente) quedan como disparadores condicionales del mismo motor.
  - **COV-2 va último.** De sus 21 cadenas completas, 6 ya son aciertos oráculo de la propagación, entre ellas las 2 todo-positivas, y 13 son monoglucósidos que la VT ya puede proponer en el grupo fuerte.
- **Fusión acordada por los tres jueces.** COV-1, COV-5 y COV-2 son un solo motor con tres fuentes de padre: tabla de ediciones exactas, SMARTS, selector por fragmentos desplazados y un único escritor de los puestos 2–5. Cada disparador se envía como un interruptor, para que cada lectura sea un incremento emparejado.

### DESPUÉS (con cupo e ingeniería libres, en principio tras el 5-dic)

- **D1. Entropía/Flash como segundo comparador de biblioteca** (algoritmo sin entrenamiento; MS2DeepScore 2.0 solo si se aclara con qué datos se entrenó), insertando en el puesto 2 del grupo débil y nunca en el 1. Lo piden el refutador y el juez de valor, pero el retador por entropía de alexchilton dio +0,000 y la ExtLib es 98 % MSL sintética.
- **D2. Confianza por lista** (p1 de heliosli, receta pública), para elegir el puesto 2 o el 3 lista a lista fuera del grupo débil.
- **D3. Consenso de fórmula y aducto entre espectros** (formiato, Cl, 3–4 espectros), que alimenta la fórmula que usan GEN y el motor.
- **D4. Recentrar el prior de masa** por la corrección del electrón: de −1,5 a ≈ −0,4 ppm, solo en los puestos 2–25 (C23) y sin tocar la regla de puesto 1 (C26). Vale ≤ 1 molécula; se lee sola en un hueco libre.
- **D5. Pareja APRIOR+ y cola MIST en una sola lectura.** Son las únicas ganancias pequeñas con evidencia local razonablemente limpia (history.md §3). Hay que portarlas desde la 0,501, y nunca entran en el final prudente.
- **D6. Sonda "solo pool"** (headroom.md §7): mide qué parte del MRR público viene de fuera del pool. Solo hace falta si hubiera que reabrir X2.
- **D7. Atlas ICEBERG:** una prueba con 3 fórmulas, si Arturo abre la cuenta. Precedentes: FM-TAIL −0,003, ISDB −0,009.

### DESCARTADAS

- **X1. COV-7, base de 67 M estructuras** (los tres jueces): un nivel ordenado por los mismos FPNet ya dio 0,000 en el grupo débil, su 37 % de regeneración es recuperación de NP conocidos (la trampa del 12,2 % frente al 2,5 %) y exige subir 2–3 GB a 0,27 MB/s por un central de ≈ +0,0005.
- **X2. COV-6, PubChem sin documentación en el grupo débil** (refutador: descartar; los otros dos: después). La descarto como capa porque la clase 3 no está en PubChem, los huecos de PubChem en los puestos 2–5 del grupo débil ya están vacíos de respuestas, usa los mismos FPNet, sus precedentes son −0,0073, −0,035 y −0,007 y cuesta 20–40 min de ejecución; se reabre solo si D6 muestra mucha clase 2.
- **X3. Opción NB de la VT** (anclas de vecinos, apagada en producción): COV-1 la supera; no merece un envío (juez de valor).
- **X4. Las 141.899 estructuras de la ExtLib como nivel EXTRA:** es el mismo mecanismo que X1/X2, sobre todo con conjugados sintéticos MSL.
- **X5. Reordenadores propios, votantes de líder y priors de cola** (HR, EPRIOR, DOCLEAD, FM-TAIL, MIST-VOTE y las variantes fm0, ice_safe e ice_free): 0 de 7 en bases fuertes.
- **X6. Generador en modo negativo:** nadie lo propuso y no cabe en 20 días. Las listas solo negativas solo pueden ganar estructuras por el motor (S2, S4).

### Trabajo transversal (no es una apuesta: lo necesita todo lo anterior)

- **T1.** Leer 58833337: el puntaje y la duración desde el envío hasta COMPLETE, que será la primera medida del tiempo oculto con GEN.
- **T2. Auditoría de aductos.** Comprobar los diez aductos del test ([M+CH2O2-H]-, [M+Cl]-, pérdidas de agua) en cada etapa que construye una ventana de masa.
  - La celda ExtLib usa [M+HCOO]- y omite Cl y las pérdidas de agua, con efecto esperado ≈0 (history.md §3).
  - El resto de las etapas está sin revisar (headroom.md §7). Una ventana mal construida deja la respuesta fuera por construcción; si aparece una, su arreglo pasa a AHORA.
- **T3. Infraestructura:**
  - un único dataset privado de código con un único cargador sha256: quedan ~7 KB bajo 1 MiB, y con cargadores separados de 2 KB no caben más de ~3;
  - guardia de tiempo y restauración por celda;
  - modo de disparo forzado para el commit;
  - un validador que compruebe líderes idénticos y cuente las listas tocadas por cada capa.
- **T4. Cumplimiento y portabilidad:**
  - copias privadas con versiones de los datasets públicos que monta la base;
  - la receta de entrenamiento de M050 y M junto al dataset MIST;
  - una variante con filtro NIST;
  - celdas que solo lean intermedios estándar, con alternativas, para portarlas a una base nueva en ≤ 1 día.
- **T5. Ruido de reejecución.** Reenviar una vez la versión de 58833337 con uno de los 3 envíos que caducan hoy a las 19:00 Perú. Si la reejecución es determinista, cada diferencia pública es exacta y las compuertas se pueden afinar. Riesgo: no está verificado si las reejecuciones ocultas comparten el tope de 2 sesiones por lotes; enviada ahora, terminaría esta noche (estimación: +6,2–6,8 h), antes de los commits de mañana.

## 4. Fichas

### A1. Familias dentro del test, fase 0 (COV-1)

**Señal.** Si la molécula B del test se parece espectralmente a la A (coseno modificado ≥ 0,7, ≥ 6 picos, mismo aducto) y sus masas neutras difieren en una edición NP exacta (±5 ppm), B es probablemente A más esa edición. Ninguna etapa pública genera candidatas a partir de aristas entre moléculas del test: N-1c solo reordena.

**Mecanismo y enganche.** Una celda después de C49 y de GEN, cargada desde el dataset privado.
- Reutiliza `build_spectra` y `modified_cosine` de C28, ampliando los aductos de [M+H]+/[M−H]− a los diez del test.
- Antes del coseno, filtra los pares por Δ exacta, así que todo tarda segundos.
- **Padre confiado** (restricción del refutador): ExtLib a coseno ≥ 0,80 en el puesto 1, una inserción de la VT en el puesto 1, o una coincidencia de biblioteca casi idéntica (umbral a fijar en el protocolo). No basta `library_max ≥ 0,85`: en R10b, ese estrato tiene el líder correcto solo en el 7,4 % (headroom.md §2).
- **Hijo:** una lista no confiada (grupo débil o N).

**Experimento 1: sonda de censo** (2–3 h de código, 1 commit, 1 envío sacrificado).
- En cada lista padre con una arista válida hacia un hijo no confiado, metano al puesto 1 y el líder al 2. La lectura esperada es ≈ −0,004 por cada padre acertado (0,5/≈127).
- **Compuerta preinscrita:**
  - Δ ≤ −0,006: construir S2.
  - −0,006 < Δ ≤ −0,003: solo la rama del grupo débil, y solo si pasa el experimento 2.
  - Δ > −0,003: archivar el disparador interno. El motor sigue vivo para S3 y S4 si sus compuertas pasan.
- **Base de la sonda:** la versión de 58833337. Los padres son listas fuertes y GEN solo toca listas débiles, así que se lee limpio contra ese puntaje (la celda GEN fija la semilla por molécula). Si 58833337 falla o lee ≤ 0,507, se monta sobre la 0,509 sin GEN y se lee contra el 0,509 público.

**Experimento 2: compuerta offline del motor** (CPU, 0 USD, 0,5 días).
- **Datos:** ejemplos NP con padres realistas. Un vecino sirve de padre solo si tiene un espectro de la misma estructura en otra biblioteca del train a coseno ≥ 0,8 (la ExtLib no está en local); como variante, inyectar un 10 % de padres erróneos. Se aplican las puertas exactas de Kaggle.
- **Selectores:**
  - azar;
  - kit con hold-out por andamio, que necesita torch (RunPod, ~1 USD, o el intérprete que Arturo autorice);
  - consistencia de fragmentos desplazados, reimplementada desde el artículo de ModiFinder (el paquete tiene licencia académica).
- **Compuerta:** ≥ 10 moléculas con la respuesta en los puestos 2–5 y precisión ≥ 20 % en el puesto 2; ≤ 1 disparo falso por cada 100 listas reales de R10b.
- **Medir además** qué parte de los productos ya está en el nivel VT (derivados de un paso del pool). Eso delimita el territorio propio: ediciones de dos pasos, padres fuera del pool y selección en listas fuertes.

**Leaderboard.** La sonda resta ≈ 0,004 por padre acertado. La capa completa (S2) suma ≈ 0,004 por cada acierto en el puesto 2.

**Ganancia.** Directa, 0. Decide si invertir 1,5–2 días-ingeniero en S2 y cómo repartir el trabajo de S3 y S4. Si hay familias, S2 vale ≈ +0,0024 privado; si no, ≈ 0 (juez de valor).

**Riesgos.**
- Pares casuales entre quimiotipos comunes (flavonoides, terpenoides) inflan el censo.
- Una puerta de padre demasiado estricta puede leer 0 aunque haya familias.
- Nunca es un final.

**Aprobación.** kernel-push, 1 envío sacrificado y el dataset privado de código (T3).

### A2. Valor de la cola en el subgrupo N (COV-3 reformulada)

**Señal.** N son las listas con biblioteca < 0,825, ExtLib sin cambio en el puesto 1 y al menos un espectro negativo; la base las llama fuertes solo por ese negativo. En los ejemplos NP tienen espectro negativo:
- el 59 % de las moléculas;
- 18 de los 30 aciertos de la propagación;
- 29 de los 40 glucósidos.

Esas moléculas nunca pueden caer en el grupo débil (public_base.md §2; jueces).

**Mecanismo y enganche.** Una celda mínima al final (~1,5 KB, cabe en línea) reconstruye N con el código de grupos de C49 y trunca esas listas a K=1: es `build.py --truncate` restringido a N.
- **Truncado frente a metano.** El truncado mide todo el valor de la cola de N con 3–4 veces más señal en el mismo envío sacrificado, y acota el coste del puesto 2 (coste ≤ cola/3).
- **Puesto 3.** El juez de valor proponía probarlo; queda acotado igual.

**Experimento previo** (1–2 h, 0 USD): comprobar que el código reproduce exactamente los grupos de C49 en R10b y en las 12 filas visibles; contar |N| y su solape con los disparadores de GEN, A1 y S4.

**Leaderboard.** Se construye sobre la versión de 58833337 (con la misma salvedad que A1 si falla o lee ≤ 0,507): GEN solo toca listas todo-positivas y N exige un espectro negativo, así que los grupos son disjuntos.
- **Compuerta preinscrita:**
  - Δ ≥ −0,003: N es barato (coste del puesto 2 ≤ 0,001). GEN y el motor pueden insertar en el puesto 2 de N.
  - Δ ≤ −0,008: N es caro. En N, solo el puesto 3 o posteriores, y solo con disparadores anclados.
  - Entre medias: puesto 3 en N.

**Ganancia.** Directa, 0.
- Si N es barato, extender las inserciones a N añade ~40–60 % a su ganancia, ≈ +0,001–0,003 (ideador, juez de valor).
- Si es caro, evita entre −0,002 y −0,005.
- Lo más probable es "moderadamente caro" (juez de valor): la VT ya escribe los puestos 3–10 en N, y su top-25 dio 0,024 fuera del grupo débil.

**Riesgos.**
- Ruido de ±0,002.
- Si los grupos no coinciden exactamente con C49, la lectura no vale.

**Aprobación.** kernel-push y 1 envío sacrificado.

### S1. GEN-INSERT v2 (COV-4)

**Señal.** Mejor condicionamiento de FRIGID (history.md §3; ideador):
- en timsTOF (banco E), M acierta 52/400 frente a 27/400 de M050, con precisión del 35 % frente al 23 % a τ 0,7;
- la unión de ambos llega a 60, pero elegir uno solo por similitud máxima se queda en 48: la ganancia necesita dos huecos.

**Mecanismo y enganche.** Las mismas `gen_cell.py` y `gen_worker.py`, que ya tienen los interruptores samples, promote y max_heavy.
- **Dos codificadores:** M050 y M, con 32 muestras cada uno. La estructura más parecida va al puesto 2; la mejor del otro codificador, al 3 si es distinta y τ ≥ 0,7.
- **Enrutado por tamaño:** saltar líderes de más de 30 átomos pesados (aciertos de 2,8 % a 30–40 átomos y 0,8 % a ≥ 40) y gastar ese tiempo en 64 muestras para los de ≤ 25 (+8 %).
- **Grupo débil:** τ ≥ 0,6, insertar o promover. En N, solo si A2 sale barato.
- **GPU 1 en segundo plano** (patrón heliosli): solo si lo nuestro en serie pasa de ~1,5 h; cuesta +1 día de trabajo.
- **Opcionales:** el MIST de NPLIB1/canopus, solo si sube ≥ 0,02 el Tanimoto en NP que no estén en MassSpecGym/NPLIB1 (y tras comprobar su procedencia); el consenso con MS-GPT (literature.md §2), solo si mejora la precisión en la misma réplica.

**Experimento** (después de 58833337; CPU, 0 USD, ~2 h).
- **Datos:** las salidas en caché del banco E (`score_E_M.json`, `score_E_M050.json`).
- **Coste en listas reales:** necesita muestreo nuevo, porque las salidas de R10b están condicionadas solo con M050. RunPod 4090, ~1–2 USD, con `kg_env.sh` corregido a torch 2.11/cu130 (juez de factibilidad).
- **Compuerta:** la regla de dos huecos da ≥ 1,3 veces los aciertos de v1 en E, y el coste en listas reales del grupo es ≥ −0,001.

**Regla según v1** (juez de valor):

| 58833337 | Qué hacer |
|---|---|
| ≥ 0,511 | v2 completo |
| 0,508–0,510 | v2 solo si pasa la compuerta, sin bajar τ |
| ≤ 0,507 | no bajar τ; revisar la duración; no usar GEN como base hasta conocer la causa |

**Leaderboard.** Un envío que sustituye v1 por v2, leído contra 58833337. Resuelve 0–2 aciertos, así que sirve sobre todo de veto: con Δ ≤ −0,004, volver a v1.

**Ganancia** (juez de valor).
- Cuenta: ~70 ausentes privadas en el grupo débil × 0,3 de disparo extra × 3–5 % de precisión real ≈ 0,6–1,0 aciertos a RR ~0,42, más "insertar o promover".
- Resultado: ≈ +0,0015 privado, rango −0,001 a +0,005.

**Riesgos.**
- El banco E es enveda-180 sintético, el tipo de banco que ya engañó.
- M tiene peores huellas de NP (0,455 frente a 0,534).
- Donde la respuesta falta de verdad, acierta el 2,5 %.
- FRIGID en la GPU 1 ya está en el 0,508 público de heliosli.
- Añade +30–40 min en serie.
- RAM: cargar en paralelo el `DLM.ckpt` de 2,68 GB.

**Aprobación.** Subir M (289 MB, ~20 min) a un dataset privado propio; RunPod ≤ 2 USD; kernel-push; 1 envío.

### S2. Motor de ediciones, disparador "familias" (COV-1 completo)

Solo si A1 lo justifica.

**Mecanismo y enganche.** Sobre la celda de A1:
- **Enumeración:** SMARTS de RDKit en cada sitio, con la tabla de ediciones: ±O, ±CH2, ±CH2O, ±C2H2O, ±hexosa, ±desoxihexosa, ±pentosa, ±glucurónido, ±H2, ±C5H8 y combinaciones de dos pasos.
- **Filtros:** quedarse con los productos que tienen la fórmula de B y descartar claves ya presentes, promoviéndolas si están por debajo del puesto 2.
- **Orden:** z(consenso del kit v1+v80, vía `vt_kit_features`/`vt_kit_model` de C49) + z(fragmentos desplazados).
- **Escritura:**
  - grupo débil: el mejor producto al puesto 2 y hasta 3 más en los puestos 3–5;
  - N: según A2;
  - listas fuertes por biblioteca: puesto 3.
- El líder no se mueve nunca.

**Coste.** 1,5–2 días-ingeniero: compuerta 0,5 d (ya hecha en A1), celda 0,75 d, `build.py` y validador 0,25–0,5 d. En Kaggle, +5–10 min de CPU.

**Leaderboard.** Un envío sobre la pila vigente. Preinscribir el número de disparos esperado a partir de la lectura de A1.

**Ganancia.**
- **Juez de valor:** 115 ausentes privadas × 7,6 % con un vecino de una edición a coseno ≥ 0,7 × 0,35 de padre confiado y correcto × 0,8 de supervivencia a las puertas ≈ 2,4 respuestas en conjuntos de ~3. A RR ~0,27 da ≈ +0,0024 si hay familias (P ≈ 0,4–0,5); central ≈ +0,001, rango −0,0005 a +0,008.
- **Refutador:** +0,001, rango −0,002 a +0,006.
- **En el público:** ~0,5–1 aciertos.

**Riesgos.**
- La elección del isómero posicional es débil: MIST eligió bien una sola vez en R10b.
- ~10 % de los padres confiados están equivocados.
- El puesto 3 tiene coste en las listas fuertes.

**Aprobación.** kernel-push y 1 envío.

### S3. Disparador "sospechosos de GNPS" (COV-5)

**Señal.** 87.916 espectros de desconocidos anotados como "conocido + Δm" (Bittremieux 2023). La ExtLib no tiene ninguna fila de esta fuente (literature.md §9). Es la única fuente pública de espectros del régimen de clase 3.

**Mecanismo y enganche.**
- Un dataset privado con picos, precursor, aducto, padre y Δm, sin los campos de fórmula (BUDDY entrena con NIST20).
- Búsqueda después de C49: misma polaridad, precursor ±10 ppm, coseno ≥ 0,7 con ≥ 6 picos.
- Cada Δm se traduce a una edición del motor, que enumera y ordena como en S2.

**Experimento** (tras aprobar la descarga; CPU, 0 USD, ~1 día). Emparejar los 250 ejemplos NP y las 1.312 consultas de R10b.
- **Compuerta:** ≥ 3 % de ejemplos NP emparejados, con ≥ 40 % de acierto en la enumeración, y ≤ 2 % de disparos falsos en R10b.

**Leaderboard.** Un incremento emparejado sobre la pila, con o sin S2.

**Ganancia** (juez de valor). 115 ausentes × 1–5 % emparejadas × 0,5 de padre y edición correctos × RR 0,27 ≈ 0,15–0,8 unidades: de +0,0005 a +0,003, central ≈ +0,001.

**Riesgos.**
- La tasa de emparejamiento de timsTOF contra Orbitrap/QTOF es desconocida.
- 852 de los 1.350 desplazamientos frecuentes no tienen explicación.
- La posición del cambio no queda fijada.

**Aprobación.** La descarga (Zenodo 10.5281/zenodo.8282733; CC0 según el texto del artículo). El tamaño no está declarado: se estima en 100–300 MB y hay que confirmarlo antes de bajarlo. Además, dataset privado, kernel-push y 1 envío.

### S4. Disparador "Y0 de glucósidos" (COV-2 reducida)

**Señal.** El ion de la aglicona (Y0) más las pérdidas de azúcar: 162,0528, 146,0579, 132,0423, 176,0321, 308,1107, 324,1056 y 294,0950.

**Lo que le queda propio** (glyco_ceiling.csv, verificado).
- Ya cubierto por otros:
  - las 21 cadenas completas tienen la aglicona en el pool;
  - 13 son monoglucósidos, con conjuntos de 1–6, que la VT ya puede proponer en el grupo fuerte;
  - 6 de las 21 ya son aciertos de la propagación, entre ellas las 2 todo-positivas.
- Solapamiento con S2: 12 de los 30 aciertos de la propagación son glucósidos.
- Propio: 8 disacáridos (7 de desoxihexosa+hexosa, con conjuntos de 16–55) y la elección guiada por Y0 en las listas fuertes y en N.

**Mecanismo y enganche.** Un plugin del motor.
- Y0 → agliconas del pool con esa fórmula, ordenadas por subespectro y documentación.
- Enumeración de O-glicosilaciones, incluidos los disacáridos, y orden del motor.
- **La compuerta compara estructuras** (el InChIKey14 de la aglicona), **no fórmulas.** La de fórmulas bloquea justo el caso objetivo: kaempferol y luteolina comparten C15H10O6.

**Experimento** (CPU, 0 USD, 1–1,5 días). Sin oráculo, dejando fuera la propia molécula.
- **Compuerta:** la respuesta queda en el puesto ≤ 5 en ≥ 25 % de los glucósidos, con precisión ≥ 15 % en el puesto 2, y ≤ 1 % de disparos en R10b (que casi no tiene glucósidos).

**Leaderboard.** Un incremento emparejado. Se espera ≤ 1 acierto público, así que solo sirve de veto.

**Ganancia** (juez de valor). 115 × 16 % × 0,4 de cadena completa × 0,4 que pasa la compuerta × 0,7 no cubierto por la VT ≈ 2,1 respuestas × RR 0,25 ≈ +0,0019, si los glucósidos ocultos se parecen (P ≈ 0,5). Central ≈ +0,0007, rango −0,002 a +0,005.

**Riesgos.**
- Una aglicona nueva rompe la cadena.
- Los C-glucósidos y los azúcares ramificados o acilados (5 de 40) no se enumeran.
- Casi todo cae en listas fuertes, donde la cola sí vale.

**Aprobación.** kernel-push y 1 envío; opcional, RunPod ≤ 2 USD.

## 5. Calendario (hora de Perú)

**Ritmo.**
- **Envíos.** El cupo se reinicia a las 19:00 y cada lectura tarda ~6–7 h. Conviene enviar en dos tandas: hacia las 08:00–10:00 (se lee por la tarde) y después de las 19:00 (se lee de madrugada).
- **Commits.** Cada uno espera 0–4 h en cola y tarda ~45 min.
- **Cupo.** Previstos ≈ 13–29 envíos útiles de los ≈ 100 posibles (estimación): el cuello de botella es la ingeniería, no el cupo.
- **GPU de Kaggle.** Los ~3 commits antes del 27-nov ≈ 2,2 h de las 14,84 h (el doble si las 2 T4 cuentan doble).

| Fecha | Trabajo | Envíos | Se decide |
|---|---|---|---|
| Hoy, 24-nov | Desde ~15:10 llega 58833337 (T1; estimación: envío a las 08:58 + 6,2–6,8 h, más cola si la hubo). Código de las sondas A1 y A2. Réplica de S1 en el banco E (CPU). Antes de las 19:00, T5 si se aprueba | 0–1 | Base de trabajo |
| 25-nov | Mañana: 2 kernel-push (A1, A2) en modo de disparo forzado; envíos hacia el mediodía; lectura ~19:00–21:00. Durante el día: compuerta offline de A1, T2, T3, y censo de sospechosos si hay descarga | 2 | — |
| 26-nov | Lecturas de A1 y A2. Si procede: muestreo de FRIGID con M en RunPod y subida de M; arranca S2 | 0–1 | S2 sí o no; política de N; S1 sí o no |
| 27-nov | Commit y envío de S1. A las 19:00 se renuevan las 30 h de GPU de Kaggle | 1–2 | — |
| 28–30-nov | S2 (celda, commit, envío); S3 sobre el motor si su censo pasó | 2–4 | Conservar o retirar S1 y S2 |
| 1–5-dic | S3 y S4 como incrementos; primera lectura de la pila completa; portar a una base pública nueva si su puntaje está verificado | 4–8 | Pila candidata para el final audaz |
| 6–10-dic | DESPUÉS con cupo libre (D4, D1, D5); segunda lectura de los candidatos a final si T5 mostró ruido. El 7-dic vence el plazo de reglas y fusión de equipos | 3–8 | — |
| 11–12-dic | Código congelado; últimos envíos nuevos el 12-dic | 1–3 | — |
| 13–14-dic | Selección de los dos finales el 13; el 14 queda de reserva (confirmar la hora de cierre en Kaggle) | 0 | Finales |

### Los dos finales

**Prudente.** La base pública vigente, más GEN v1 si 58833337 ≥ 0,508, más solo capas con Δ emparejado ≥ 0 que escriban en el grupo débil, o en N si A2 lo declaró barato. Nada que pueda mover un líder. Candidato provisional desde esta noche: 58833337, si puntúa ≥ 0,508.

**Audaz.** La pila completa que sobreviva: S1–S4, las ramas de N y de listas fuertes, y D4 si su lectura no fue negativa.
- **Requisitos:** lecturas encadenadas ≥ 0, y la lectura de la pila completa ≥ prudente − 0,002.
- **Si queda ≤ prudente − 0,004,** el final audaz pasa a ser la mejor pila intermedia.

**Riesgos de cumplimiento** (valen para los dos):
- **NIST.** La 0,509 ya quita las 117 filas derivadas de NIST y `build.py` filtra por defecto. Los afinados M050 y M deben ir con su receta y la lista de datos: un derivado sin receta no se admite (D/749217, D/756893).
- **Licencia del checkpoint de FRIGID** (Zenodo 23543494), sin verificar: comprobarla antes del 12-dic. El FRIGID oficial está permitido (D/746430).
- **Sospechosos de GNPS:** CC0, pero sin los campos de fórmula de BUDDY (NIST20).
- **Datasets montados.** Todos deben tener versiones (si no, HTTP 400), y mejor que sean copias privadas nuestras. Si una dependencia pública desaparece, solo afecta a los envíos nuevos, no a los ya puntuados.
- **Descalificación.** Un final descalificado no arrastra al otro (kaggle_intel.md §3): cualquier pieza dudosa va solo en el audaz.

## 6. Regla de apilado de ganancias pequeñas

**1. Entrada.** Una capa entra en la pila solo si cumple las tres condiciones:
- (a) superó su compuerta offline preinscrita;
- (b) su diseño acota la pérdida: el validador del commit exige 12/12 líderes iguales a la base, y solo escribe donde el precio lo permite (grupo débil: puesto 2; N: según A2; listas fuertes por biblioteca: puesto 3 o posterior);
- (c) su lectura emparejada contra la pila anterior lo permite:

| Lectura | Qué hacer |
|---|---|
| Δ ≥ 0 | Entra |
| −0,002 < Δ < 0 | Entra solo si escribe exclusivamente en el grupo débil |
| Δ ≤ −0,002 | Sale |
| Δ ≤ −0,006 | Investigar antes de seguir: probablemente se movió un líder o una guardia de tiempo saltó una capa |

**2. Ganancias pequeñas** (regla de Arturo). Una capa con Δ = 0 y diseño acotado se queda. No se exige significación: un acierto (0,004) es solo el doble del ruido de reejecución. Si T5 muestra que la reejecución es determinista, cualquier Δ < 0 fuera del grupo débil saca la capa.

**3. Lecturas en cadena.**
- Cada capa se lee sobre la pila vigente.
- Nunca dos capas nuevas en el mismo envío, ni una sonda destructiva junto a una capa.
- Antes de enviar, se preinscriben los disparos esperados, porque los logs ocultos no se ven.

**4. Arbitraje.** Un único escritor de los puestos 2–5, en este orden: primero los disparadores anclados (S2, S3, S4), luego GEN, luego el resto. Lo que sobra va a los puestos 6–25 del grupo débil.

**5. Tiempo.**
- Cada celda lleva su guardia y su restauración.
- Se anota la duración, del envío a COMPLETE, de cada lectura.
- Si lo nuestro en serie pasa de ~1,5 h, se mueve GEN a la GPU 1 antes de añadir nada más.

**6. Comprobación de la pila.**
- Cada 3 capas, y en cualquier caso antes del 10-dic, se lee la pila completa.
- Si queda más de 0,004 por debajo de la suma de sus incrementos, se vuelve a la última pila buena y se buscan las piezas leyendo por mitades.

## 7. Decisiones que necesita Arturo ahora

1. **T5 hoy, antes de las 19:00:** reenviar la versión de 58833337 con uno de los 3 envíos que caducan, para medir el ruido de reejecución. Necesita un candado propio, porque el de 58833337 impide repetir la operación por diseño. **Recomiendo: sí.** No gasta cupo útil y fija cómo leer todo lo demás.
2. **Sondas A1 y A2:** 2 kernel-push y 2 envíos sacrificados el 25-nov, construidos sobre la versión de 58833337 (o sobre la 0,509 sin GEN si esta lee ≤ 0,507); nunca serán finales. **Recomiendo: sí.**
3. **Regla de base tras 58833337:**
   - ≥ 0,511: v2 completo;
   - 0,508–0,510: conservar v1 y hacer v2 solo si pasa su compuerta;
   - ≤ 0,507: GEN fuera de la base hasta conocer la causa.

   **Recomiendo: aprobarla ya.**
4. **Descarga de GNPS-SUSPECTLIST**, para el censo offline de S3. **Recomiendo: sí**, confirmando antes el tamaño en Zenodo.
5. **S1:** subir M (289 MB) como dataset privado propio y gastar hasta 2 USD de RunPod. **Recomiendo: sí**, pero solo si 58833337 ≥ 0,508 y la réplica en el banco E pasa la compuerta.
6. **T3 y T4:** dataset privado de código, copias privadas con versiones de los datasets públicos de la base, receta de M050 y M, y variante NIST. **Recomiendo: sí, esta semana.**
7. **Política de finales:**
   - congelar el código el 12-dic y elegir el 13-dic;
   - un final prudente acotado y uno audaz con la pila completa;
   - 58833337 como final prudente provisional.

   **Recomiendo: aprobarla ahora.** Si piensa fusionar el equipo, el plazo es el 7-dic.
