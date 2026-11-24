# Hoja de ruta: señales complementarias a los notebooks públicos (24-nov-2026)

**Pedido de Arturo (24-nov):** buscar dónde explorar ideas nuevas que suban el puntaje con señales complementarias a los notebooks públicos.

**Escrito por Claude el 24-nov hacia las 14:40 Perú (19:40 UTC), antes de conocer el puntaje de 58833337** (GEN v1 sobre la base pública de 0,509, enviado a las 08:58 Perú). La tabla de lectura de ese envío (ficha S2) queda fijada con este commit.

**Cómo se hizo.**
- Siete informes de evidencia: historia de nuestros experimentos, anatomía de la 0,509, dónde está el margen, recursos, literatura, foro y tablero, y un chequeo de propagación.
- Cuatro enfoques que propusieron 24 ideas: cobertura, discriminación entre isómeros, adquisición y cómputo, medición y finales.
- Tres jueces adversariales: refutador (R), factibilidad (F) y valor (V). Después, una síntesis.
- FAM-PROP, corrido hoy con protocolo previo.

La evidencia está en [research/senales_complementarias_20261124/](../research/senales_complementarias_20261124/); las 24 ideas con sus votos, en el anexo. Las secciones 1–7 son la síntesis. La sección 0 es mi lectura final y manda sobre la 7 donde difieren.

## 0. Lectura de Claude y decisiones

### Tres cambios en el diagnóstico

1. **El margen está en las respuestas que faltan y en cómo la tubería lee el test oculto.**
   - ≈42 % de las moléculas públicas no tiene la respuesta en la lista (inferido; 32–48 %).
   - Las capas de priors y los reordenadores ya no suman: 0 de 7 pares positivos nuestros sobre bases fuertes.
   - Desde el 22-nov la capa pública solo sumó una fuente nueva de candidatas: la VT, +0,004.
2. **El «puesto 2 casi gratis en el grupo débil» no está demostrado.**
   - Rehice la cuenta de la sonda del autor (0,127 → 0,006 al invertir listas de 25 entradas). Los líderes invertidos ya explican ≈0,005 de los 0,006.
   - Lo que queda es compatible con una cola que valga de 0,0003 a 0,021, según lo profunda que esté.
   - Mientras no se mida, lo robusto es insertar en el puesto 3. La simulación de finales atribuye a esa política casi todo el beneficio.
3. **El test oculto se parece a los ejemplos NP del organizador, no al test visible.**
   - El visible se comporta como enveda-180.
   - Polaridad: en los ejemplos NP, 41 % solo positivas, 52 % mixtas y 7 % solo negativas; en el visible, 69/24/7 %.
   - Así, el grupo débil (todo positivo) sería en el oculto más pequeño de lo que sugiere el visible.

### Lo que comprobé yo (además de los jueces)

| Afirmación | Dónde | Resultado |
|---|---|---|
| La VT arma, por polaridad, un ítem fusionado con la mediana de los precursores y el aducto más frecuente | `vt_core.py`, líneas 50–58 (código público) | Cierto. El propio código de la VT dice copiar al canal PubChem («exactly like the PubChem channel»); Engine 1 y ese canal no los releí |
| Con aductos mezclados, ese ítem queda incoherente | `ronda2/acquisition_and_compute/merged_view.json` | Ejemplos NP: 53/250 (21,2 %), desfase mediano de 11 Da. Visible: 4/400 (1,0 %). enveda-180: 1,2 %. riken: 18 %. gnps: 16 % |
| Polaridad | `ronda2/acquisition_and_compute/census.json` | Ejemplos NP: 102/130/18. Visible: 276/97/27 |
| Centro de masa | `census.json` (simulación de la corrección del electrón) | Moléculas solo positivas: mediana −1,98 ppm al estilo train y −0,23 al estilo oculto. La 0,509 centra en −1,5 |
| Cola del grupo débil | Mi cuenta y `ronda2/measurement_and_endgame/sim_endgame.log` | De 0,0003 a 0,021; con la forma de R10b, 0,0041 |
| Familias dentro del test | FAM-PROP, con protocolo previo | Pasa en los ejemplos NP (17 aciertos en 27 disparos). Falla la auditoría de R10b (1,45 disparos por cada 100 listas; el límite era 1). Aparcada |

### Cartera que recomiendo

1. **A2 · Contrato de entrada del test oculto.** Es la señal más complementaria: corrige cómo la tubería pública lee una adquisición que nadie ha ajustado.
   - **(a) Auditoría de los diez aductos** (CPU local, 0 USD, unas horas).
     - Pregunta: en los ejemplos NP, etapa por etapa, ¿caen la masa neutra y la fórmula verdaderas dentro de cada ventana con formiato, Cl, NH4, K y pérdidas de agua?
     - Una ventana rota excluye la respuesta por construcción; si aparece, su arreglo va primero.
     - Puedo empezarla ya.
   - **(b) A/B de la vista fusionada, solo FPNet.**
     - Brazos: el actual, solo el aducto mayoritario, un ítem por aducto, sin ítem fusionado y estilo entrenamiento.
     - Los pesos de terceros solo se cargan en un pod: RunPod (≤ 2 USD, con Codex) o un kernel CPU de Kaggle.
     - Compuerta: ΔMRR con IC95 > 0 en las moléculas afectadas, y Δtop-1 ≥ 0.
     - Si pasa: hook fijado por sha256 y un envío emparejado.
     - Central ≈ +0,002 privado (de −0,002 a +0,010).
   - **(c) MASS.**
     - Recentrar −1,5 ppm al centro estimado en la propia corrida (respaldo −0,4).
     - No se puede leer sola en el tablero: viaja en el primer envío constructivo.
     - Entre +0,001 y +0,002.
2. **S2 · GEN v2** (dos codificadores, enrutado por tamaño, puesto 3 por defecto), según la tabla preinscrita de 58833337 (ficha S2). ≈ +0,001.
3. **S1 · Motor de ediciones para el grupo débil** (FAM-PROP con protocolo nuevo), solo después de 1 y 2.
   - El tablero solo puede vetarlo: ≈0,5–1 acierto público.
   - Central ≈ +0,0013; de +0,002 a +0,004 si el test tiene familias.
4. **S3 · Sospechosos de GNPS** (descarga de 729 MB, CC0), solo si S1 sigue vivo.

Lo alcanzable si casi todo pasa: de +0,003 a +0,005 privado. El oro (≈0,517) pide +0,008 sobre la base, y solo llega por tres caminos: familias en el test con varias fuentes acertando, una base pública mejor o una fusión de equipos.

### Sondas: opcionales, no las recomiendo por defecto

Tu regla del 24-nov es enviar solo experimentos que valgan la pena. La síntesis propone tres envíos de diagnóstico que no suben el puntaje por sí mismos:

- **A1, truncar la cola del grupo débil a K=1.** Vale ≈ +0,0015 privado si la alternativa es insertar en el puesto 2, pero solo ≈ +0,0003 si insertamos en el 3 por defecto. Con la política del puesto 3, no compensa el envío.
- **A3, censo de familias** (metano en el puesto 1 de las listas padre que disparan). Decide si se invierten 3–4 días en S1. La alternativa es construir la variante del grupo débil y leerla como capa, sabiendo que solo veta.
- **T2, réplica de 58833337.** Mediría el ruido de reejecución: el «±0,002» que usamos no sale de una réplica documentada. Usaría uno de los 3 envíos de hoy, que caducan a las 19:00 Perú.

### Lo que necesito de ti

1. **A2(b):** ¿encargo a Codex en RunPod (≤ 2 USD) o kernel CPU en Kaggle (kernel-push)? Redacto el encargo cuando lo digas.
2. **Sondas A1, A3 y T2:** recomiendo que no, salvo T2 si quieres aprovechar hoy un cupo que se pierde.
3. **Fusión de equipos antes del 7-dic:** los tres jueces la señalan como la única palanca plausible hacia el oro. Es decisión tuya.

---

# Síntesis de la ronda 2 (25-nov → 14-dic)

24-nov-2026, 14:10 Perú (19:10 UTC). Evidencia: los siete informes de `informes_w1/` (history.md, public_base.md, headroom.md, assets.md, literature.md, kaggle_intel.md, inline_transductive_check.md); las 24 ideas y los jueces refutador (R), factibilidad (F) y valor (V); FAM-PROP, corrido hoy con protocolo previo (`experiments/fam_prop_20261124/RESULTS.txt`); y comprobaciones de la síntesis en `ronda2/` (`sim_endgame.log`, `sim_pairs*.log`, `merged_view.json`, `subsample_and_mass.json`, `census.json`, `census3.json`, `glyco_ceiling.csv`, `prop_hits.json`, `feasibility/frozen/F27_code.txt` (decodificado de un notebook público; no se guarda en el repo)) y en el tablero guardado `research/external/lb_20261124` (recontado). **Estimación** = cuenta mía o de un juez, con la aritmética a la vista; **interpretación** = lo que no es un hecho medido; «lectura» es siempre un puntaje del tablero. 58833337 (GEN v1 sobre la 0,509) seguía PENDING a las 14:22 Perú (`submission_watch4.log`). Sustituye a la hoja de la ronda 1 (copia en `ronda2/synth/ROADMAP_ronda1.md`).

> Rutas: los archivos citados por nombre están en `research/senales_complementarias_20261124/` (`informes_w1/`, `ronda2/`, `chequeos_inline/`).

## 1. Diagnóstico

- **Dónde se pierde:** ≈42 % de las moléculas públicas sin la respuesta en la lista (inferido; 32–48 %), ≈12 % con ella en los puestos 2–25 (cola 0,034), ≈46 % con el líder correcto. El grupo débil aporta 0,127 de 0,500 y ninguna fuente pública de candidatas funciona allí.
- **Por qué fallamos:** 0 de 7 pares positivos en bases fuertes: reordenábamos las mismas candidatas con componentes más débiles que los de la base, validados en bancos de otra química que erraron el signo al menos cinco veces; tres tocaron el puesto 1 y simular ausencias borrando respuestas infló los aciertos 3–5×.
- **Qué cambia:** la capa pública está saturada (desde el 22-nov solo sumó una fuente nueva de candidatas, la VT, +0,004); el «puesto 2 gratis en el grupo débil» de la ronda 1 era un error de interpretación (esa cola vale entre 0,0003 y 0,021) y hay que medirlo; el test oculto tiene una adquisición que nadie ha ajustado (diez aductos, corrección del electrón, vista fusionada rota en ~18 % de las moléculas tipo NP frente al 1 % visible).
- **Objetivo:** los finales compiten contra el bloque de clones; cuenta P(Δ privado > 0) más que E[Δ].

## 2. Dónde está el margen

| Bolsillo | Cifra | Fuente | Incertidumbre |
|---|---|---|---|
| Ausentes | ≈42 % de las moléculas; techo de insertarlas todas en el puesto 2 ≈ +0,21; equilibrio ≈1,8 % de precisión por lista insertada (escala LB) | headroom.md §4, §6 | Sale de una sonda K=1 sobre la variante 0,490 (history.md §4) |
| Cola 2–25 | 0,034; líder perfecto ≈ +0,087; puestos ≥3 al 2 ≈ +0,026 | headroom.md §4 | El grueso exige mover el puesto 1: nuestro récord ahí es 0 de 3 |
| Cola del grupo débil | T_w de 0,0003 (cola hacia el puesto 20) a 0,021 [0,009–0,033] (cola en el 2); con la forma de R10b, 0,0041 [0,0018–0,0064]. Insertar en el 2 de todas las listas débiles cuesta 0,0071 / 0,0011 / ≈0 (cola en el 2 / forma R10b / profunda) | sim_endgame.log (END-1); los tres jueces rehicieron la cuenta | ~44 listas débiles públicas (estimación de END-1). En R10b el grupo débil tiene 29 % de respuestas en la cola (headroom.md §2) |
| Valor de un acierto | Público: puesto 1 ≈0,008, puesto 2 ≈0,004. Privado (~275): 0,0036 por unidad de RR, 0,0018 por un acierto en el 2 | history.md §2; jueces | Ruido de reejecución ±0,002 |
| Familias en el test | Ejemplos NP: 30/250 son una edición de uno de sus 3 vecinos espectrales (padre oráculo). FAM-PROP con padres realistas: 27 disparos, 17 aciertos (63 %), 10 en conjuntos ≤4. R10b: 1 acierto en 133 inserciones; 1,45 disparos por 100 listas | inline_transductive_check.md; FAM-PROP RESULTS | Densidad en el test oculto desconocida; los ejemplos NP son conocidos y públicos |
| Polaridad | Ejemplos NP: 41 % solo positivas, 52 % mixtas, 7 % solo negativas. Visible: 69 / 24 / 7 % | census.json | Interpretación: si el oculto se parece a los ejemplos NP, el grupo débil (todo positivo) es mucho menor que el 270/400 visible |
| Glucósidos | 40/250; cadena completa en 21 (13 mono, 8 di con conjuntos de 16–55); 18 de esas 21 tienen ambas polaridades | glyco_ceiling.csv (recontado hoy) | Compuestos conocidos; una aglicona nueva rompe la cadena |
| Vista fusionada | 21,2 % de los ejemplos NP; 17,6 % [15,2–20,0] con 3 espectros por molécula; visible 1,0 %; enveda-180 1,2 % | merged_view.json; subsample_and_mass.json | Tamaño del efecto desconocido |
| Masa | La regla C26 expone al 4,9 % de las moléculas todo-positivas con centro −1,5 ppm y al 1,0 % con −0,4 | subsample_and_mass.json; kaggle_intel.md §3 | ≤ 1 molécula; supone la calibración de los ejemplos NP |
| De novo | 2,5 % donde la respuesta falta de verdad (4/160 en R10b); 1–3 de 22 NP no vistos; 14 % bajo 25 átomos pesados, 2,8 % a 30–40, 0,8 % a ≥ 40 | history.md §1; COV-4 | 58833337 pendiente |
| Tablero (24-nov) | 5.888 equipos; 400 empatados en 0,505 (puestos 178–577) contienen la línea de plata (puesto 294); bronce 0,504 (≈588); oro 0,517 (puesto 21); 64 equipos ≥ 0,509 | lb_20261124 (recontado) | El privado reordena. La base pública subió +0,014 en 4 días y el puesto 20 pasó de 0,508 a 0,519 (kaggle_intel.md §5) |

**Interpretación y estimaciones.**
- **Lo alcanzable.** Sumando los centrales de la cartera si todo pasa sus compuertas: MERGE 0,002 + MASS 0,0015 + S1 0,0013 + S2 0,001 + S3 0,0008 ≈ +0,0066 privado, sin garantía de independencia. Lo realista es +0,003 a +0,005 (V): varias compuertas fallarán o no habrá tiempo.
- **El oro** (≈0,517) pide +0,008 sobre 0,509, ≈4–5 aciertos de puesto 2 en el privado (0,008 × 275 / 0,5 = 4,4). Solo llega con familias en el test y varias fuentes acertando, con una base pública mejor o con una fusión. El objetivo realista es Δ privado > 0 sobre el bloque de clones que contenga la línea de plata.
- **Poder del tablero.** Una capa espera 0,5–1 acierto público, así que su par solo veta. Las sondas se diseñan para leer ≈0,004 por unidad con varias unidades.

**Correcciones verificadas a la ronda 1.**
1. «Cola del grupo débil ≈0,001»: el 0,001 residual está en unidades invertidas y subestima la cola por (26 − r)/r, ×12 si está en el puesto 2 (END-1; los tres jueces).
2. La compuerta offline de COV-1 ya se corrió (FAM-PROP): pasa en los ejemplos NP y no pasa la auditoría de R10b, así que queda aparcada según su protocolo. Falta medir la densidad de familias del test oculto.
3. El «no determinismo por orden de hash» de ACQ-MERGE es falso: F27 reescribe el desempate (`max(set(adducts))` → `max(adducts)`) y fija PYTHONHASHSEED=0. Lo comprobé en `F27_code.txt`.
4. La biblioteca de sospechosos de GNPS pesa 729 MB (el MGF) y 8,7 GB el registro completo, no 100–300 MB; es CC0 y sus campos por espectro no están documentados (F).
5. El ítem fusionado de inferencia está fuera de la distribución de entrenamiento: v4b fusiona pares con aductos mezclados, pero toma precursor y aducto de un espectro real (`traindata.py` L69–95, R). Refuerza ACQ-MERGE.
6. Quedan 7.144 bytes bajo el límite de 1 MiB del notebook (F).

## 3. Cartera priorizada

| Tramo | Id | Idea (origen) | Jueces R / F / V | Central privado | Resultado en | Coste |
|---|---|---|---|---|---|---|
| AHORA | A1 | Precio de la cola por grupo: truncado K=1 con baliza y control de equivalencia (END-1, COV-3, END-2) | END-1 y END-2 ahora ×3; COV-3 sig / ahora / ahora | 0; valor de decisión ≈ +0,0015 | Débil: 25-nov de madrugada. N: cuando tenga cliente | 3–5 h; 1–2 envíos sacrificados |
| AHORA | A2 | Contrato de entrada del test oculto: A/B de la vista fusionada, centro de masa y auditoría de los diez aductos (ACQ-MERGE, ACQ-MASS, T2 de la ronda 1) | MERGE ahora / sig / ahora; MASS ahora / sig / ahora | MERGE +0,002 (−0,002 a +0,010); MASS +0,001–0,002 | A/B en 1–2 días; MASS sin lectura propia | A/B 3–4 h + ≤2 USD; hook 4–6 h; MASS 1–2 h |
| AHORA | A3 | Familias dentro del test: censo en el tablero (COV-1, fase 0; la compuerta offline ya es FAM-PROP) | sig / ahora / ahora | 0; decide S1 | 25-nov por la noche | 0,5–1 d; 1 envío sacrificado |
| SIGUIENTE | S1 | Motor de ediciones con selector por fragmentos desplazados (COV-1 + DIS-1); si A3 lo abre | COV-1 sig / ahora / ahora; DIS-1 desp / sig / sig | +0,0013 (−0,001 a +0,006) | Variante débil ~27-nov; completo ~30-nov | 3–4 d |
| SIGUIENTE | S2 | GEN v2: dos codificadores, enrutado por tamaño, listas mixtas y GPU 1 solo si hace falta (COV-4, ACQ-SCOPE, ACQ-GPU1); si lo permiten 58833337 y A1 | COV-4 sig ×3; SCOPE desp / sig / sig; GPU1 desp / desp / sig | +0,001; negativa con cola somera | ~28-nov | 1–1,5 d; ≤2 USD; subir 289 MB |
| SIGUIENTE | S3 | Disparador «sospechosos de GNPS» del motor (COV-5); si existe S1 y pasa su censo | desp / sig / sig | +0,0008–0,001 | ~2-dic | 1–1,5 d + descarga de 729 MB |

### Cómo se decidió

- **Fusiones.** Se aplican las de los tres jueces:
  - un motor (COV-1, COV-5 y COV-2 como fuentes de padre, con DIS-1 como selector);
  - una familia de sondas (END-1 y COV-3, el mismo truncado);
  - un paquete GEN (COV-4, ACQ-SCOPE y ACQ-GPU1);
  - un arnés FPNet (ACQ-MERGE y ACQ-SPECW);
  - un protocolo de finales (END-3, END-4, END-5 y END-6).
- **COV-1** (R siguiente; F y V ahora). En AHORA va solo la fase 0, que el propio refutador pide como árbitro. FAM-PROP ya hizo la compuerta offline; el motor completo es S1.
- **COV-3** (R siguiente; F y V ahora). Entra en A1, pero se envía cuando exista una capa que insertaría en N. Razón: pasar una inserción del puesto 3 al 2 cambia el valor esperado en (p − q2)/6 por lista (ver A1), así que el precio de N decide sobre todo para fuentes de baja precisión (GEN en listas mixtas); los productos anclados ganan en el 2 si su precisión supera q2.
- **ACQ-MERGE** (R y V ahora; F siguiente, por el coste del parche). En AHORA solo el A/B offline, encargado a Codex; el hook se construye solo si pasa.
- **ACQ-MASS** (R y V ahora; F siguiente). Se prepara ya y viaja con el primer brazo constructivo: no se puede leer en el tablero.
- **COV-5** (R después; F y V siguiente). Queda en SIGUIENTE, condicionado a S1 y a su censo offline.
- **COV-2** (R y F después; V siguiente). Pasa a DESPUÉS.
- **END-3/4/5/6.** Medición y selección de finales, en el trabajo transversal y en §5. La cobertura de END-4 añade poco a «política robusta dos veces» (0,94 / +0,0019 frente a 0,94 / +0,0017 en sim_pairs.log): se decide el 12–13-dic.

### DESPUÉS (con ingeniería y cupo libres, en principio tras el 5-dic)

- **COV-2, glucósidos desde el ion Y0,** como plugin de S1. De sus 21 cadenas completas, 13 son monoglucósidos que la VT ya puede proponer y 18 tienen ambas polaridades; lo propio son 8 disacáridos con conjuntos de 16–55. La compuerta compara la estructura de la aglicona (InChIKey14), no su fórmula.
- **DIS-1 como capa propia:** permutar hermanos posicionales de la VT, solo tras pasar su banco. Cualquier uso en el puesto 1, solo a través de DIS-3.
- **DIS-2, reglas químicas NP completas:** 6–8 reglas, cada una con su banco, invisibles en el tablero. Sus utilidades ya van en S1: el detector de Y0 y la regla OH/COOH de las pérdidas de agua (razón de razones de verosimilitud ≈8,7; census_waterloss.json).
- **DIS-3, cubo de baja confianza con metano en el puesto 1:** solo cuando alguna regla de puesto 1 pase su compuerta offline. Hoy ninguna lo ha hecho.
- **ACQ-CERAMP + DIS-4(a):** una sola prueba offline de overlay de biblioteca con energías emparejadas y consenso entre espectros (ejemplos NP contra referencias de otras bibliotecas del train; ~1 día de CPU).
- **Consenso de fórmula y aducto entre espectros** (faltante según los jueces): fija la fórmula que usan GEN y S1, que es errónea en el 20–24 % de las listas sin respuesta. El oráculo de fórmula vale ≈ +0,018 en escala LB (headroom.md §6).
- **Consenso con MS-GPT** (adaptador NPLIB1 del dataset público de flyfish666) como compuerta de precisión de GEN: offline, solo si GEN sigue vivo.
- **Sonda «solo pool»:** solo para reabrir la recuperación de PubChem.
- **APRIOR+ y cola MIST en una sola lectura:** con cupo libre tras el 6-dic, y nunca en el prudente.
- **Atlas ICEBERG:** prueba de 3 fórmulas, solo si Arturo abre la cuenta. Precedentes: FM-TAIL −0,003, ISDB −0,009.
- **Bloque profundo en los puestos 11–15** (END-3): solo con una fuente cuya precisión por candidata en listas sin respuesta supere la tasa por puesto de la base ahí (~0,1–0,3 %). Las estructuras extra de GEN (~0,04 %) no llegan.

### DESCARTADAS

- **COV-6, PubChem sin documentación en el grupo débil** (los tres descartan): familia ya fallida (R59B −0,0073, R19, brazo público −0,035, Bull 0,295→0,288); usa los mismos FPNet; la clase 3 no está en PubChem; cuesta +20–40 min.
- **COV-7, base de 67 M de estructuras** (los tres descartan): es el mismo mecanismo que la VT en el grupo débil (0,000); su 37 % de regeneración es de NP conocidos (la trampa del 12,2 % frente al 2,5 %); exige subir 2–3 GB.
- **DIS-5, ISDB/CFM-ID en los puestos 6–8 del grupo débil** (R y V descartan): ISDB-NP público −0,009 y FM-TAIL −0,003; es invisible en el tablero; 1,66 GB de descarga por ~+0,0005.
- **DIS-4(b), MS2DeepScore 2.0 entre polaridades:** no documenta con qué datos se entrenó (riesgo NIST), para unas 19 moléculas privadas solo negativas.
- **ACQ-SPECW como capa propia:** su premisa no se sostiene (espectros poco informativos: 7,9 % en los ejemplos NP frente a 8,0 % en el visible; census3.json). Sobrevive como brazo gratis del A/B de A2.
- **ACQ-GPU1, parte C (GLACIER en cuda:1):** exige editar F41, una celda fijada por sha.
- **De la ronda 1 siguen descartados:** reordenadores propios, votantes de líder y priors de cola (0 de 7); las 141.899 estructuras de la ExtLib como nivel EXTRA; la opción NB de la VT; un generador en modo negativo.

### Trabajo transversal (no son apuestas: lo necesita todo lo anterior)

- **T1. Lecturas preinscritas (END-5).** Antes de cada envío, tabla predictiva y disparos esperados; después, conteo de aciertos y posterior.
  - Para esta noche (GEN v1 en el puesto 2, disparando en el 25 % de las listas débiles, h = 2,5 %; sin ruido de reejecución), con cola libre / forma R10b / somera: P(lectura > 0) = 0,16 / 0,15 / 0,13 y P(lectura < 0) = 0,05 / 0,39 / 0,63 (sim_endgame.log).
  - Una lectura de 0,509 no significa que GEN falle. Una ≤ 0,507 habla sobre todo de la cola (razón de verosimilitud ~7–12 contra «libre»).
  - Anotar también la duración del envío a COMPLETE: será la primera medida del tiempo oculto con GEN.
- **T2. Réplica hoy (END-6).** Reenviar la versión de 58833337 con un cupo que caduca a las 19:00. Mide el ruido y si la reejecución es determinista: F27 fija semillas y PYTHONHASHSEED, pero las etapas con presupuesto de reloj pueden variar. Necesita candado propio. Las réplicas de los candidatos a final van el 8–11-dic.
- **T3. Infraestructura.**
  - Un único dataset privado de código con un único cargador sha256.
  - En build.py: una celda temprana (para el hook de MERGE), un reemplazo de líneas de celdas base con guardia sha256 (para MASS) y la bandera fail-loud para builds de experimento.
  - Por celda: guardia de tiempo y restauración. Un planificador con prioridades para nuestras celdas.
  - Un validador de líderes y de listas tocadas.
- **T4. Cumplimiento y dependencias, esta semana.**
  - Copias privadas con versiones de los datasets públicos que monta la 0,509. Los enormes (nivel PubChem, huellas de 69 GB) no se pueden resubir a 0,27 MB/s: solo se copian del lado del servidor con salidas de notebook de ≤ 20 GB cada una, o se acepta depender del dataset público.
  - Las recetas de M050 y M dentro de su dataset.
  - La licencia del checkpoint de FRIGID (Zenodo 23543494).
  - La variante con filtro NIST.
  - Las versiones en BUILD.json.
  - La procedencia de los componentes de la 0,509, un riesgo que señaló el anfitrión y sin verificar (history.md §4).
- **T5. Portabilidad.** Celdas que solo lean intermedios estándar. Un porte en seco a una segunda base (por ejemplo ozertuu V63, 0,509) para medir su coste. Verificar a diario los puntajes reales de la pestaña Code: los títulos «0.51x» no lo son.
- **T6. Censo diario del tablero** (END-3, solo lectura): tamaño de los bloques, líneas de medalla y notebook más clonado.

## 4. Fichas

### A1. Precio de la cola por grupo (END-1 + COV-3, con END-2)

**Señal.** El valor de las respuestas en los puestos 2–25 dentro de un grupo de listas, medido en el propio test oculto.
- Las listas de esta familia tienen 25 entradas: 1.311 de 1.312 en R10b y 12 de 12 en nuestro smoke de la 0,509.
- Con listas llenas, la inversión del autor (0,127→0,006) es compatible con cualquier T_w de 0,0003 a 0,021 (sim_endgame.log).
- R10b: 29 % de respuestas en la cola del grupo débil y 31,8 % en las listas con ambas polaridades (headroom.md §2).

**Mecanismo y enganche.** Una celda final de ~1,5 KB (cabe en línea) que reutiliza `_gen_stratum` de GEN y trunca a K=1 solo las listas del grupo; el puesto 1 no cambia nunca. En el commit v2, `_gen_stratum` reprodujo exactamente las 270 listas complementarias de las 130 de la VT.
- **Base.** Se monta sobre la versión de 58833337. GEN solo toca el grupo débil y el truncado borra también sus inserciones, así que T_w = 0,509 − S_K. Si 58833337 falla o lee ≤ 0,507, se monta sobre la 0,509 sin GEN.
- **Sonda N.** El mismo código con N = biblioteca < 0,825, ExtLib sin cambio y al menos un espectro negativo. Va en otro envío, nunca junto a otra sonda o capa.
- **Baliza fail-loud (END-2).** En los builds de experimento, si la celda falla, faltan intermedios o el grupo sale de [10 %, 80 %] de las listas, escribe metano en todas las moléculas: una lectura ≈0,000 es inconfundible. Los finales siguen siendo fail-safe.
- **Control de equivalencia (END-2).** Comparar la salida de la versión del autor que puntuó 0,509 con nuestro commit en las 12 moléculas procesadas, y registrar en BUILD.json las versiones de imagen, torch, RDKit y datasets. Es evidencia débil (moléculas fáciles), pero barata.

**Primer experimento** (CPU, ~1 h, 0 USD). Reproducir el estrato y el truncado sobre `kaggle_out/v_gen_t07_0509_v2` y sobre las listas finales de R10b.
- **Compuerta:**
  - el grupo es idéntico al de GEN (270/400 visibles; 621/1.312 en R10b);
  - el puesto 1 queda igual en el 100 % de las listas y solo cambian listas del grupo;
  - la baliza produce un CSV todo metano ante una excepción inyectada, un archivo ausente o un conteo fuera de rango;
  - una corrida normal es byte a byte idéntica a la versión fail-safe.

**Lectura preinscrita, grupo débil:**

| T_w = 0,509 − S_K | Qué hacer |
|---|---|
| ≤ 0,002 | El puesto 2 es casi libre: puede usarlo cualquier fuente con precisión por lista insertada p_s > ~1 % |
| 0,002–0,008 | Puesto 2 solo si p_s supera el p2 estimado (≈1–4,5 %); el resto al 3. Considerar un «noqueo» del puesto 2 (metano en el 2: −0,004 por cada respuesta allí) |
| ≥ 0,008 | Nada de baja precisión en el puesto 2 del grupo débil: GEN al 3 y sin bajar τ |

- **Regla general** (álgebra mía, coincide con «ordenar por precisión» de END-1): pasar una inserción del puesto 3 al 2 cambia el valor esperado en (p_s − q2)/6 por lista, donde q2 = P(respuesta de la base en el puesto 2). Los productos anclados (precisión ≳ 0,2) ganan en el 2 casi con cualquier cola; las fuentes de baja precisión (GEN, ~1,5–5 %) dependen de esta lectura.
- **Lectura N:**
  - Δ ≥ −0,003: N barato. El coste del puesto 2 es ≤ 0,001, porque es ≤ cola/3.
  - Δ ≤ −0,008: N caro; usar el puesto 3.
  - Entre medias: puesto 3, salvo fuentes con p_s > q2(N).

**Tablero.**
- **Resolución:** ±0,002 de ruido, más el ruido de Poisson de ~44 listas débiles públicas. Separa bien una cola somera (≈0,02) de una libre (≈0), y peor la forma R10b. Hay que tratarla como verosimilitud (T1), no como veredicto.
- **Sonda N:** sale cuando haya una capa viva que insertaría en N (S1, o S2 en listas mixtas), previsiblemente el 27–28-nov.

**Ganancia.**
- Directa: 0. La sonda lee entre −0,000 y −0,033.
- Valor de decisión: ≈ +0,0015 privado frente a un default de puesto 2 (rango 0 a +0,0045), y ≈ +0,0003 frente a un default de puesto 3 (END-1; V).
- Sonda N: ≈ +0,001 (V), solo si tiene cliente.

**Riesgos.**
- Un grupo mal reconstruido da una lectura falsa. Lo mitigan el código de GEN, la compuerta offline y la baliza.
- Un fallo silencioso leería «cola libre», el error más caro: ≈ −0,0045 privado si la cola es somera.
- El autor midió sobre la 0,500, y NPX/E180X reordenan las listas débiles después: su número puede no trasladarse.
- Nunca es un final.

**Aprobación.**
- kernel-push hoy (≈0,72 h de GPU).
- 1 envío sacrificado tras las 19:00 (cupo del 25-nov) y otro para N más adelante.
- La bandera fail-loud en build.py.
- La descarga de la salida del autor (solo lectura; pocos MB según END-2, a confirmar).

### A2. Contrato de entrada del test oculto (ACQ-MERGE + ACQ-MASS + auditoría de aductos)

**Señal (hechos).**
- **Vista fusionada.** Cada llamada FPNet (Engine 1, canal PubChem, VT) arma un ítem por polaridad con la mediana de todos los precursores y el aducto más frecuente.
  - Con aductos mezclados, el precursor queda a ~11 Da (mediana) de su etiqueta y corrompe cada token de pérdida neutra (`fpnet.py`: nl = prec − mz). En las mezclas con pérdida de agua cae además la región del propio precursor.
  - Ese ítem es la mitad de z_avg, de el_pred y de xall en Engine 1, y la mitad de f·z en el canal PubChem y en la VT.
  - Prevalencia: 53/250 ejemplos NP (21,2 %), y 17,6 % [15,2–20,0] submuestreando a la distribución de espectros del test oculto; 1,0 % en el visible y 1,2 % en enveda-180.
- **Masa.** La corrección del electrón se aplicó solo al test oculto (D/746954, D/748882), y la 0,509 centra en −1,5 ppm, medido sobre train sin corregir. En la simulación tipo oculto:
  - la regla de puesto 1 (C26) expone al 4,9 % de las moléculas todo-positivas con −1,5 y al 1,0 % con −0,4;
  - la fórmula verdadera cae en la zona de penalización de C23 en el 10,8 % frente al 6,4 %.
- **Aductos.**
  - La celda ExtLib usa [M+HCOO]- y no maneja Cl ni pérdidas de agua (efecto esperado ≈0).
  - La tabla de C23 no tiene pérdidas de agua.
  - El kit da token 0 al formiato y a las pérdidas de agua (11,7 % de los espectros NP).
  - El resto de las ventanas está sin auditar.

**Mecanismo y enganche.**
- **MERGE.** Un cargador de 2 KB fijado por sha256 instala, antes de C16, un hook (sitecustomize o .pth; los subprocesos lo heredan porque `run_stage` copia `os.environ`).
  - El hook parchea solo las líneas de la vista fusionada en engine.py, v1engine.py, el CORE.py del canal PubChem y vt_core.py, tras verificar el sha256 de cada original. Si alguno no coincide, no toca nada.
  - Las moléculas sin mezcla deben salir byte a byte idénticas.
  - build.py hoy solo añade celdas al final, así que necesita una celda temprana (el parche F27 es el precedente).
- **MASS.** MASS_CENTER (c09 L43) solo lo usan C23 y C26.
  - Sustituirlo por un centro por polaridad estimado en la propia corrida con anclas confiadas (biblioteca o ExtLib ≥ 0,9), con −0,4 de respaldo.
  - Opcional: añadir [M−H2O+H]+, [M−2H2O+H]+ y [M−H2O−H]− a la tabla _ADD de C23.
  - Necesita un reemplazo con guardia sha256 en build.py: 1–2 h, y +0,5 d el centro en corrida.

**Primer experimento.**
- **MERGE: A/B solo de FPNet, sin pipeline.**
  - Panel (a): moléculas de R10b con ítem inconsistente (externas, fuera de train; contarlas primero).
  - Panel (b), más grande: moléculas de train que quedaron fuera del fold 0 del FPNet fold-safe, puntuadas solo con fold0 (si `fold_safe_fpnet_meta` trae el mapa de folds).
  - Brazos: el actual; solo el aducto mayoritario; un ítem por aducto; sin ítem fusionado; estilo entrenamiento (todos los picos, con precursor y aducto de un espectro real); y ponderación por información (ACQ-SPECW, gratis).
  - Métricas: MRR y top-1 de la verdad con un z_avg al estilo de Engine, y error de el_pred frente a la fórmula verdadera.
  - **Compuerta:** ΔMRR con IC95 > 0 en las moléculas afectadas de ambos paneles, y Δtop-1 ≥ 0.
  - Coste: 3–4 h de arnés y < 1 h de cómputo. Los pesos de terceros solo se cargan en un pod: RunPod con el entorno de Codex (1–2 USD) o un kernel CPU de Kaggle.
  - Solo si pasa: el hook y su validación (4–6 h). Opcional: A/B del pipeline completo en R10b con la reproducción de Codex (~9–15 USD, ~4 h en una L40S).
- **MASS:** prueba unitaria de 1 h. Solo debe cambiar MASS_CENTER, y C26 no se mueve en el smoke, cuyas 12 moléculas tienen biblioteca 1,0.
- **Auditoría de los diez aductos** (CPU, horas).
  - En los ejemplos NP, etapa por etapa: ventanas de Engine 1 y 2, canal PubChem, VT, tabla _ADD de C23, masa neutra de la ExtLib y tokens del kit.
  - Pregunta: ¿caen la masa neutra y la fórmula verdaderas dentro de cada ventana para formiato, Cl, NH4, K y pérdidas de agua, sobre todo en moléculas que solo tienen formiato o pérdida de agua?
  - Una ventana rota excluye la respuesta por construcción: si aparece, su arreglo pasa delante de todo.

**Tablero.**
- **MERGE:** un par (pila + MERGE frente a pila) que solo detecta daños gruesos, porque el efecto esperado es ≈0,4 líderes públicos. Se adopta si pasan las compuertas offline y Δ ≥ −0,004. Va solo en el final audaz; el prudente queda sin parche.
- **MASS:** sin par propio (vale ≤ 1 molécula, y el visible es train sin corregir). Viaja con el primer brazo constructivo, nunca con una sonda.

**Ganancia.**
- **MERGE.** Moléculas privadas afectadas ≈ 275 × (0,7 × 17,6 % + 0,3 × 1 %) ≈ 35.
  - ΔRR por molécula de 0 / +0,03 / +0,08 (FPNet robusto / moderado / fuerte) → +0,000 / +0,004 / +0,010.
  - Central ≈ +0,002 (V), con P(Δ < 0) ≈ 0,35.
- **MASS.** 113–190 moléculas todo-positivas privadas × 3,9 puntos menos de exposición ≈ 4–7 salen de la zona de la regla.
  - Por moléculas que salen: × 0,46 (líder correcto) × 0,85 (biblioteca < 0,9) × 0,2–0,4 (rival a ≤ 3 ppm) ≈ 0,35–1,2 líderes correctos conservados, a 0,5 RR cada uno → +0,0006 a +0,002.
  - Con ≈ +0,0005 más en C23: +0,001 a +0,002 (rango 0 a +0,004).
- **Auditoría:** 0 salvo hallazgo; un hallazgo sería el arreglo más barato de la cartera.

**Riesgos.**
- MERGE mueve líderes, la familia que ya perdió tres veces, y parchear código fijado es delicado.
- La mezcla de aductos del test oculto se infiere de los ejemplos NP; si el oculto fuera como el visible, el efecto sería ≈0.
- MASS supone que el test oculto tiene la calibración de los ejemplos NP (mismo laboratorio, otras corridas). El centro estimado en la corrida lo mitiga.

**Aprobación.**
- RunPod ≤ 2 USD (o un kernel CPU), con los pesos de v3/v4b y del FPNet fold-safe en el pod; encargo a Codex.
- Después, para MERGE: dataset privado de código, kernel-push y 1 envío.
- Incluir MASS en un envío.

### A3. Familias dentro del test: censo (COV-1, fase 0)

**Señal.** Si la molécula B del test se parece espectralmente a la A (coseno modificado ≥ 0,7, ≥ 6 picos) y sus masas neutras difieren en una edición NP exacta (≤ 5 ppm), B suele ser A más esa edición. Ninguna etapa pública genera candidatas a partir de aristas entre moléculas del test: N-1c solo reordena, y la VT deriva del pool y solo en el grupo fuerte.

**Lo ya medido (FAM-PROP, hoy, con protocolo previo).**
- **Ejemplos NP, padres realistas** (biblioteca de train a coseno ≥ 0,80): 204 padres identificados, 188 correctos (92 %). 27 disparos, 17 aciertos (63 %) y 10 aciertos en conjuntos ≤ 4: pasa.
- **Auditoría en R10b:** 19 disparos, 1,45 por cada 100 listas frente al límite de 1: no pasa, y queda aparcada según su protocolo.
- **Análisis no preinscritos:** 3 de esos 19 disparos caen en el grupo débil, y su coste sería −0,0005 en R10b.
- **Polaridad de los 30 aciertos oráculo:** 10 todo-positivos, 18 con ambas, 2 solo negativos (prop_hits.json).

**Mecanismo de la sonda.** Portar la lógica de FAM-PROP (`run.py`, 15 KB) a una celda que corre tras C49 y GEN, cargada del dataset privado.
- **Espectros:** fusionados por molécula y polaridad, con los diez aductos; reutiliza `build_spectra`, `modified_cosine` y `edge_deltas` de C28.
- **Padres confiados:** ExtLib en el puesto 1 a ≥ 0,80, una inserción de la VT en el puesto 1, o una coincidencia de biblioteca de la base ≥ 0,90 (el umbral que la base ya usa para proteger listas). No basta library_max ≥ 0,85: en R10b ese estrato acierta el líder el 7,4 %.
- **Disparo:** una arista válida con un conjunto de productos no vacío.
- **Modo censo:** en cada lista padre con un disparo hacia un hijo no confiado (débil o N), metano al puesto 1 y el líder al 2. El mismo código, en otro modo, es el de S1 (productos al hijo).
- **Baliza fail-loud** y base: la versión de 58833337 (los padres son listas fuertes y GEN solo toca las débiles).

**Primer experimento.** La parte offline ya está (FAM-PROP). Faltan:
- la celda (0,5–1 d);
- su réplica en las 12 filas visibles y en R10b, contando disparos por grupo;
- el protocolo de la variante de inserción, escrito antes de leer el censo (FAM-PROP §4).

**Lectura preinscrita.** Cada padre público correcto con disparo resta ≈0,0039 (0,5/≈127). Estimaciones mías de lo esperado:
- **Sin familias:** el ritmo de R10b (1,45 por 100 listas, con 1.312 moléculas) escalado a ~400 moléculas, porque los compañeros casuales crecen con n, da ~0,44 por 100 → ~0,6 padres públicos → Δ ≈ −0,002.
- **Con familias como las de los ejemplos NP:** 27/250 × (16 % / 82 % de padres identificables) ≈ 2,1 por 100 → ~2,7 padres × 0,92 → Δ ≈ −0,010.

| Δ del censo | Qué hacer |
|---|---|
| ≤ −0,008 | Construir S1 completo, incluida la rama N |
| −0,008 a −0,004 | Solo la variante del grupo débil, con su protocolo nuevo |
| > −0,004 | Archivar el disparador interno; el motor sigue solo para S3, si su censo pasa |

**Ganancia.** Directa: 0. Decide 3–4 días de ingeniería (S1 y su selector). Si hay familias, S1 vale ≈ +0,0013 central (V).

**Riesgos.**
- Los pares casuales entre quimiotipos NP (flavonoides, terpenoides) inflan el censo.
- En los ejemplos NP, ~8 % de los padres están equivocados.
- Una puerta demasiado estricta puede leer 0 aunque haya familias.
- El ruido de ±0,002 es grande frente a una separación de ~0,008.
- Nunca es un final.

**Aprobación.** Protocolo nuevo, dataset privado de código, kernel-push y 1 envío sacrificado.

### S1. Motor de ediciones con selector por fragmentos desplazados (COV-1 + DIS-1)

**Señal.**
- Productos de una edición del líder confiado de un vecino del test (A3); como plugins, también padres de S3 y de COV-2.
- La posición la elige el selector por fragmentos desplazados (DIS-1): qué fragmentos de referencia del padre aparecen desplazados por la edición en la consulta. No requiere entrenamiento, así que no hay trampa de memoria.

**Mecanismo y enganche.** Celda tras C49 y GEN, desde el dataset privado. Reutiliza `edge_deltas` y `edit_plausible` de C28 y la celda de A3.
- **Ediciones:** SMARTS de RDKit con ±O, ±CH2, ±CH2O, ±C2H2O, ±hexosa, ±desoxihexosa, ±pentosa, ±glucurónido y ±H2; dos pasos, solo si el banco lo justifica.
- **Filtros:** productos con la fórmula de B; las claves que ya están en la lista se promueven si están por debajo del puesto 2.
- **Orden:** z(consenso del kit v1+v80 de C49) + z(fragmentos desplazados).
- **Escritor único:**
  - grupo débil: el mejor producto al 2 y hasta 3 más en los puestos 3–5;
  - N: al 2 si su precisión supera el q2 medido de N, si no al 3;
  - listas fuertes por biblioteca: al 3.
- El líder no se mueve nunca. De DIS-2 entran el detector de Y0 y la regla OH/COOH de las pérdidas de agua, como desempate.

**Primer experimento: banco del selector** (CPU, 0 USD, 1–1,5 días).
- **Datos:** 12.922 pares LOTUS de una edición y mismo andamio en train, con 124 hijos timsTOF de los ejemplos NP. Consulta: espectros del hijo. Referencia: espectros del padre de otra biblioteca (entre instrumentos). Se enumeran todas las variantes posicionales.
- **Compuerta preinscrita**, en ≥ 1.000 conjuntos:
  - top-1 ≥ 1,5× el azar en total;
  - ≥ 55 % cuando la regla dispara, y disparo en ≥ 30 % de los conjuntos;
  - el subconjunto timsTOF debe llegar al azar + 15 puntos.
  - Si no pasa, el orden se hace por el kit o al azar.
- **Además:** replicar el motor en las 12 filas visibles y en R10b, con ≤ 1 disparo por cada 100 listas en el grupo débil.

**Tablero.** Un envío emparejado sobre la pila vigente, con los disparos preinscritos a partir del censo de A3. Se espera ~0,5–1 acierto público, así que es un veto: con Δ ≤ −0,004, la capa sale.

**Ganancia** (V).
- Cuenta: 115 ausentes privadas × 8–12 % con un padre de una edición en el test × ~0,30 de padre confiado y correcto × 0,85 de cobertura de ediciones ≈ 2,3–3,6 hijos.
- A E[RR] 0,31 da +0,0026 a +0,004 si hay familias (P ≈ 0,45), y ≈ −0,0002 si no las hay.
- Central ≈ +0,0013 (rango −0,001 a +0,006). El reescalado de FAM-PROP da +0,002 a +0,004 si hay familias.

**Riesgos.**
- Pares casuales y padres equivocados.
- La elección posicional: MIST eligió bien una sola vez en R10b.
- El coste del puesto 3 en listas fuertes.
- El coste honesto es de 3–4 días (F), no las 6–10 h de la idea.

**Aprobación.** kernel-push y 1 envío; RunPod ≤ 1 USD si se compara con el kit o el FPNet (torch no está en local).

### S2. GEN v2 (COV-4 + ACQ-SCOPE + ACQ-GPU1)

**Señal.** Un condicionamiento de FRIGID mejor y más diverso, justo donde ninguna fuente pública actúa.
- En el banco E (timsTOF de enveda-180), M acierta 52/400 frente a 27/400 de M050, con precisión del 35 % frente al 23 % a τ 0,7.
- La unión de ambos llega a 60, pero elegir uno solo por similitud máxima se queda en 48: la ganancia exige dos huecos.

**Mecanismo y enganche.** Las mismas `gen_cell.py` y `gen_worker.py`, que ya tienen los interruptores samples, promote, max_heavy, stratum y deadline.
- **Dos codificadores:** M050 y M, con 32 muestras cada uno. La estructura de mayor τ va al puesto que fije A1 (el 2 si T_w ≤ 0,002; si no, el 3); la mejor del otro codificador, si es distinta y tiene τ ≥ 0,7, al hueco siguiente.
- **Enrutado por tamaño:** saltar los líderes de más de 30 átomos pesados (2,8 % de aciertos a 30–40 y 0,8 % a ≥ 40) y gastar ese tiempo en 64 muestras para los de ≤ 25 átomos (+8 %).
- **Insertar o promover:** +0,0014 en listas reales de R10b.
- **τ 0,6:** solo si T_w ≤ 0,002.
- **Listas mixtas que la VT no toca (ACQ-SCOPE):** solo si la sonda N dice «barato».
- **Carril en la GPU 1 (ACQ-GPU1):** solo si lo nuestro en serie pasa de ~1,5 h.
- **Opcional:** el MIST de NPLIB1/canopus, solo si sube ≥ 0,02 el Tanimoto en NP que no estén en MassSpecGym ni en NPLIB1, y tras verificar su procedencia.

**Primer experimento** (tras leer 58833337 y A1; CPU, 0 USD, ~2 h). Réplica de la regla de dos huecos sobre las salidas en caché.
- E tiene salidas de ambos codificadores; R10b solo de M050, así que el coste en listas reales con M pide muestreo en RunPod (1–2 USD).
- **Compuerta:**
  - ≥ 1,3× los aciertos de v1 en E;
  - coste en las listas reales del grupo ≥ −0,001;
  - M no pierde aciertos en los 22 NP no vistos ni en los ejemplos NP fuera de MassSpecGym (sus huellas NP son peores: 0,455 frente a 0,534).

**Regla tras 58833337:**

| 58833337 | Qué hacer |
|---|---|
| ≥ 0,511 | GEN v1 se queda y v2 es elegible; τ 0,6 y segundo hueco en el 2 solo si A1 da T_w ≤ 0,002 |
| 0,508–0,510 | No informa: es la lectura más probable con cualquier cola. v1 se queda y A1 fija su puesto |
| ≤ 0,507 | Evidencia de cola somera o de un fallo: mirar la duración. El siguiente build pone GEN en el 3 y no baja τ |
| Error | Ver el motivo con `submit_once.py --api`; las sondas se montan sobre la 0,509 sin GEN |

**Tablero.** Un envío que sustituye v1 por v2, leído contra 58833337. Resuelve 0–2 aciertos, así que es un veto: con Δ ≤ −0,004, volver a v1.

**Ganancia.**
- v1 en el puesto 2 vale +0,0007 / +0,0003 / −0,0011 privado con cola libre / forma R10b / somera (sim_endgame.log).
- v2 añade ≈ +0,0005 a +0,0015, y es negativa con cola somera. Central ≈ +0,001 (V); el ideador da +0,002 (0 a +0,006).

**Riesgos.**
- E es química sintética, el mismo tipo de banco que engañó con HR.
- Donde la respuesta falta de verdad, acierta el 2,5 %.
- RAM: cargar en paralelo el `DLM.ckpt` de 2,68 GB por worker.
- FRIGID en la GPU 1 ya es público (heliosli 0,508).
- Si se usa el MIST NPLIB1 opcional, hay que verificar antes su procedencia.

**Aprobación.** Subir M (289 MB, ~20 min) a un dataset privado propio con su receta; RunPod ≤ 2 USD; kernel-push; 1 envío.

### S3. Disparador «sospechosos de GNPS» (COV-5)

**Señal.** 87.916 espectros experimentales de desconocidos anotados como «conocido + Δm» (Bittremieux 2023). La ExtLib no tiene ni una fila de ellos (literature.md §9). Es la única fuente pública de espectros del régimen de clase 3, y cada emparejamiento aporta padre más edición.

**Mecanismo.**
- Un dataset privado con los picos top-k en float16 (~20–150 MB), sin los campos de fórmula de BUDDY, que entrena con NIST20.
- Búsqueda tras C49: misma polaridad, precursor a ±10 ppm, coseno ≥ 0,7 con ≥ 6 picos.
- Cada Δm se traduce a una edición de S1, que enumera, ordena y escribe: un solo camino de código, con otra fuente de padre.

**Primer experimento** (con la descarga aprobada).
- Comprobar si el MGF trae padre y Δm por espectro. Si no, hacen falta los metadatos del data.zip, de 7,9 GB.
- Censo offline (CPU, 0 USD, ~1 día) sobre los 250 ejemplos NP y las 1.312 consultas de R10b.
- **Compuerta:** ≥ 3 % de ejemplos NP emparejados, con ≥ 40 % de acierto en la enumeración, y ≤ 2 % de disparos falsos en R10b.

**Tablero.** Un incremento emparejado sobre la pila. Si S1 y S3 pasan a la vez, pueden leerse juntos (sus evidencias son disjuntas), informando el Δ conjunto.

**Ganancia.**
- Supuesto: 3–8 % de ~100 ausentes privadas de clase 3 emparejan → 1,5–3,9 moléculas con padre y edición correctos → 0,4–1,0 RR → +0,0015 a +0,0035.
- Con P(tasa ≥ 3 %) ≈ 0,4, central ≈ +0,0008 (V); el refutador da ≈ +0,001.

**Riesgos.**
- La tasa de emparejamiento de timsTOF contra Orbitrap/QTOF es desconocida.
- 852 de los 1.350 desplazamientos frecuentes no tienen explicación.
- La posición del cambio queda en manos del selector de S1.

**Aprobación.** Descarga de GNPS-SUSPECTLIST.mgf (Zenodo 8282733, 729 MB; CC0, código BSD-3); dataset privado; kernel-push; 1 envío.

## 5. Calendario (hora de Perú)

**Ritmo.**
- **Envíos.** Hay 5 por día UTC, y el cupo se reinicia a las 19:00. Cada lectura tarda ~6,2–7 h: la 0,509 sola ≈6 h, y con nuestras celdas la estimación es 6,2–6,8 h.
- **Dos tandas por día.** Kernel-push de noche, envío por la mañana (08:00–10:00, se lee por la tarde); y envío después de las 19:00 (se lee de madrugada).
- **Commits.** Esperan 0–4 h en cola y tardan ~45 min; hay un tope de 2 sesiones por lotes.
- **GPU de Kaggle.** Quedan 14,84 h hasta el 27-nov a las 19:00, a ~0,72 h por commit (el doble si las 2 T4 cuentan doble; sin verificar).
- **Capacidad.** AHORA ≈ 2–2,5 días-ingeniero, SIGUIENTE ≈ 6–8, DESPUÉS ≥ 10 (F). Previstos ≈ 22–35 envíos útiles de los ≈ 100 posibles (estimación: 2–3 lecturas por día). El cuello de botella es la ingeniería y las aprobaciones, no el cupo.

| Fecha | Trabajo | Envíos | Se decide |
|---|---|---|---|
| Hoy, 24-nov | 15:10–15:50 (estimación): lectura de 58833337 con la tabla de T1. Código de A1 (débil) y de la baliza; protocolo y código de A3. Hacia las 17:30–18:30: kernel-push de A1 y, después, la réplica T2 con un cupo que caduca a las 19:00. Tras las 19:00: enviar A1 en cuanto termine su commit | 1 (A1 cuenta para el 25) | Regla de GEN (tabla de S2) |
| 25-nov | Madrugada: lecturas de la réplica y de A1. Mañana: kernel-push y envío de A3. Codex: A/B de MERGE. Auditoría de aductos; build.py (celda temprana, reemplazo con guardia, fail-loud); MASS listo; arranca T4. Noche: lectura de A3 | 2 | Puesto de inserción en el grupo débil; GEN al 2 o al 3 |
| 26-nov | Si A3 abre el motor: celda de inserción débil y banco del selector. Réplica offline de GEN v2 y, si sigue viva, muestreo de M en RunPod y subida de M. Si A1 cambia el puesto de GEN: brazo «GEN al 3 + MASS»; si no, MASS espera a S1 | 1–2 | S1 sí o no; S2 sí o no |
| 27-nov | A/B de MERGE: hook y smoke solo si pasa. S1, variante débil: commit y envío. Sonda N si ya tiene cliente. A las 19:00 se renuevan las 30 h de GPU | 2–3 | Política de N |
| 28-nov a 2-dic | S2; MERGE en el linaje audaz; S1 completo con su selector; censo y disparador S3; porte a una base pública mejor si su puntaje está verificado | 8–10 | Conservar o retirar cada capa |
| 3–5-dic | Pila completa en los dos linajes; comprobación de la pila; decisión sobre la fusión de equipos | 3–6 | Pila candidata para cada final |
| 6–10-dic | DESPUÉS con capacidad libre; réplicas de los candidatos a final (8–11-dic); segundo porte si la base se movió. El 7-dic vence el plazo de reglas y fusión | 4–8 | — |
| 11–12-dic | Código congelado; últimos envíos nuevos el 12 | 1–3 | — |
| 13–14-dic | Selección el 13 con el decodificador; el 14 queda de reserva (confirmar la hora de cierre en Kaggle) | 0 | Finales |

### Los dos finales

**Prudente: maximizar P(Δ privado > 0) frente al bloque de clones, sin mover nunca un líder.**
- **Base:** la pública cuyo bloque contenga la línea de plata el 12-dic según el censo diario. Normalmente coincide con la mejor base pública verificada (regla de Arturo); si difieren, se decide con él.
- **Capas:** solo inserciones con lectura emparejada ≥ 0 (tolerancia −0,001 en la comprobación de no daño), en los puestos que fijen las sondas: GEN en el puesto que diga A1, y S1/S3 anclados. MASS solo en C23 (puestos 2–25). Sin MERGE.
- **Compuerta:** P(Δ privado > 0) ≥ 0,7 y P(Δ < 0) ≤ 0,15, simulados con los posteriores (END-3); su corrida replicada una vez y por debajo de ~7,5 h.
- **Provisional desde esta noche:** 58833337 si lee ≥ 0,508. Si A1 da cola somera, pasa a ser la versión con GEN en el puesto 3.

**Audaz: más esperanza y un modo de fallo distinto.**
- **Contenido:** el prudente + MERGE (si pasó el A/B y su par lee ≥ −0,004) + MASS completo (C26 incluida) + GEN v2 + políticas de puesto 2 donde el precio quede incierto (la cobertura de END-4).
- **Requisitos:** lecturas encadenadas ≥ 0 (≥ −0,004 para MERGE) y pila completa ≥ prudente − 0,002. Si queda ≤ prudente − 0,004, el audaz pasa a ser la mejor pila intermedia.
- **Elección:** la pareja se elige el 13-dic por P(máx > 0) y, después, por E[máx], con el decodificador. Casi todo el beneficio viene de tener una política robusta de puesto 3 en al menos un final (sim_pairs.log: 0,94 / +0,0017 con la mezcla de colas; 0,70 / +0,0008 con tasas pesimistas).

**Riesgos de cumplimiento (valen para los dos).**
- **NIST.** La 0,509 ya quita las 117 filas derivadas de NIST y build.py filtra por defecto. M050 y M deben ir con su receta y su lista de datos (D/749217, D/756893). MS2DeepScore dual y los campos BUDDY quedan fuera.
- **Licencias.** La del checkpoint de FRIGID (Zenodo 23543494) está sin verificar: hacerlo antes del 12-dic. El FRIGID oficial está permitido (D/746430). Los sospechosos de GNPS son CC0.
- **Datasets montados.** Todos deben tener versiones (si no, HTTP 400 al enviar); mejor copias privadas propias. Si desaparece una dependencia pública, bloquea los envíos nuevos, no los ya puntuados.
- **Descalificación.** Un final descalificado no arrastra al otro (kaggle_intel.md §3): todo lo dudoso, solo en el audaz.
- **Tiempo.** El límite es 9 h, y las guardias de la base saltan capas en silencio desde las 7,5 h. Marcar las corridas que pasen de ~7,5 h.

## 6. Regla de apilado de ganancias pequeñas

**1. Entrada.** Una capa entra en la pila solo si cumple las tres condiciones:
- (a) superó su compuerta offline preinscrita;
- (b) su diseño acota la pérdida:
  - el validador exige 12/12 líderes iguales, salvo en las capas de líder declaradas (MERGE, MASS);
  - y coloca por precio medido: insertar por encima del puesto k de la base solo si p_s > p_k.
  - Mientras A1 no lea: en el grupo débil, las fuentes de baja precisión (GEN) al 3 y los disparadores anclados al 2; en N, al 3; en las listas fuertes por biblioteca, al 3 o más abajo.
- (c) su lectura emparejada contra la pila vigente lo permite:

| Lectura emparejada | Qué hacer |
|---|---|
| Δ ≥ 0 | Entra |
| −0,002 < Δ < 0 | Entra solo si escribe donde el precio medido es ≈0 |
| Δ ≤ −0,002 | Sale. MERGE tolera hasta −0,004, por ser una capa de líder con compuerta offline y estar solo en el audaz |
| Δ ≤ −0,006 | Investigar antes de seguir: probablemente se movió un líder o una guardia saltó una capa |

**2. Ganancias pequeñas (regla de Arturo).** Una capa con Δ = 0 y diseño acotado se queda; no se exige significación, porque un acierto (0,004) es solo el doble del ruido. Si la réplica T2 muestra reejecución determinista, cualquier Δ < 0 fuera de las zonas de precio ≈0 saca la capa.

**3. Lecturas.**
- Una capa nueva por envío. MASS es la excepción: viaja con el primer brazo constructivo.
- Nunca una sonda junto a una capa, ni dos sondas juntas.
- Antes de cada envío, tabla predictiva y disparos preinscritos (T1).
- Baliza en los builds de experimento y fail-safe en los finales. Una lectura ≈0,000 significa que la celda falló, no que no tuvo efecto.

**4. Arbitraje.** Un único escritor de los puestos 2–5, en este orden: primero los disparadores anclados, luego GEN, luego el resto. Lo profundo (puestos 11–25) solo con fuentes cuya precisión por candidata supere la tasa por puesto de la base ahí (~0,1–0,3 %; R10b tiene 51 de 1.312 respuestas en los puestos 11–25).

**5. Tiempo.**
- Cada celda lleva su guardia y su restauración.
- Se anota la duración, del envío a COMPLETE, de cada lectura.
- Si lo nuestro en serie pasa de ~1,5 h, se activa el carril de la GPU 1 antes de añadir nada más.

**6. Comprobación de la pila.**
- Cada 3 capas, y en cualquier caso antes del 5-dic, se lee la pila completa. Si queda más de 0,004 por debajo de la suma de sus incrementos, se vuelve a la última pila buena y se buscan las piezas leyendo por mitades.
- Tras cada porte a una base nueva, se vuelve a leer la pila completa.
- Los candidatos a final se replican (8–11-dic), y cada lectura se convierte en conteos de aciertos y posteriores (T1).

## 7. Decisiones que necesita Arturo ahora

> Nota de Claude: mi lectura final está en la sección 0. Difiere de esta lista en dos puntos: A1, A3 y T2 quedan como sondas opcionales, y A2 va primero.

1. **Réplica T2 hoy, hacia las 17:30–18:30** (después del kernel-push de A1, por si las reejecuciones ocultas comparten el tope de 2 sesiones, algo no verificado). Reenviar la versión de 58833337 con uno de los 3 envíos que caducan a las 19:00; necesita candado propio. **Recomiendo: sí.** Usa un cupo que se pierde y fija cómo leer todo lo demás.
2. **A1, sonda del grupo débil.** kernel-push hoy con la baliza y envío tras las 19:00 con el cupo del 25-nov; es un diagnóstico puro, nunca un final, y puede vivir dentro de la versión de GEN. Incluye permitir la bandera fail-loud en build.py y bajar la salida de la versión 0,509 del autor (solo lectura; pocos MB según END-2, a confirmar antes de bajarla). La sonda N, más adelante, en otro envío. **Recomiendo: sí.**
3. **Regla de GEN tras 58833337** (tabla de S2). **Recomiendo: aprobarla ahora, antes de la lectura,** para no interpretar a posteriori.
4. **A3, censo de familias:** protocolo nuevo, celda y 1 envío sacrificado el 25-nov, con la compuerta preinscrita. Si abre el motor, el 26-nov pediré la descarga de GNPS-SUSPECTLIST.mgf (729 MB) para S3. **Recomiendo: sí.**
5. **A2:** encargar a Codex el A/B de la vista fusionada en RunPod (≤ 2 USD, con los pesos de terceros solo en el pod) o en un kernel CPU de Kaggle; construir el hook solo si pasa, y MERGE solo en el final audaz. MASS va en el primer brazo constructivo. **Recomiendo: sí.**
6. **Política de finales y cumplimiento:**
   - el prudente maximiza P(Δ privado > 0) frente al bloque de clones, con censo diario del tablero;
   - código congelado el 12-dic y elección el 13;
   - 2–4 réplicas con candado propio entre el 8 y el 11-dic;
   - T4 esta semana (copias privadas con versiones, recetas de M050 y M, licencia de FRIGID, variante NIST).

   **Recomiendo: aprobarla ahora.**
7. **Fusión de equipos antes del 7-dic.** Los tres jueces la señalan como la única palanca que plausiblemente llega al oro. **Recomiendo: explorarla ya,** solo con un equipo de tubería distinta y puntaje por encima de la base pública, comprobando la regla de Kaggle sobre el número de envíos combinados. Decidir antes del 5-dic.

## Anexo. Las 24 ideas y los votos de los jueces

Votos en el orden refutador / factibilidad / valor. Texto completo de cada idea, con mecanismo, evidencia a favor y en contra, primer experimento, medición, ganancia esperada, coste y riesgos: `research/senales_complementarias_20261124/ronda2/ideas_y_jueces.json`.

| Id | Idea | Votos R / F / V | Días hasta la señal |
|---|---|---|---|
| COV-1 | Propagación por familias dentro del test: productos de una edición del líder confiado de un vecino | siguiente / ahora / ahora | 2 |
| COV-2 | Ensamblado de glucósidos desde el ion Y0 (aglicona + azúcares) | después / después / siguiente | 3 |
| COV-3 | Sonda de metano en el puesto 2 del subgrupo con espectros negativos (precio de inserción) | siguiente / ahora / ahora | 1 |
| COV-4 | GEN-INSERT v2: dos codificadores en dos huecos y enrutado por tamaño | siguiente / siguiente / siguiente | 2 |
| COV-5 | Biblioteca de sospechosos de GNPS: padre + Δm con enumeración posicional | después / siguiente / siguiente | 3 |
| COV-6 | PubChem sin documentación en el grupo débil | descartar / descartar / descartar | 2 |
| COV-7 | Base de 67 M de estructuras NP generadas como nivel extra de la VT | descartar / descartar / descartar | 4 |
| DIS-1 | Localización del sitio por fragmentos desplazados entre isómeros posicionales | después / siguiente / siguiente | 2 |
| DIS-2 | Reglas químicas NP sin entrenamiento para isómeros de la misma fórmula | después / después / después | 2 |
| DIS-3 | Cubo de baja confianza con sonda de metano antes de tocar el puesto 1 | después / después / después | 1,5 |
| DIS-4 | Confirmación de biblioteca entre espectros y entre polaridades | descartar / después / después | 2,5 |
| DIS-5 | ISDB (CFM-ID 4 sobre LOTUS) como juez físico en los puestos libres del grupo débil | descartar / después / descartar | 2 |
| ACQ-MERGE | Arreglar la vista fusionada de FPNet cuando se mezclan aductos | ahora / siguiente / ahora | 1 |
| ACQ-MASS | Recentrar el prior de masa y la regla de puesto 1 por la corrección del electrón | ahora / siguiente / ahora | 0 |
| ACQ-GPU1 | Trabajo de fondo en la segunda T4 desde el inicio de la corrida | después / después / siguiente | 2 |
| ACQ-SCOPE | Inserción de candidatas generadas también en listas de polaridad mixta | después / siguiente / siguiente | 1 |
| ACQ-SPECW | Ponderar cada espectro por su información al promediar | descartar / después / después | 1 |
| ACQ-CERAMP | Referencias compuestas con energía de colisión emparejada | después / después / después | 1 |
| END-1 | K1-débil: medir la cola del grupo débil y colocar cada inserción por precisión | ahora / ahora / ahora | 1 |
| END-2 | Celdas fail-loud (baliza de metano) y control de equivalencia con la corrida del autor | ahora / ahora / ahora | 0,5 |
| END-3 | Final prudente que maximiza P(Δ privado > 0) frente al bloque de clones | después / siguiente / ahora | 10 |
| END-4 | Cubrir los dos finales entre sí en vez de anidarlos | después / siguiente / siguiente | 19 |
| END-5 | Decodificar cada lectura en conteos de aciertos; sondas por valor de información | siguiente / ahora / ahora | 0,5 |
| END-6 | Reenviar una vez cada candidato a final y vigilar la duración | después / ahora / ahora | 15 |
