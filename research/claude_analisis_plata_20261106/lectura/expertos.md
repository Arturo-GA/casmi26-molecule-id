# R16–R20: qué información hizo que el analista corrigiera al modelo y qué causó daños

**Alcance.** Leí RESULTS, PROTOCOL y NEXT_STEPS, `evaluation.json`, `posthoc_analysis.json` y `predictions_A/B.json` de R16–R18; las 200 decisiones de R20 (`decisions/manual_batch_*.json`, también en el campo `choice` de `evaluation.json`); 12 dossiers de R20 (todos los de daño o desempate) y `diagnosis.json` de R19 y R20. Como contexto usé R21, R23, R40, `research/review_20261102/CONTRASTE_CODEX.txt` y `research/r66_blind_elimination/`. No abrí `sealed/answer_key.json`, `curator_private/` ni reservas. Trabajé en el scratchpad con CPU a un hilo y no escribí en el proyecto.

**Método.** Leí cada caso y codifiqué a mano el criterio **decisivo** y los de apoyo (es INFERENCIA de un solo lector) en dos conjuntos:
- 65 correcciones frente al comparador fijado de antemano, R13 semilla 8601: R16 A 10, R17 A 7, R18 A 12 y R20 36.
- 15 daños: R17 4 y R20 3 frente a R13; 2 en que la fase B estropeó la A (R16 B19, R17 B37); R16 B07 frente a la fusión RRF; y 5 de R20 frente a la cobertura.

Un conteo por palabras clave sobre las 270 decisiones da el mismo orden, aunque con ruido: pérdidas 200, cobertura 188, fórmula de fragmentos 141, energía 131 y votos/desempates 107. **R19 no tuvo analista**: automatizó las señales de R16–R18 y por eso mide si se pueden automatizar.

## 1. Resultados de partida (HECHO)

| Prueba | n | Analista top1 | R13 8601 | Cobertura sin entrenar | Corr./daños vs R13 |
|---|---|---|---|---|---|
| R16 (casos ambiguos) | 20 | A 12 · B 11 | 2 | 9 | 10/0 |
| R17 (réplica) | 20 | A 10 · B 11 | 7 | 8 | 7/4 |
| R18 (P/B/Si/Se/I) | 30 | 26 | 14 | 24 (prior trivial: 27) | 12/0 |
| R19 (automático) | 200 | — | 137 | 129 | ampliación: 3/11 |
| R20 (individual) | 200 | 170 | 137 | 145 (consenso: 145) | 36/3 (vs consenso 27/2; vs cobertura 31/6) |

## 2. Criterios: correcciones, daños y automatización

En cada celda, «decisivo/aparece». Daños: R16–R20 (n=15) · R23 sobre base fuerte (n=6). Las cifras del test son del test visible (400 moléculas), sin etiquetas.

| Criterio | Correcciones (n=65) | Daños | ¿Automatizable offline? | Datos necesarios |
|---|---|---|---|---|
| 1. Masa y fórmula (ppm del precursor; composición exacta de fragmentos ≤1 mDa) | **25/37** | **0/0** · 0 | Sí, y la base ya usa la masa. En R19 la composición exacta dio 2 corr./2 daños, ΔMRR +0.0008, IC con 0 | precursor y aducto (el test trae 7 aductos), masas con RDKit, subfórmulas acotadas por el candidato (σ≈1 mDa/2 ppm), control de desplazamiento nulo |
| 2a. Coherencia entre aductos, polaridades y vistas (Na−H = 21.982) | 7/13 | 0/0 · 0 | Sí, pero solo con >1 vista: 108/400 moléculas del test tienen >1 aducto y 97/400 ambas polaridades. R21 la incluyó en su señal combinada, que no superó al control simple | espectros agrupados por `molecule_id`, tabla de desplazamientos |
| 2b. Hipótesis de ion (agua en fuente, ventana por vista) | 5/9, todas fuera del pool original | 1/1 · 0. R20 por agua 1/5; R19 8 de 11 daños | Arriesgado. En el test el aducto M−H2O+H viene anotado y el precursor filtrado: no hay que adivinarlo | aducto anotado; error por vista, no la mediana |
| 3. Pérdidas neutras (H2O, CO, CO2, NH3, HF, HCN, H2S, CH3OH, H3PO4, azúcares, residuos) | **35/49** | 1/6 · **R23 5/6** | Sí: tabla de masas exactas con SMARTS (R21 ya calculó pérdidas conectadas) | tabla de pérdidas con grupo compatible. Test: H2O 42/400, CO2 11, HF 10, CH3OH 9, azúcar o acilo 2/400 |
| 4. Iones diagnósticos e isótopos (I⁻, PO3⁻/H2PO4⁻, BO2⁻, C3H9Si⁺, nucleobases, imonios, par Cl/Br) | **32/38**, ~mitad elemento raro o halógeno | 0/4 · 0 | Sí: tabla ion→subestructura y patrón isotópico en MS2 | tabla con fórmula y SMARTS. Test: par tipo Cl 38/400, tipo Br 12/400, tropilio 92/400, 130.065 29/400; iones de P/S/B/Si/I: 0 |
| 5a. Cobertura bruta (1–2 cortes) | 2/9 | 2/2 · 0 | Ya automatizada: el control de cobertura acertaba 47 de las 65 correcciones | SMILES, enumerador de cortes, tolerancia |
| 5b. Mitades complementarias (fragmento + pérdida = precursor) | 14/17 | 1/1 · R23 2 | Sí. La «calidad de coincidencias» de R21 fue el mejor control (R10: 0.4306 frente a base 0.4215) | igual que 5a, más error continuo y penalización por H |
| 6. Coherencia entre energías | 4/7 | 1/2 · R23 2 | Parcial: 341/400 moléculas tienen >1 CE; las listas multivalor no se separan | `collision_energy_ev` por espectro |
| 7. Popularidad / química común | 0/1 (implícito) | 0/0 | Sí (conteos de PubChem/COCONUT). Pero quitar el prior documental de la 0.479 mejoró R10 en +0.0064, y no sirve para clase 3 | conteos precalculados |
| 8. Clases químicas (esteroide, glicósido, péptido, siloxano) | 12/19 | 0/0 · R23 2; además errores donde ambos fallaban (B10, B13, B15) | Parcial: clase del candidato por reglas; la clase desde el espectro (familias de R13) no mostró ventaja | reglas de clase; modelo espectro→clase sin NIST |
| 9. Desempates (voto de semillas, consenso, ID aleatorio) | 6/13 | **13/13 · R23 6/6** | Trivial, pero no aporta información | ninguno; separar isómeros de posición exige datos que el test no trae (RT, CCS, MSn) |

## 3. Hallazgos clave

1. **La mayoría de las correcciones no necesitaba al analista** (HECHO). 47 de 65 ya las tenía el control de cobertura sin entrenar, y 51 de 65 la cobertura o el consenso de tres semillas. Solo 14 no las daba ningún control simple:
   - 5 rescates fuera del pool original (X041, X050, X091, X103, X110);
   - 8 casos de química propia dentro del pool (B01, B27, E13, E25, X039, X066, X123, X140), resueltos por fórmula exacta de fragmentos, pérdidas con clase química o iones de Si;
   - 1 desempate por ID aleatorio que salió bien (B19).
2. **Régimen de la ganancia** (HECHO calculado). 39 de 65 correcciones ocurrieron en pools donde la fórmula verdadera era única, y ningún daño (0/15) se produjo ahí. Los 15 daños estaban en pools con ≥2 candidatos de igual fórmula (5 con 2–5, 10 con ≥6). En R20, 19 de los 24 errores de elección conservaban la fórmula verdadera.
3. **El voto produce daños.** El desempate fue decisivo en 13 de 15 daños. En X026, X036 y X084 la respuesta y la elegida tenían cobertura idéntica (0.5585, 0.8497 y 0.7462): el «daño frente a cobertura» es una moneda. El voto acertó en X046, X129, X162 y X179, y falló en X013, X026, X036, X084, X124 y X182.
4. **Hipótesis de ion.** Elegir por pérdida de agua acertó 1 de 5 veces en R20 y causó 8 de los 11 daños de la ampliación de R19. Recuperar por vista individual acertó 4 de 5 en R20.
5. **R18 está inflado.** El filtro trivial «tiene P/B/Si/Se/I» daba 27/30; sobre la mezcla de R19 solo 55/200.
6. **Depende de la fuente.** En R20 GNPS pasó de 63/97 a 88/97, mientras que Enveda (el instrumento del test) solo de 60/80 a 62/80.
7. **La automatización no supera al control simple.** R21-P1 automatizó cortes, error, pérdidas conectadas y coherencia entre vistas:
   - en R20, sola: 154/200 (29 corr./12 daños);
   - en R10 sobre la 0.479, sola: 64/384 (25/93);
   - en fusión conservadora: +3/0 (ΔMRR +0.0086), sin superar la calidad de coincidencias.
8. **Sobre una base fuerte, el analista daña.** En R23 la base acertó 98/100 y el analista 93/100: 1 corrección y 6 daños. Cinco de los seis vinieron de pérdidas compatibles pero no exclusivas (NH3 leído como amida primaria, CH2O como hidroximetilo, CO), junto con el acuerdo de puntuaciones de componentes.

## 4. Por qué R16–R20 no se trasladan a la 0.480 ni al LB

1. **Catálogo cerrado con la respuesta presente.** La respuesta estaba en los 20 pools de R16; en R19 todas las verdades existían en el catálogo de 263 971 estructuras. No hubo generación de novo, así que **no miden la clase 3**, ausente de PubChem y COCONUT por definición. R40: «listas cerradas con respuesta presente; en varios casos la fórmula es oráculo».
2. **Comparador débil.** El rival fue R13 propio (2/20 en R16), no la 0.479/0.480. Las correcciones se cuentan frente a la semilla 8601, no frente al mejor control automático.
3. **Selección no representativa.** R16 y R17 se eligieron por desacuerdo entre semillas; R18–R20 se enriquecieron con elementos raros (60/200), un prior que resolvía por sí solo 27 de 30 casos en R18.
4. **Exposición.** Las consultas salen de train, con el que se reajustaron los pesos públicos: R23 dio 98/100 y bridge96 92/96 con la base. En ese régimen la 0.480 casi no tiene fallos que corregir.
5. **Régimen de error distinto** (INFERENCIA). El analista ganó sobre todo eligiendo la fórmula (39 de 65 con fórmula única). En R10, 93 de los 119 errores de orden de la 0.479 pierden contra un isómero de igual fórmula (mediana de 23), justo donde el analista recurría al voto o dañaba.
6. **Dominio.** La ganancia vino de GNPS, RIKEN y MassBank; en Enveda/timsTOF fue de +2/80.
7. **Medición.** El MRR mezcla un prefijo manual con una cola automática; el cegamiento fue procedimental, con un único agente; la confianza no está calibrada.

## 5. Qué tendría que cambiar en una prueba nueva

1. Ejecutar la **0.480 exacta** sobre el panel y contar correcciones y daños frente a su top-25, con una regla de no daño fijada antes.
2. Usar un panel **no expuesto** a los pesos públicos (matriz de exposición por motor), timsTOF con CE en eV, los aductos del test (incluidos M−H2O+H y M+CH2O2−H), química parecida a NP y 157–1159 Da.
3. **Recuperación abierta**: el catálogo de la base (PubChem/COCONUT y su generador), sin insertar la respuesta; medir el recall aparte.
4. **Clase 3 simulada**: retirar la estructura y sus alias por InChIKey14 de todos los catálogos y bibliotecas, comparar contra la 0.480 con catálogos intervenidos y exigir generación (diseño en `CLASS3_PRIMARY_REVIEW.txt`, líneas 59–102).
5. **Estratificar** por número de candidatos de igual fórmula y por clase simulada 1/2/3. No seleccionar por desacuerdo ni por rareza; el analista no debe conocer el estrato.
6. **Inferir la fórmula** en lugar de darla, y no usar `precursor_error_ppm` calculado con la verdad.
7. **Fijar las señales automáticas antes**, compararlas con la calidad de coincidencias y registrar qué información cambió cada decisión y si existe en el test.
8. **Tamaño suficiente.** Detectar +0.010 de MRR exige ~500–1000 moléculas (INFERENCIA: si el ~5 % de las consultas cambia con |Δ|≈0.5, el error estándar es ≈0.007 con n=500). Usar un custodio separado y congelar antes de abrir.

## 6. Fuentes (archivo:línea)

- `experiments/r16_blind_expert20/RESULTS.txt`: 36–56, 58–74; `posthoc_analysis.json`: 4–23; `PROTOCOL.txt`: 31–34.
- `experiments/r17_blind_replication20/RESULTS.txt`: 15–21; `posthoc_analysis.json`: 5–104.
- `experiments/r18_rare_elements_blind30/RESULTS.txt`: 18–37.
- `experiments/r19_mixed_blind200/RESULTS.txt`: 30–58, 84–87; `NEXT_STEPS.txt`: 3–37; `diagnosis.json` (comparisons).
- `experiments/r20_individual_blind200/RESULTS.txt`: 17–27, 45–52, 56–63, 78–86; `PROTOCOL.txt`: 33–44; `evaluation.json` (comparisons, cases); `diagnosis.json`; dossiers X013, X026, X036, X084, X124, X182, X119, X173, X046, X129, X162, X179.
- `experiments/r21_connected_evidence/RESULTS.txt`: 35–58, 69–73.
- `experiments/r23_teacher_student_enveda/RESULTS.txt`: 4–42; `teacher/decisions/Z007…Z098.json`.
- `experiments/r40_evidence_leakage_audit/REVIEWED_RESULTS.txt`: 21–22.
- `research/review_20261102/CONTRASTE_CODEX.txt`: 21–34, 43–47, 53–55.
- `research/r66_blind_elimination/HISTORY_REVIEW.txt`: 82–106; `CLASS3_PRIMARY_REVIEW.txt`: 14–39, 59–102.
- `data/test.parquet`: censo sin etiquetas, scripts en el scratchpad (`r16r20/`).