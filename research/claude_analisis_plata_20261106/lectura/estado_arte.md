# Estado del arte 2019–2026: MS/MS de moléculas fuera de toda base (clase 3) y criterios químicos

Marcas: **[H]** hecho con fuente (archivo:línea o URL); **[I]** inferencia nuestra. Corte: 5‑nov‑2026.

## 1. Lo esencial
- De novo genérico no resuelve la clase 3 hoy: mejor top‑1 corregido en MassSpecGym 9,05 % (FRIGID, con fórmula dada); casi todo lo demás ≤3 % [H: arxiv.org/html/2606.19624v2, tabla 5].
- Lo publicado que sí encuentra «nuevos» trabaja cerca de lo conocido: derivados por reglas (MetDNA3, MINE), bibliotecas combinatorias por familia (MFSA, PlantMAT) y propagación en red (NAP) [H].
- Foro: nadie muestra ganancia clara de clase 3 en LB; el mejor reporte es +0,003–0,004 sin código [H: hilos 751300, 753400, 755089].
- Nuestro dominio (timsTOF, 10 aductos, ~20 % negativo, 157–1159 Da) queda fuera de casi todos los benchmarks (positivo, casi solo [M+H]+) [H: research/nist_update/ARCHITECTURES.md:99-104].

## 2. Los «3 grupos» y nuestro dominio
- Clase 3 = ausente de PubChem **y** de COCONUT (D. Healey, hilo 742274); dominio oficial: NP confirmados o hipotéticos, análogos y sintéticos plausibles [H: research/r66_blind_elimination/CLASS3_PRIMARY_REVIEW.txt:14-39]. 16/45/39 % sale de sondear el LB (prvsiyan, hilo 741597), no es oficial; el anfitrión no dará el desglose y dice que las clases no afectan el puntaje y que se pueden usar versiones nuevas de las bases (hilos 745758, 750684).
- Medición propia en enveda‑np‑examples (mismo instrumento y proceso que el test) [H: scripts del scratchpad]: mediana 354,2 Da (test: 348); >500 Da 18,4 %; >800 Da 4,8 %; 210/250 con algún [M+H]+ y 177/250 con [M+H]+ y <500 Da; 18 solo negativas; 33/250 con anillo tipo piranosa (SMARTS aproximado).

## 3. MassSpecGym de novo (con fórmula), tabla corregida «in the Wild» v2

| Método | top‑1 | top‑10 | Tanimoto@1 |
|---|---|---|---|
| FRIGID (MIST 4M‑aug) | 9,05 % | 12,23 % | 0,39 |
| FRIGID‑base | 8,21 % | 9,82 % | 0,38 |
| MIST+MolForge (corregido) | 3,29 % | 5,65 % | 0,31 |
| MSAnchor (AAAI 2026) | 2,68 % | 4,67 % | 0,32 |
| DiffMS (ICML 2025) | 2,30 % | 4,25 % | 0,28 |
| FOAM (DiffMS+PubChem) | 1,50 % | 10,28 % | 0,35 |
| MADGEN (ICLR 2025) | 1,31 % | 1,54 % | 0,20 |
| MS‑BART | 1,26 % | 1,28 % | 0,23 |
| Spec2Mol / MIST+MSNovelist / azar | 0 % | 0 % | 0,12 / 0,06 / 0,08 |

Excluidos: MIST+MolForge 31,75 % (bug de máscara) y FRIGID v2 18,29 % (aumentación informada por el test). Con InChIKey completo FRIGID cae a 4,97 %. Fuga del decodificador: reprodujo la verdad editando su vecino de preentrenamiento (Tanimoto 0,98); excluir análogos con Tanimoto ≥0,6 baja 9,56→8,87 % (50 M) y 8,26→6,04 % (2,5 M) [H: misma URL]. [I] Los generadores actuales operan sobre todo como editores de análogos: útiles solo si la clase 3 es cercana a lo conocido.

## 4. De novo: resultado, permiso, coste en Kaggle y aplicabilidad
- **MSNovelist** (Nat Methods 2022): 25 % top‑1 y 45 % recuperado en 3 863 espectros GNPS. Depende de CSI:FingerID: **prohibido** (anfitrión, hilo 751373) y requiere web. Nula.
- **Spec2Mol** (Commun Chem 2023): 7,0 % exacto; entrenado con NIST20: **prohibido**.
- **MassGenie** (2021): 49/93 (53 %) ≤500 Da en prueba pequeña; sin pesos localizados. Baja.
- **MS2Mol** (Enveda, 2023): 21 % «close match» y 62 % similitud útil en EnvedaDark (226 NP fuera de bases); sin pesos; EnvedaDark «no publicado» (D. Healey, hilo 754732). [I] El propio anfitrión reporta cercanía, no acierto exacto.
- **DiffMS**: NPLIB1 8,34/15,44 %; 131–160 s/espectro; su encoder MSG arrastra el bug [H: research/nist_update/PAPERS.md:26-28,385-390]. [I] En T4 solo con compuerta (≤50–100 moléculas).
- **MADGEN**: 10,5 % con andamio correcto, 1,31 % con andamio predicho; pesos NIST23 prohibidos.
- **MS‑BART**: 7,45 % NPLIB1, ~3 s/espectro, sin [M+Na]+ [H: PAPERS.md:397-402].
- **FRIGID** (2026): el mejor corregido; 6,58 s/espectro base, 86,49 s con refinamiento ICEBERG [H: PAPERS.md:414-424]. Checkpoints CC BY‑NC **permitidos** (M. Killian, hilo 746430) y MIST Zenodo 23303289 (MIT) permitido (D. Healey, hilo 751373). Falta el predictor NGBoost de longitud (hilo 750401). [I] T4: base ~1–3 h para ~250 moléculas; refinamiento solo para decenas.
- **MARLIN** (sin fórmula): NPLIB1 16,94 %, 11,4 % >500 Da. **MS‑GPT**: 23,9 % MSG, no auditado. **TTT**: 3,16 % MSG, 0,09 % en sodio, 0 % >800 Da [H: PAPERS.md:404-457].
- **Agentes LLM** (NeurIPS 2026): 52 % en analitos documentados frente a 2 % en no documentados; con generadores ≤38 %; el agente casi nunca propone algo que el generador no dio [H: neurips.cc/virtual/2026/161226 y /169395]. Un LLM «descartando opciones» no inventa la clase 3.

## 5. Edición de análogos y biotransformaciones
- **Base 0,480**: 46 reglas, ≤6 padres (similitud ≥0,3, ±200 Da), ≤2 pasos, 60 brutos/padre, 150 aceptados [H: research/r67_class3_generation_audit/CODE_PATH_REVIEW.txt:78-101]; contratos rotos: delta de carboxyl_CH3 y orden de pares (:162-170). Corrida ciega R67B: 59/120 padres sin combinación de masa, mediana 0 productos/padre, 6/20 consultas sin propuestas [H: research/r67b_generation_repairs/RUNTIME_REVIEW.txt:52-60]. Primer cuello: el padre (R67C de Codex).
- **Foro**: 15 padres × 65 reglas: verdad generada 46 % / 32 % / 16,5 % según límite de análogo, pero MRR de clase 3 0,080/0,056/0,030; coste 0,004–0,011 en moléculas del pool; neto +0,004–0,010 si 20 % fuera clase 3 [H: hilo 753400]. V22: 7/130 primeros puestos con 100/130 alcanzables [H: hilo 750241]. Simular por borrado sobreestima ~3× [H: COMMUNITY_AND_HISTORY.txt:69-71]. Segundo cuello: **ranking** de lo generado.
- **BioTransformer 3.0**: reglas+ML (mamífero, microbiota, ambiente); LGPL v3 (módulo ambiental con licencia EnviPath); segundos por molécula.
- **MINE**: 571 000 compuestos, 93 % fuera de PubChem (198 reglas); v2 ~10× más; anotó 98,6 % de 667 espectros MassBank con 46 candidatos de mediana (PubChem: 1 715).
- **MetDNA3** (Nat Commun 2025): 765 755 metabolitos (718 007 hipotéticos con BioTransformer, 258 reglas); propagación desde semillas de biblioteca; 12 508 anotados (3 098 desconocidos), top‑1 68,0 %; 2 nuevos confirmados con estándar. Usa RT, que aquí no hay.
- **ModiFinder** (JASMS 2024): sitio de modificación por picos desplazados; mejor que azar en 81 % de pares (0,625 vs techo 0,652) [H: PAPERS.md:353-364].
- **MFSA** (Sci Adv 2025): 1 420 agliconas × 96 acilos ≈1,21 M dafnanos; top‑1 76 % en 58 estándares (SIRIUS 52 %, MS‑FINDER 67 %, MetFrag 71 %); 105 «no descritos», solo 2 confirmados por RMN. **PlantMAT**: aglicona+azúcar+acilo; 10 confirmados por RMN. **Metabolómica inversa** (Nature 2024): sintetizar conjugados y buscarlos en datos públicos.
- **Isómeros por MC sin química**: +0,006–0,011 local, 0 en LB; estabilidad GFN2‑xTB no separa (ΔE mediana: generados +1,7, verdad −2,7 kcal/mol) [H: hilo 755089].

## 6. Redes y propagación
- **NAP**: NIST17 (5 467): rango medio MetFrag 14,7 (mediana 5) → consenso 10,2 (2) → fusión con biblioteca 4,7 (1). Necesita candidatos en base.
- **MolNetEnhancer**: clase por familia (MS2LDA+ClassyFire), sin cifras de exactitud. **ZODIAC**: −16,2× fórmulas erróneas en extracto vegetal >700 Da; es SIRIUS (no permitido); la idea es reimplementable.
- **Permiso**: procesamiento no supervisado entre espectros del test permitido (M. Killian, hilo 752297).
- **Medición propia** [H]: en enveda‑np‑examples 86/250 (34 %) tienen un «hermano» en el conjunto (Δ común ×1–2 y Tanimoto ≥0,4; 67 pares: CH2 18, O 18, OCH2 10, hexosa 7). En [M+H]+ el coseno modificado es ≥0,5 en 77 % de 48 pares hermanos frente a 8 % al azar (±200 Da). [I] Si el test oculto tiene familias, un miembro clase 1/2 identificado sirve de padre del miembro clase 3; hoy el motor solo usa padres de train.

## 7. Fórmula
- SIRIUS prohibido; en 2026 top‑1 0,284/0,193 (NIST23/MoNA) frente a MIST‑CF reentrenado 0,378/0,744 [H: PAPERS.md:142-149]. BUDDY: −42,8 % de espacio (NIST20), Apache‑2.0, datos del ML sin verificar. FIDDLE: top‑1 88,3 % (preprint), procedencia sin verificar.
- [I] En edición, padre+Δ fija la fórmula; en de novo la duda crece con la masa (MARLIN evita fijarla).

## 8. Puntuación por fragmentación directa
- GLACIER (pesos MSG, permitidos): 69,95 % top‑1 por masa y 49,88 % por fórmula, 1,3 ms/espectro; ICEBERG: 40,6 predicciones/s en T4 (su 40,0 % en NIST'20 es con pesos NIST); FraGNNet 46,64 % hit@1 MSG; FIORA coseno 0,65 en MSnLib y 0,29 en CASMI22 (solo la variante OS es permitida); CFM‑ID 4 aprobado, 3,43 s/espectro CPU [H: PAPERS.md:265-340].
- FOAM: con ICEBERG como juez aparece un señuelo mejor puntuado que la verdad en 95,2 % de búsquedas [H: PAPERS.md:324-336]. [I] Usarlo para ordenar regioisómeros de un mismo padre+Δ, nunca como juez único.

## 9. Criterios químicos
- Útiles: masa+aducto (ya en la base), subfórmulas por pico (Denoising Search), iones diagnósticos de familia (MFSA; MassQL, Nat Methods 2025; MS2LDA 2.0, solapamiento 0,75–0,93), picos desplazados (ModiFinder), parsimonia de cortes (+0,023 ± 0,007 fuera de muestra, hilo 743254).
- No separan isómeros: Seven Golden Rules/RDBE, xTB, priors de «parece NP» contra el catálogo (0,94 simulado vs 0,55 honesto; dañan LB) [H: ARCHITECTURES.md:124-127]. Un prior de frecuencia de modelo de lenguaje NP (DeepMet: AUC 0,98) solo debería ordenar entre generados [I].

## 10. Enfoques priorizados para clase 3
1. **Edición de análogos con mejor padre y mejor ranking**: R67C + padres transductivos del test + regioisómeros ordenados por modelo directo, ModiFinder y parsimonia, con inserción calibrada.
2. **Bibliotecas combinatorias por familia** (glicósidos O/C, acil‑azúcares, saponinas; conjugados biliares, N‑acil aminoácidos) filtradas a no‑PubChem/no‑COCONUT y puntuadas con iones diagnósticos.
3. **Consenso dentro del test** (NAP): mismo agrupamiento, también útil en clase 2.
4. **FRIGID con compuerta** (positivo, <500 Da, pool poco confiable): lotería barata.
5. **Calibración de inserción**: en puesto 2 cuesta ~0,033 y equilibra con p≈6 % [H: ARCHITECTURES.md:50-67].

**No funciona hoy**: de novo genérico para esqueletos nuevos, >500–800 Da o aductos no [M+H]+; LLM sin generador (2 %); filtros de estabilidad; ampliar el pool sin ordenador de isómeros (R19: MRR 0,766→0,696; PubChem baja clase 2 0,73→0,38); SIRIUS, MSNovelist y cualquier peso de NIST; validar clase 3 borrando respuestas sin descontar ~3×.

## Fuentes
arxiv.org/html/2606.19624v2 · pmc.ncbi.nlm.nih.gov/articles/PMC9262714 (MSNovelist) · pmc.ncbi.nlm.nih.gov/articles/PMC10290119 (Spec2Mol) · pmc.ncbi.nlm.nih.gov/articles/PMC12356265 (MFSA) · pmc.ncbi.nlm.nih.gov/articles/PMC12398597 (MetDNA3) · pmc.ncbi.nlm.nih.gov/articles/PMC5927460 (NAP) · ncbi.nlm.nih.gov/pmc/articles/PMC4550642 (MINE) · biorxiv.org/content/10.1101/842740v1 (ZODIAC) · nature.com/articles/s41592-023-01850-x (BUDDY) · biorxiv.org/content/10.1101/2024.11.25.625316 (FIDDLE) · ojs.aaai.org/index.php/AAAI/article/view/37064 (MSAnchor) · neurips.cc/virtual/2026/161226 · neurips.cc/virtual/2026/169395 · chemrxiv.org/engage/chemrxiv/article-details/6492507524989702c2b082fc (MS2Mol) · pubmed.ncbi.nlm.nih.gov/40355727 (MassQL) · biorxiv.org/content/10.1101/2025.06.19.659491 (MS2LDA 2.0) · pubmed.ncbi.nlm.nih.gov/27934098 (PlantMAT) · Kaggle …/discussion/742274, 741597, 745758, 750684, 750241, 751300, 753400, 755089, 746430, 751373, 752297, 754732.
