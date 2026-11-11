# CASMI 2026: qué hicimos y dónde queda margen real para la plata

*Corte 2026-11-06 ~02:00 UTC (5-nov noche, Perú). Solo lectura. **HECHO** = archivo:línea o URL; **INFERENCIA** = deducción mía.*

## 0. Resumen

1. **HECHO.** En más de 70 experimentos (E1–E11, B0, R1–R68), ningún componente propio mejoró la base fuerte. Con IC que cruza 0: R10 +0.0028, R30 +0.0023, R37 +0.0062 y R39 +0.0005. Negativos: R49 −0.0068 y R59B −0.0073 (este con IC negativo). Nuestros 0.479/0.480 son copias exactas de notebooks públicos (STATUS l.146, 212, 298, 307, 367, 451, 491).
2. **HECHO.** Puesto 498/4789 con 0.480, dentro de un montón de 483 empatados (puestos 144–626); plata hoy 0.480 (puesto 239), oro 0.486 (STATUS l.491). Hace falta ≈+0.010 privado (≈3 de ~270 moléculas a 1.º) sobre la base del cierre; línea pública proyectada 0.481–0.51, hipótesis (research/claude_audit_estrategia_20261105/INFORME.md l.143-162).
3. **INFERENCIA.** El frente con más holgura sin aprovechar y menos competencia es la generación de clase 3 de la propia base. Hay dos defectos reproducidos (R67), una reparación que dio +1 Top1 en 12 casos retirados sin dañar ninguno (R67B), y la mitad de los cupos de padres se desperdician (59 de 120). Es la línea central de Codex (R66→R68): terminarla.
4. **INFERENCIA.** La otra palanca es la selección de las dos finales. A: copia temprana de la mejor base pública. B: A más las reparaciones de clase 3; si no validan, A sin las capas ajustadas al LB público.

## 1. Aritmética

- **HECHO.** El público tiene ≈124–133 moléculas: un fallo que pasa a 1.º vale ≈+0.0075–0.0081. El privado tiene ≈270: un fallo→1.º vale +0.0037 y un 2→1 vale +0.0019 (INFORME l.143-148).
- **HECHO.** Las clases 16/45/39 % no son oficiales: salen de sondear el LB (docs/FORUM.md l.13-17, hilo 741597).
- **INFERENCIA.** Con esas proporciones, el privado tendría ≈43/122/105 moléculas por clase. +0.010 equivale a ≈3 de las ~105 de clase 3 que pasen a 1.º.
- **HECHO.** La clase 3 da casi cero a todos. El V22 de un participante acierta primero 7 de 130 ausentes de sus bases (hilo 750241). Nuestro E8 generó la respuesta en 35 de 976 (research/r66_blind_elimination/HISTORY_REVIEW.txt l.58-60).
- **INFERENCIA.** Por eso, lo que se gane en clase 3 no lo comparte el montón de copias.

## 2. Balance por familias

**Recuperación y catálogo** (E6, R6, R19, R35, R53–R60, pool_depth)
- Mejor resultado: R35 abierto, MRR .337 sobre las 4096 consultas propias ya observadas.
- R55 (diagnóstico que conocía las respuestas): de las 133 respuestas ausentes del contexto de R10, 111 están en PubChem dentro de la ventana observada (r55/REVIEWED_RESULTS.txt l.8-9).
- R58, búsqueda ciega: de 480 respuestas en ventana, 331 entran en el beam y 79 en el Top25; 5 son nuevas fuera del contexto.
- Traslado:
  - R59B: −0.0073, IC [−.0122, −.0021]; 2 respuestas ganadas y 5 perdidas.
  - R19: ampliar a ±25 ppm con pérdida de H2O subió la cobertura de 190 a 195, pero el MRR bajó de .766 a .696.
  - pool_depth: 38 de las 39 recuperables ya tenían su fórmula en el top25; el techo de una regla de selección es 0.003 (pool_depth_0479/PROTOCOL.txt l.27-39).
- **Lección:** la respuesta suele estar en PubChem; falta un discriminador y ampliar sin él daña.

**Fórmula y masa** (E16, R36, R37, R63-D)
- R36: la distancia de masa sumó +0.140 de MRR en el componente propio.
- Sobre 0.479 (R37): +0.0062, IC que cruza 0.
- En R10, de los 119 casos con la respuesta en la lista pero no primera, 93 los gana una molécula de igual fórmula (research/review_20261102/CONTRASTE_CODEX.txt l.45).
- **Lección:** la base ya usa la masa. La masa descarta fórmulas, pero no separa conectividades.

**Fragmentación física** (E9, R8, R10, R11, R21-P1, R27/R28)
- R10 no confirmó R8: +0.0028.
- R21-P1 sobre R10-384: MRR .4215→.4301 y Top1 132→135 (3 corregidos, 0 dañados).
  - La señal de calidad simple sola da lo mismo (.4306).
  - Es desarrollo ya observado (r21_connected_evidence/RESULTS.txt l.33-41).
- La confirmación sellada R21-P2 nunca terminó: v2 y v3 fallaron, y la v4 no se lanzó.
- **Lección:** ayuda a una base débil; frente a la fuerte (ya tiene fragment check, ICEBERG y GLACIER) es redundante sin prueba sellada.

**Energía y vistas** (R1/R1B, R2, R5, R6, R24, R44–R52)
- R1B: +0.0143, con la fórmula verdadera dada.
- R44–R47 (multivista): entre +0.010 y +0.018 en el modelo propio.
- R50: elegir la mejor vista con oráculo daría +0.088, con 31 Top1 rescatables en 312 consultas timsTOF (STATUS l.370).
- R48, R49, R51 y R52 no se trasladaron.
- **Lección:** hay un techo oracular por vista, pero ningún selector aprendido lo capturó.

**Representación y preentrenamiento** (R32–R43, R63–R65)
- R34, con fórmula oráculo: preentrenado .649 frente a .508 desde cero.
- R38: ocultar la energía de colisión bajó el MRR de .337 a .227.
- R39: con los metadatos ocultos ganó +0.231; en el panel externo, +0.0005.
- R50, en las 312 consultas timsTOF de R49: R34 con masa da MRR .494 y Top1 .32; el Sanpier retenido da .634 y .516 (INFORME l.219).
- **Lección:** nuestro modelo aprende, pero es más débil que los scorers públicos y no les suma.

**Isómeros** (E2, R4, R7, R24–R31B, R42, R65-D/E/F)
- R24, con referencias reales: los vecinos cercanos se separan con AUC .642, frente a .997 en los pares lejanos (STATUS l.185).
- R28: los cercanos aciertan 41 frente a 42 del control lineal.
- R31: resultado cercano al azar.
- **Lección:** es el mayor margen teórico (en R10, el orden oráculo da .654 frente a .4215) y el peor historial.

**Composición** (R13, R15, R36): conteos +0.0031, familias +0.0008 (por debajo del control de metadatos). Cerrada.

**Priors y capas finales públicas**
- R10-384: sin prior documental +0.0064, IC [.0016, .0097]; congelado 0.465 +0.0107, IC [.0044, .0187]; Top1 igual (CONTRASTE l.23-33).
- En bridge96: el congelado acierta 95/96 y el final 92/96. Los 3 líderes perdidos los cambió el fragment check (r62/REVIEWED_RESULTS.txt l.9-17).
- En el LB público esas capas sí sumaron (0.465 declarado → 0.479).
- **Lección:** las capas se ajustaron con ~125 moléculas públicas y son candidatas naturales para quitarlas en la final B.

**Generación y clase 3** (E4b/E5/E8, R66, R67, R67B, R67C, R68)
- R67 encontró dos defectos:
  - la regla carboxyl_CH3 declara +O2 cuando el cambio real es O2−H2: un error de 2.0157 Da frente a una tolerancia de 0.004;
  - las ediciones de dos pasos no se prueban en ambos órdenes (r67_class3_generation_audit/RESULTADOS_Y_SIGUIENTE_PASO.txt l.43-61).
- R67B (20 NP timsTOF, pesos expuestos): 12 retiradas, Top1 5→6 y MRR .458→.542; 8 controles 8/8; el orden inverso no ganó y costó +36 % de aplicaciones (r67b/REVIEWED_RESULTS.txt l.4-8).
- R68 integra la reparación en la base completa y falló dos veces por causas técnicas.
- **Lección:** es la única familia con defectos concretos y baratos de reparar, aunque la evidencia sigue siendo n=12.

**Analista o LLM ciego** (R16–R20, R23, R66)
- R20: 170/200 frente a 137, con catálogo cerrado y la base débil R13.
- R23, sobre la base fuerte: 98→93.
- **Lección:** ayuda a una base débil, daña a una saturada; no genera clase 3.

**Integración con la base** (E9–E11, R14, R29, R30, R37, R48, R52, R59B, R61/R62, R63-B/C): solo reproducciones exactas; R37 eligió peso 0 en toda fusión neural; `_swap_to_ours` solo admite pesos Sanpier (STATUS l.553).

**Validación y paneles:** R10 es Orbitrap sin CE; outer4096 se reutilizó de R34 a R65; bridge96 está saturado; NP20 expuesto; solo 1 NP timsTOF fuera de validación Sanpier y MSG (PANEL_FEASIBILITY.txt l.64-65). No hay panel en dominio, sin exposición y sin saturar.

**Operación Kaggle:** mejor propio 0.456 (20-oct, fork); 0.479/0.480 copiados el 3–4 nov; fallos R21 v2/v3, R54, R59, R61 v1 y R68 v1/v2. Las guardas evitaron envíos malos, pero adoptamos tarde: 355.º del montón.

## 3. Dónde hay margen real

1. **Clase 3 en el generador de la base: barato y diferenciador.** En R67B, 59/120 padres no tienen edición compatible con la masa y 76 no producen nada; 6/20 consultas no proponen ninguna candidata; los topes de 800 aplicaciones y 150 aceptadas nunca se alcanzan (research/r67b_generation_repairs/RUNTIME_REVIEW.txt l.43-58). Cuando el generador propone la respuesta, Engine1 la pone 1.ª en 5 de 6 casos (pesos expuestos).
2. **Selección de finales: valor de opción.**
   - Las capas que ganan en el público pierden en R10 y en bridge96.
   - **HECHO:** dos finales (research/nist_update/COMPETITION.md). **SIN VERIFICAR:** que cuente el mejor de las dos.
   - Bajo esa regla, una final B con otro perfil de error no cuesta nada.
3. **Recall de clase 2 en PubChem: grande, sin herramienta.**
   - R10: 111 de las 133 ausentes del contexto están en PubChem; en 71 de 251 recuperadas, PubChem es la única fuente.
   - Ningún método nuestro las rescató sin dañar (R58, R59B).
4. **Orden de isómeros: grande, sin herramienta que se traslade.**
   - En R10: 119 de 384 casos tienen la respuesta en la lista pero no primera.
   - El oráculo por vista daría +0.088.
5. **Operación: no gana puntos, evita perderlos.**
   - Copiar en horas la mejor base que exista, porque los empates se ordenan por fecha. Es una regla estándar de Kaggle que no está verificada en local.

## 4. Hipótesis sin probar

- **R67C: padres factibles por masa.** Diseñado y aparcado (r67c/DESIGN_PENDING_GATE.txt).
- **Contratos de las reglas de azúcares.** Quedan 72 rechazos por masa: 57 con dedeoxyhexose, 8 con malonilo y 6 con depentose (RUNTIME_REVIEW l.62-64).
- **Tope de 60 productos brutos aplicado antes del filtro de masa.** Se alcanzó en 9 de 120 padres; se descartaron 340 SMILES ya construidos.
- **Sesgo anti-novedad del prior documental.** Solo hay una comprobación simbólica: una candidata sin documentación baja del puesto 4 al 5 (R67 l.78-85).
- **Supervivencia por capa de las generadas en la base completa.** Es justo lo que mide R68.
- **Parser de CE del fragment check.** `finite(collision_energy_ev, 30)`: las listas multivalor (24.6 % de filas visibles; quizá todas, según NumPy) caen a 30 eV, todas las energías de un aducto comparten cubeta y solo entran 2 espectros por aducto (research/review_20261101/alexchilton/extracted/cell_12_3__post.txt l.40; research/review_20261029/ANALISIS.txt l.85-97).
- **Vocabulario de aductos de Sanpier.** Formiato y pérdidas de agua van a la categoría 0 (review_20261029/ANALISIS.txt l.79-82). El test oculto incluye 3 aductos con pérdida de agua.
- **Sondas de LB por canal.** Diseñadas en docs/VALIDATION.md l.114-124 y nunca enviadas.
- **Cribado en CPU** 0.5·z(Sanpier) + 0.5·z(propio) sobre R49-312, recomendado el 5-nov.
- **Confirmación sellada de R21**: 256 consultas, más 224 de R22.

## 5. Errores de enfoque repetidos

1. **Aprobar etapas con criterios internos sobre desarrollo ya observado** (outer4096, R10) y no medir donde se puntúa: R34→R65.
2. **Usar sustitutos de dificultad que no son clase 3:** elementos raros (R18, R66), Orbitrap sin CE (R10, R66) y un panel saturado (bridge96, 92/96). Arturo tuvo que corregirlo dos veces (STATUS l.555-557).
3. **Listas cerradas o fórmula oráculo** que inflan el avance: R34 cerrado .649 frente a .337 abierto y nulo sobre la base.
4. **Ampliar candidatas sin discriminador:** R19, R58/R59B.
5. **Copiar tarde la base pública** y dejar las finales sin decidir.
6. **Pilotos de 20 consultas con horas de infraestructura:** en R68, Engine2 tardó 84 min y hubo dos fallos de guarda antes de obtener un solo resultado.
7. **La generación para clase 3 (≈39 %) se trabajó en E4b–E8 (4–5 oct) y se retomó recién el 5-nov (R66/R67)**; entre medio, R1–R65 fueron isómeros y representación, aunque STRATEGY.md ya la señalaba como lo que «vale cero para todos».

## 6. Clase 3: qué sabemos y qué falta

**Sabemos (HECHO):**
- Definición:
  - El anfitrión: «Class 3 is absent from both PubChem and COCONUT» (hilo 742274).
  - No equivale a átomo raro ni a molécula pesada.
- Dominio del test: productos naturales o parecidos, timsTOF, 157–1159 Da, 1–16 espectros por molécula, 10 aductos (research/r66_blind_elimination/CLASS3_PRIMARY_REVIEW.txt l.14-40).
- La base edita análogos: 46 reglas, ≤2 pasos, 6 padres con similitud ≥0.3, tolerancia max(0.004 Da, 10 ppm).
- Lo que dice el foro:
  - simular novedad borrando la respuesta sobreestima el alcance unas 3× (hilo 743254);
  - las mejoras locales de clase 3 no se trasladaron al LB (hilo 751300);
  - un participante dice que el generador produce 100 de 130 respuestas si recibe los análogos adecuados (hilo 750241).

**Falta:** la fracción real de clase 3 en el privado; el desempeño de la base por clase en el test; el linaje de las generadas en la base completa; un panel de clase 3 no expuesto (no existe); evidencia para timsTOF >460 Da y aductos con pérdida de agua.

## 7. La prueba de descarte que pide Arturo

**HECHO.** Fallos de 0.480 disponibles: bridge96 (4, saturado), R10 (252, pero 0.479/Orbitrap) y R68 (12 retiradas, al terminar). **INFERENCIA.** La masa con hipótesis de ion fija la fórmula; fragmentos y pérdidas no fijan posiciones. En clase 3 internet no puede hallar la estructura: lo útil es elegir análogo y edición correctos, que es el trabajo del generador. Registro por caso según EXTERNAL_EVIDENCE.txt l.142-158 (ion, fórmulas alternativas, padre, edición, evidencia a favor/en contra, top25 congelado antes de abrir respuestas).

## 8. Ideas para plata (detalle en el campo de ideas)

1. Terminar R68 y llevar la corrección carboxyl_CH3 como parche portable sobre la base del cierre.
2. R67C: 6 padres factibles por masa, mismo presupuesto.
3. Capa final consciente de novedad: sin bono documental para generadas cuando no hay soporte de biblioteca.
4. Final B diferenciada; alternativa: sin capas ajustadas al LB.
5. Rebase pre-autorizado y temprano.
6. Sondas de LB por canal.
7. Auditoría CPU de las reglas de azúcares y del tope de 60 productos brutos.