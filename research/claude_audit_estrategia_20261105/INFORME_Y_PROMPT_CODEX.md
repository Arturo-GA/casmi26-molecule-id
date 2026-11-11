> **SUSTITUIDO el 2026-11-05 ~19:45 UTC por `INFORME.md` y `PROMPT_CODEX.md`. No usar.**
> Contiene afirmaciones refutadas por la verificacion Opus 5.5: por ejemplo, que el gancho `_swap_to_ours` sirve para integrar R34 (falso: solo admite la arquitectura Sanpier) y que los nulos externos se deben a la fusion alpha .10 (falso como causa).

# Auditoría de la estrategia CASMI (2026-11-05)

**Procedencia, para que quede marcado:**
- Lectura de los documentos y cinco mapas de lectores, más cinco críticos con lentes distintas: agentes con **Claude Fable 5.1** (flujo `wf_b6060ae2-af4`).
- Comprobación directa de R61-C, R62, R63-C, R63-D, el cronograma R60–R69, la revisión crítica, las reglas de la competencia y el leaderboard, síntesis y este informe: **Claude Opus 5.5**.
- **NO completado:** la refutación adversarial (3 escépticos por hallazgo) y el crítico de integración fallaron por falta de créditos. Ningún hallazgo de los críticos fue refutado; simplemente **no están verificados**. Abajo se separan.
- Hallazgos brutos de los críticos: `criticos_fable51_sin_verificar.txt` en esta carpeta.

## 1. Verificado por lectura directa (Opus 5.5)

**V1. El test externo de "incremento sobre la base" no puede dar positivo por construcción.**
R63-C: la fusión fija R37 (RRF α=0,10) conserva el líder siempre, porque el margen mínimo de la base es 0,045 y la ventaja neural máxima es <0,025; 0 líderes cambiados en todos los brazos. Sin fusión, el componente corrige 2 errores de la base y dañaría 176 aciertos. R63-D (corriendo) hereda el mismo externo. Fuente: `experiments/r63_external_component_audit/REVIEWED_RESULTS.txt`, `experiments/r63_continuation_control/PROTOCOL.txt`.
→ Cambio: medir la integración con el mecanismo que sí movió el leaderboard, el ensamblado de dos scorers del 0.480 (`_swap_to_ours`, 0.5·z(público)+0.5·z(propio)), no con RRF α=0,10.

**V2. No existe ningún panel donde se pueda medir incremento sobre la base completa.**
El puente timsTOF de 96 está saturado: 92/96 Top1, 96/96 en contexto, y los pesos públicos finales vieron esas moléculas (`experiments/r62_full_base_difficulty/REVIEWED_RESULTS.txt`). El externo R10 es Orbitrap sin energía. El cronograma no programa construir uno.
→ Cambio: panel con checkpoints retenidos: enveda-180 ∩ validación de Sanpier ∩ fold de identidad k, con `best_validation_model.pt` y `fpnet_fold{k}.pt` (3 574–3 771 identidades por fold; diseño en `research/claude_parallel_r25_validation/VALIDACION_PROPUESTA.txt` §4). Gate antes de cualquier R64/R65: que la base en ese panel no sature (Top1 < 0,95).

**V3. Las capas finales de la base pierden en los dos paneles no públicos.**
Puente 96: congelado, V1 y V2 = 95/96 Top1; final 0.480 = 92/96 (tres líderes correctos sustituidos por el fragment check). R10 384: congelado 0,4322 frente a final 0,4215, IC95 de la diferencia [+0,0044, +0,0187]. En público suben (0,465 → 0,480), unas 2 moléculas de ~130.
→ La competencia permite **2 envíos finales** (`research/nist_update/COMPETITION.md` línea 121). Cubrir las dos hipótesis: uno 0.480 y otro congelado/V1 sobre el mismo ensamblado. `variant_v1` ya lo escribe nuestro kernel `submissions/public_base_0480_ensemble`.

**V4. La aritmética de la competencia no está en el plan.**
5-nov: 4 789 equipos; plata top ~239 en 0,480; bronce top ~478 en 0,480; 483 equipos empatados en 0,480 (desempate por fecha); 143 en ≥0,481; nosotros puesto 498 con 0,480 (base reproducida, sin componente propio). La frontera pública subió +0,057 en octubre y +0,004 en los últimos cinco días. Split público ~130 moléculas: una diferencia de 0,005 no se ve en el leaderboard; hay que creer una medición offline.
→ Cambio: fijar como objetivo explícito un margen que saque del montón en privado y una fecha tope de integración (sugerencia: congelar candidato el 5-dic, dejando 9 días para envío y respaldo).

**V5. El 0.481 público no es reproducible a ciegas:** busca archivos por patrón y declara tres dependencias sin nombre.

## 2. Hallazgos de los críticos (Fable 5.1), SIN verificar adversarialmente

Coherentes con V1–V4; tratarlos como hipótesis a comprobar:
- **H3:** R64/R65 gastarían 14–22 h de GPU en un codificador que en timsTOF, con candidatas idénticas, queda ~0,14 MRR por debajo de un solo scorer público retenido.
- **H4 (mejor esperanza por hora de GPU):** reentrenar scorers de arquitectura Sanpier con semillas/épocas distintas y ensamblarlos por el gancho `_swap_to_ours`; es lo que produjo el 0,479 → 0,480.
- **C1 (riesgo operativo):** el envío depende de la salida de un notebook ajeno (bgunshui; R61 v1 ya sufrió el rechazo de ese adjunto) y de 8 datasets de terceros sin versión fijada. Espejar en un dataset privado propio.
- **ROB-1:** la robustez medida (metadatos ausentes, R38/R39) no es la que pide el test; energía, aductos, masa y química de productos naturales no tienen medición.
- **ROB-2:** la ganancia del componente propio (+0,046 en outer4096) se concentraría en química sintética enveda-180 y sería nula en moléculas tipo producto natural, la química del test.
- **A3:** el leaderboard público es el único panel en dominio no saturado para la base completa y está casi sin usar (9 envíos de ~195 posibles).
- **VF-4:** toda la evidencia positiva propia vive en paneles preseleccionados, con respuesta presente por construcción y una sola semilla.

## 3. Plan prioritario sugerido

Asegurar (bajo riesgo): (1) espejar dependencias del 0.480 en dataset propio; (2) dejar listo el segundo envío final congelado/V1; (3) panel con checkpoints retenidos y gate de no saturación.
Apostar (investigación): (4) ensamblado de scorers por `_swap_to_ours` medido en ese panel antes que R64/R65; (5) medir la robustez en los ejes del test; (6) R64/R65 solo si (4) no aporta y el panel lo permite.

---

## Prompt para Codex (pegar tal cual)

Codex: auditoría independiente de tu estrategia (Claude; lectura y críticas con Fable 5.1, comprobación y síntesis con Opus 5.5; la refutación adversarial no se completó). No te resumo tu trabajo; solo lo que cambia.

1. Tu test externo de incremento no puede dar positivo: la fusión R37 α=0,10 conserva el líder por construcción (R63-C: margen ≥0,045 vs ventaja <0,025, 0 líderes cambiados). R63-D lo hereda. Mide la integración con el gancho de dos scorers del 0.480 (`_swap_to_ours`), que sí cambia líderes.
2. No tienes panel para medir incremento sobre la base: el puente 96 está saturado (92/96, 96/96). Construye enveda-180 ∩ validación Sanpier ∩ fold k con `best_validation_model.pt` + `fpnet_fold{k}.pt` (`research/claude_parallel_r25_validation/VALIDACION_PROPUESTA.txt` §4). Gate: Top1 de la base < 0,95 antes de invertir en R64/R65.
3. Las capas 0.465 → 0.480 pierden en los dos paneles no públicos (puente 96: 95 vs 92 Top1; R10: +0,0107 a favor del congelado). Hay 2 envíos finales: prepara uno congelado/V1 además del 0.480. `submissions/public_base_0480_ensemble` ya escribe `variant_v1`.
4. Competencia: 4 789 equipos, plata ~top 239 en 0,480, 483 empatados en 0,480, 143 en ≥0,481, nosotros 498. Fija margen objetivo y fecha de congelación (sugerencia 5-dic).
5. Sin verificar, compruébalo: ensamblar scorers Sanpier reentrenados con varias semillas puede rendir más por hora de GPU que R64/R65; la ganancia de tu componente podría estar en química sintética y no en productos naturales; tu robustez medida no cubre energía/aducto/masa del test; el envío depende de un adjunto ajeno (espéjalo).
6. No vuelvas a investigar: rejillas de mezcla sobre R10 con líder protegido; el 0.481 sin resolver sus tres dependencias.

Archivos: `research/claude_audit_estrategia_20261105/`.
