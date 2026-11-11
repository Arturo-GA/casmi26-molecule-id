# Auditoría de la estrategia CASMI: informe final (2026-11-05)

Sustituye a `INFORME_Y_PROMPT_CODEX.md`, el informe provisional de la primera corrida. Ese archivo tiene afirmaciones refutadas; no usarlo. El prompt para Codex está en `PROMPT_CODEX.md` y la evidencia completa de la corrida en `EVIDENCIA_FLUJO.json`.

## Procedencia: qué hizo cada modelo

| Parte | Modelo | Cuándo |
|---|---|---|
| 5 lectores: plan, ciclo, estado vivo, leaderboard, validación | Claude Fable 5.1 | 1.ª corrida, 5-nov (reutilizada de caché) |
| Críticos de validación, competencia, método ML, robustez y completitud | Claude Fable 5.1 | 1.ª corrida (reutilizados de caché) |
| Crítico de integración. Agrupado de 45 hallazgos en 18 afirmaciones. Refutación con 3 escépticos de lentes distintas por afirmación (54 verificaciones). Borrador, crítica de completitud y síntesis | **Claude Opus 5.5** | 2.ª corrida, terminó a las 19:34 UTC (14:34 en Perú) |
| Comprobaciones directas V1–V5 (antes de la corrida) y nueva comprobación a mano de las cifras clave (después) | **Claude Opus 5.5** | 5-nov |
| Contraste propio (§1) y edición de este informe y del prompt | **Claude Opus 5.5** | 5-nov, ~19:36–19:50 UTC |

Flujo `wf_b6060ae2-af4`: 69 agentes, 0 errores. La primera corrida perdió todos sus verificadores por falta de créditos. Ningún hallazgo quedó refutado en esa corrida: quedaron sin verificar y se verificaron en la segunda.

Etiquetas:
- **HECHO:** leído en el archivo citado.
- **HECHO-C:** calculado por un escéptico Opus 5.5 en solo lectura. Es reproducible, pero el cálculo no está archivado.
- **HIPÓTESIS:** inferencia o proyección.
- **LIMITACIÓN:** algo que no se pudo verificar.

**Comprobado a mano por Opus 5.5 después de la corrida** (coincide con los archivos):
- **El gancho `_swap_to_ours`** copia `model.py`, `features.py` y `config.json` del bundle público y de lo nuestro solo toma `final_model.pt`. Carga `SpectrumCandidateModel` con `model.load_state_dict(ck['state_dict'])` (notebook 0.480, celdas 11 y 14).
- **R50 en las 312 consultas timsTOF de R49:** Sanpier retenido da MRR .6340 y Top1 .5160; R34 propio da .4940 y .3205 (`experiments/r50_public_measurement_utility/RESULTS.json`).
- **R10-384:** final .4215; congelado .4322 (+.0107, IC [+.0044, +.0187]); V1 .4343 (+.0128, IC [+.0072, +.0196]). El Top1 es 132 en todas (`research/review_20261102/external/exp3_pretest/exp3_pretest_RESULTS.md`).
- **Reserva externa:** 951 identidades nuevas, de las cuales 480 están selladas (R21 256 + R22 224) (`experiments/r21_signal_confirmation_gpu_v2/PROTOCOL.txt`).
- **Traslados nulos o negativos:**
  - R37 probó α 0, .05, .1, .2, .35 y .5 (`experiments/r37_strong_base_transfer/REVIEWED_RESULTS.txt`).
  - R59B da −.007258 (STATUS l.451).
  - R63-C da masa−R34 +.000132 y dañaría 176/177 líderes correctos (`experiments/r63_external_component_audit/REVIEWED_RESULTS.txt`).
- **Estado a las 19:36 UTC:** la última entrada de STATUS es R65-F REVIEW PASS (19:10). R65-G está diseñado y no lanzado. No hay ningún proceso activo.

## 0. Para Arturo, en un minuto

- **Dónde estamos.** Puesto 498 de 4789, con 0.480, dentro de un montón de 483 equipos empatados. Hoy la plata cae en ese mismo 0.480 (puesto 239). Nada propio ha mejorado todavía la base pública: el mejor traslado medido es +0.0004.
- **Qué hace falta para plata al cierre.** ≈+0.010 en el privado, es decir, unas 3 moléculas de ~270 que pasen a primer puesto. Tiene que ser sobre la mejor base pública del cierre, no sobre la de hoy. La línea pública de plata al 14-dic probablemente quede entre 0.481 y 0.51, con valor central ≈0.490 (HIPÓTESIS).
- **Qué cambia en el plan de Codex:**
  1. Antes de gastar más GPU (R65-G, R64), una prueba de minutos en CPU. Pregunta: ¿la mezcla de nuestro modelo con el scorer público supera al scorer público solo, en el único panel timsTOF no saturado (R49-312)? Hoy nuestro modelo solo da .494 y el público .634.
  2. Separar ASEGURAR de APOSTAR. ASEGURAR es un kernel de envío blindado y un rebase preparado para copiar en horas cualquier base pública mejor. La segunda final debe ser distinta del montón: la misma base sin las capas ajustadas al LB público.
  3. Nombrar ya el panel de confirmación final. El único externo libre es R21+R22, y decidir si se usa te corresponde a ti.
  4. Corte duro: el 30-nov entra el último componente nuevo y el 7-dic el último rebase.
- **Decisiones que te tocan:**
  - (a) Si das autorización permanente para copiar y enviar en horas una base pública nueva, con gates fijos.
  - (b) Si R21+R22 pasa a ser el panel de confirmación final.
  - (c) Si se descarga `pool_popularity.csv` (180 MB) para medir el 0.480 completo en R10.
  - (d) Si se espejan en un dataset privado propio los pesos del segundo scorer del 0.480.
- **Probabilidad de plata.** No está calculada; con lo medido hoy, es baja. La vía más barata no es un modelo nuevo sino operativa: copiar pronto y tener una segunda final diferenciada.

## 1. Contraste de Opus 5.5 con la síntesis

### 1.1 Correcciones a mi lectura previa (V1–V5)

- **V1 queda refutada en parte (A05).** Atribuí los nulos externos a la fusión con α .10, y eso es falso como causa. R37 probó α hasta .50, R52 usa α = 1 y R63-C sin fusión también da nulo. Sigue en pie algo más estrecho: una prueba externa con α .10 solo comprueba que no hay daño y no puede evaluar si se corrigen líderes. Es la prueba que planea usar R65-G.
- **Mi recomendación de medir la integración con `_swap_to_ours` no sirve para R34 (A15).** El gancho solo admite pesos de la arquitectura y la configuración de Sanpier. Escribí lo contrario en `submissions/public_base_0480_ensemble/PROTOCOL.txt` (veredicto 4) y en STATUS l.277; dejo la corrección al final de STATUS. Integrar R34 exige portar `SpectrumFoundation`, con el patrón de R29.
- **V2 se mantiene, con matiz (A08, A09).** No hay ≥2300 identidades externas libres: quedan ≤471 tras R21/R22. Sí existe un panel timsTOF no saturado a nivel de componente: R49-312 con Sanpier retenido. En la práctica, mi propuesta de enveda-180 ∩ validación de Sanpier ∩ fold k es ese panel.
- **V3 se mantiene, con severidad media (A01, A02).** En R10 la diferencia está en los puestos 2–25, porque el Top1 es 132 en todas las variantes. En bridge96 se reduce a 3 líderes en un panel saturado. Sirve como cobertura, no como mejora demostrada.
- **V4 y V5 se mantienen** (A03, A04, A16).

### 1.2 Lo que añado

Estos puntos son de Opus 5.5 y no pasaron por los escépticos. Son HIPÓTESIS salvo donde se indica.

1. **La carrera dentro del montón es una palanca de plata.**
   - HECHO: hoy la línea de plata cae dentro del montón de 0.480 (puestos 144–626). Quedamos 355.º de 483 porque copiamos tarde.
   - Si al cierre la línea vuelve a caer dentro de un montón de copias idénticas, esas copias empatan también en el privado y gana la más temprana. Es la regla estándar de Kaggle, sin verificar en local, y no aplica a copias con decimales distintos por los time guards.
   - Consecuencias:
     - vigilar los notebooks públicos a diario durante las últimas tres semanas, no dos veces por semana;
     - dejar un procedimiento de rebase pre-autorizado por Arturo con gates fijos: pins por hash, push en modo muestra con los sha reproducidos y CSV válido. En los rebases anteriores la demora fue la espera de la decisión, no el trabajo (STATUS l.268–280).
2. **La final B se re-deriva sobre la base del cierre; no se congela en el 0.480 de hoy.**
   - La regla general es: la base del cierre sin las capas elegidas sobre el LB público.
   - Hay que preparar un script que produzca esa variante a partir de cualquier base del linaje y que pruebe que difiere del montón solo en esas capas.
3. **Techo de los reordenadores.**
   - HECHO (R37 en R10-384): Top1 132 y recall@25 251. De los 252 errores, 133 no tienen la respuesta entre las 25, y ningún reordenador puede arreglarlos. Los otros 119 sí se pueden corregir cambiando el orden.
   - El cribado en R49-312 debería reportar la misma partición, para que la meta quede expresada en moléculas corregibles.
4. **Si el cribado H3 falla, hay una segunda apuesta compatible con el gancho actual.**
   - La apuesta: un ensamble de K ≥ 3 scorers Sanpier entrenados con el mismo holdout que deja fuera las 312, medido en R49-312 contra el Sanpier retenido.
   - Entra por `_swap_to_ours`, ampliado a K bundles, sin portar ninguna arquitectura.
   - Coste: ~5 h de T4 por semilla, según el holdout del entrenador de bgunshui. Es HIPÓTESIS, no está medido.
   - Los escépticos no la refutaron como falsa: la dejaron como no medida y de prioridad baja (A17). El caso 0.472→0.453 corresponde al modelo largo de Özer, que es otro modelo.
5. **El cuello es la decisión, no la cuota.**
   - Codex encadena los pilotos R65-C…G con gates relativos a su propio modelo. Cada uno pasa sus comprobaciones internas, pero ninguno se mide donde se puntúa.
   - Sin un gate en dominio contra el scorer público, la serie R65 puede seguir indefinidamente con resultados PASS sin mover el LB.

### 1.3 Dónde discrepo de la síntesis

- **La regla «si bgunshui no tiene código público, la final A pasa a 0.479».** Como regla automática me parece excesiva:
  - el código del entrenador está archivado en local (`research/review_20261103/alexchilton_0480/bgunshui_casmi26-scorer-train-public.py`) y usa solo el train oficial;
  - el riesgo operativo es otro: que el adjunto ajeno desaparezca o cambie antes del rerun.

  Propuesta: fijar por hash la salida del segundo scorer y espejarla en un dataset privado propio. Crear el dataset requiere el pedido de Arturo.
- **Sobre el resto no tengo discrepancias.** Comparto en especial tres puntos: R10 y bridge96 se registran pero no bloquean un rebase; la evaluación III es una regla de parada fuera de dominio, no un predictor del LB; y outer4096 cuenta como desarrollo ya observado.

---

# Parte 2. Informe de la corrida verificada (síntesis Opus 5.5)

## Resumen

1. **Posición.** Estamos en el puesto 498 de 4789, con 0.480. Es la posición 355 dentro de un montón de 483 equipos empatados en 0.480. Hoy la plata está en 0.480, en el puesto 239. Los dos envíos que tenemos reproducen notebooks ajenos, y ambos ledgers dicen `demonstrates_improvement=false`.
2. **Robustez: no está demostrada donde se puntúa.**
   - El componente propio gana en desarrollo propio: R63-B +0.046; R65-B/F con MRR ≈.423 frente a .383.
   - Esa ganancia se concentra en timsTOF de 245–460 Da, con la respuesta siempre presente por catálogo.
   - Sobre la base pública, todos los traslados dan nulo: R37, R39, R48, R52, R63-B/C/D y R65-B/C/E/F. R59B da negativo: −.007258, IC95 [−.012164, −.002090].
3. **Plata: con lo medido no hay ninguna ruta demostrada.**
   - Una copia tardía no tiene ventaja en el privado.
   - Hace falta ≳+0.010 en el privado sobre la base del montón que contenga la línea de plata al cierre.
   - El mejor traslado propio medido es +0.0004 (R63-B).
   - HIPÓTESIS: la probabilidad de plata es baja; no se ha calculado.
4. **El cuello no es la cuota (≈167–197 h de T4 hasta el cierre, HIPÓTESIS).** Falta una regla de decisión anclada al test y un panel en dominio, no saturado, donde medir la base completa.
5. **Recomendación: separar dos bloques.**
   - ASEGURAR: rebase listo para copiar en horas, segunda final con regla escrita, kernel blindado y procedencia.
   - APOSTAR: primero, un cribado de minutos de CPU sobre R49-312. R65-G queda en pausa hasta tenerlo. Corte duro el 30-nov.

## Qué corre ahora y qué plan se audita

**HECHO** (`experiments/STATUS.txt` l.550, 19:10 UTC), R65-F REVIEW PASS:
- MRR outer: inicial .423191; P .401523; M .413010; K .422537.
- M−P: +.011488, IC [.004719, .018062].
- K−inicial: −.000653, IC [−.005426, +.004347]. No supera el margen de no inferioridad de .002.
- Pares K−inicial: +.004015, el IC cruza 0. Close20: K acierta 2 y el inicial 3.
- Externo no establecido.

Antes de eso, R65-E (18:15) salió negativo (U−inicial −.021668) y R63-D (15:12) dio M−L +.009992, IC [.006709, .013271], en outer4096, con +.000629 en el externo (el IC cruza 0). No hay ningún proceso activo.

El siguiente paso de Codex es R65-G (`docs/SIGUIENTE_PILOTO_R65G_20261105.txt`; capa local frente a global; diseñado y NO lanzado). Sus gates son relativos a su propio modelo (L−G, no inferioridad .002) más un «Panel externo 512 con fusión fija».

**Plan auditado:** `docs/REVISION_CRITICA_ARQUITECTURA_Y_CRONOGRAMA_20261104.txt`, que prevalece sobre `docs/CRONOGRAMA_ARQUITECTURA_R60_R69_20261104.txt`, y `docs/CRONOGRAMA_PLATA_20261101.txt` para diciembre.

**LIMITACIÓN:** los lectores tomaron su contexto hacia las 13:37 UTC. Lo posterior viene de los escépticos y de la lectura directa de STATUS y del documento de R65-G.

## Aritmética de la competencia

**HECHO** (STATUS l.491; CSV del leaderboard del 5-nov a las 13:03 UTC):
- 4789 equipos.
- Líneas de medalla: oro en el puesto 19–20 (0.486); plata en el 239 (0.480); bronce en el 478 (0.480).
- 143 equipos con ≥0.481: 76 en 0.481 exacto y 67 con ≥0.482.
- Montón de 0.480: 483 equipos (puestos 144–626). Montón de 0.479: 246 equipos (puestos 627–872).
- Ritmos: los equipos con ≥0.481 pasaron de 77 a 143 entre el 3 y el 5-nov (≈39 al día); el total crece ≈70 equipos al día.

**Desempate.** HECHO: STATUS dice que gana el envío más temprano. HECHO-C: 6 equipos cuyo último envío es anterior al nuestro están por debajo de nosotros, mientras que los 12 equipos del montón con un solo envío aparecen en orden cronológico. HIPÓTESIS: las copias exactas empatan y se ordenan por la fecha del mejor envío. El montón no es homogéneo: hay decimales ocultos y variaciones de ±0.002 entre corridas por los time guards (`research/review_20261101/ANALISIS.txt:53`). Consecuencia práctica: si aparece una base pública nueva, hay que copiarla en horas.

**Ruido del público.** Son ~124–133 moléculas (31–33 % del test):
- Un fallo que pasa a puesto 1 vale ≈0.0075–0.0081; un 2→1 vale ≈0.0038–0.0040.
- Si se mantienen los mismos 25 candidatos, el cambio máximo por molécula es 25→1, que vale ≈0.0074.
- SE de una diferencia no pareada: ≈0.016 (`docs/VALIDATION.md` §4). SE pareado entre reordenamientos: ≈0.005 (HIPÓTESIS, a partir del IC de R10).

**Privado.** Son ~270 moléculas: un fallo→1 vale 0.0037, un 2→1 vale 0.0019, y el SE de una diferencia es ≈0.011.

**Finales.** HECHO: hay 2 (`research/nist_update/COMPETITION.md`). LIMITACIÓN: que cuente el mejor privado de las dos es la regla estándar de Kaggle, pero no está verificada en local. Sin selección manual, Kaggle elegiría por público: el 0.480 y el 0.479, que son dos copias.

**Proyección** (HIPÓTESIS; supuestos explícitos):
- Equipos al cierre: 4789 + 39 días × 40–70 = 6400–7500. La plata quedaría en el puesto ~320–375.
- Paso de la línea a 0.481: faltan 96 equipos (239−143). Si siguen entrando ≈39 por día con ≥0.481 y el puesto de plata avanza ≈3.5 por día, eso ocurre en ≈3 días, hacia el 8-nov.
- Línea al cierre: la línea pública ha seguido al mejor notebook público reproducible con 1–3 días de retraso. Solo hay dos observaciones, y la fecha de publicación del 0.480 viene de una consulta en vivo que no quedó archivada. La frontera pública subió +0.036 en 15 días, +0.021 en 9 y +0.005 en 6 (≈0.0024 → 0.0023 → 0.0008 por día). Tres escenarios:
  - Estancamiento: 0.481–0.482.
  - Ritmo que se reduce a la mitad cada ~10 días: +≈0.010, es decir ≈0.490. Es coherente con el puesto 20, que pasó de 0.483 a 0.486 en 4 días.
  - Ritmo de la última semana sostenido: ≈0.505–0.51.
- Intervalo de trabajo: 0.481–0.51, con valor central ≈0.490. Es la línea pública; la medalla se decide en el privado.
- El rango 0.486–0.505 de la primera corrida no tenía derivación y queda retirado.

**Consecuencia.** El objetivo operativo es ≳+0.010 en el privado (≈3 fallos que pasan a puesto 1, o ≈5 movimientos 2→1) sobre la base del montón al cierre. Un componente montado sobre una base vieja tiene que cubrir, además, la diferencia entre bases.

## Hipótesis del plan que conviene cambiar

### H1. «La base de envío es fija» → base cambiable y copia rápida (A04, A16, A03)

**Evidencia:**
- HECHO: los rebases a 0.479 y 0.480 tardaron ~1–2 h una vez autorizados (STATUS l.268–280). Las demoras fueron espera de decisión.
- HECHO: el plan no define disparador, cuota ni fecha para cambiar la base de envío. Fija el comparador (REVISION l.365) y R67 dice «comparación adicional».
- HECHO: el kernel de envío (`submissions/public_base_0480_ensemble/kernel-metadata.json`) toma `kernel_sources` de bgunshui sin versión y sin `docker_image`. Usa 7 datasets de terceros, la rueda y 1 propio. `_find_bundle_safe` cae a un bundle sin pin. `second_bundle_sha256` solo se registra (`kernel_template.py` 155–166).
- HECHO: Kaggle rechazó esa fuente al subir R61 v1 (4-nov 23:19; `experiments/r61_full_base_contract/push_receipt.log`), aunque el push en modo muestra sí se aceptó. HIPÓTESIS: un rerun completo fallaría la aserción `ensemble_applied` y daría ERROR. La causa del rechazo no consta.
- HECHO: el 0.480 ya puntuado no está afectado; R48 recuperó c08d2101.
- HECHO: el 0.481 de heliosli es la base 0.477 más unos overlays que se omiten si faltan sus datasets.

**Estado:** verificada; severidad media.

**Cambio:**
- Preconstruir el rebase con la lógica de pins de `experiments/r61_full_base_bridge96/upload/public_adapter.py`: `SECOND_SHA`, `kernel_sources []` y aserción de sha.
- No reutilizar el adaptador entero: reemplaza test.parquet, enmascara referencias y fuerza IS_RERUN.

**Gate:**
- Dependencias públicas nombradas y fijadas por hash.
- Un push en modo muestra que reproduzca los sha de `neural_public`, `neural_ours` y `ours_bundle` y afirme que neural_ours ≠ neural_public.
- R10 y bridge96 se registran pero no bloquean: castigan las capas ajustadas al LB, y como gate frenarían cualquier copia.
- No vale «+0.002 público».
- Último rebase: 7-dic.

### H2. «La segunda final se decide en diciembre» → regla P1 hoy (A01, A02, A07)

**Evidencia:**
- HECHO (`research/review_20261102/external/exp3_pretest/exp3_pretest_RESULTS.md`; R10-384; 0.479 con solo Sanpier):
  - final .4215;
  - congelado .4322 (+.0107, IC [+.0044, +.0187]);
  - V1 .4343 (+.0128, IC [+.0072, +.0196]);
  - Top1 132 en las tres.
  - La pérdida viene de w_mid .75 y del prior; el fragment check aporta 0.
- HECHO (`experiments/r62_full_base_difficulty/`): congelado, V1, V2 y CUSTOM dan 95/96, y el final da 92/96. La diferencia son 3 cambios de líder del fragment check en un panel saturado (p≈0.25).
- HECHO: en el LB público el linaje sube capa a capa con pesos elegidos sobre ese mismo LB. V1 figura con 0.466: un solo scorer, cifra declarada por terceros y quizá en la escala previa al recálculo.
- HECHO: R48 mide CUSTOM-ensamble en R10-512: .4418. HECHO-C: el congelado en esos 512 da .4447.
- LIMITACIÓN: V1-ensamble y el 0.480 completo no están medidos en R10. `variant_v1.csv` solo se escribe en el rerun completo y nunca se ha observado. Si falla, el try/except envía `base_stack`.

**Estado:** sobrevive como cobertura, con severidad media. {0.480, V1} solo domina a {0.480} sola.

**Cambio:** escribir P1 hoy. Es la regla del propio proyecto (REVISION l.285; CRONOGRAMA_PLATA, «no por LB solo»).
- Final A: la mejor base reproducible.
- Final B: el candidato propio si pasa la evaluación III; si no, una variante de cobertura elegida fuera del LB. Las dos candidatas son V1-ensamble y «0.480 sin sustitución de líder del fragment check» (−3 Top1 en bridge96, 0 en R10).
- La variante hay que enviarla una vez para que se pueda seleccionar. Su LB se registra como LB_pred (≈0.466–0.470, HIPÓTESIS) frente al real; no decide.

**Gate:**
- Medir en CPU con las cachés de R48: V1-ens, congelado y CUSTOM-ens.
- Adoptar la variante con IC95>0 frente a CUSTOM-ens, y frente al 0.480 final cuando exista el replay (A18).
- bridge96 no informa, porque está saturado.
- En el fork, que el fallo de la variante sea fatal (ERROR).

### H3. «Los gates internos bastan para R64/R65/R65-G» → gate de entrada en dominio (A09, A10)

**Evidencia:**
- HECHO (`experiments/r50_public_measurement_utility/RESULTS.json`): en las 312 consultas timsTOF de R49, Sanpier retenido da .6340/.5160 y R34+masa16 da .4940/.3205. Ninguna variante R63 o R65 se ha puntuado ahí.
- HECHO-C: las claves de las 312 coinciden con los `outer_scores` de R63/R65 (66 361 identidades). El orden es distinto, así que hay que unir por clave.
- HECHO (`experiments/r49_tims_public_reliability/REVIEWED_RESULTS.txt`): Sanpier expuesto da .638 frente a .634 del retenido. El panel no satura porque es un solo scorer sobre un pool amplio, no por la retención. bridge96 ⊂ 312 y satura con la base completa.
- HECHO-C: las 312 respuestas son solo de train, y el 30.7 % de las candidatas son solo de COCONUT.
- HECHO (R65-C): P−encoder +.0336; Q−encoder +.0413; Q−P +.0077, IC [.0046, .0108]. El propio R65-C dice que no es una descomposición causal.
- LIMITACIÓN: las 312 ⊂ outer4096, el panel con el que se eligieron R63 y Q65065. El holdout de Sanpier es por identidad, no por esqueleto.

**Estado:** verificada. Es una condición necesaria débil, a nivel de componente.

**Cambio:** antes de cualquier uso de GPU, R65-G incluido, hacer un cribado preinscrito en CPU.
- Brazos: (a) Sanpier retenido; (b) 0.5·z(Sanpier) + 0.5·z(Q6506x), con las 3 inicializaciones.
- Controles: Sanpier + prior P; el propio componente permutado dentro de cada consulta; Sanpier + masa16.
- Estratos: esqueleto visto o no visto por Sanpier, y procedencia de la candidata.
- Política de vistas declarada: el propio usa 2 vistas y Sanpier 2–6. Añadir un brazo secundario con las vistas igualadas.
- Contar líderes corregidos y dañados.

**Gate:**
- (b)−(a) con IC95 por esqueleto (2000 réplicas) > 0.
- ΔTop1 ≥ −0.01.
- (b) supera a los controles de prior y de masa.
- Signo ≥ 0 en las 3 inicializaciones.
- Con un semiancho de ±0.018, el efecto detectable con potencia del 80 % es ≈0.025.
- Si falla: no apoya w = 0.5, o queda inconcluso. En ambos casos R64/R65/R65-G no reciben GPU como vía a plata sin otro gate preinscrito en dominio.
- Si pasa: solo justifica portar el componente (H5), no enviarlo.

### H4. «La reserva se abre en R68» → nombrar ya el panel de la evaluación III (A08)

**Evidencia:**
- HECHO: los paneles de train saturan con pesos expuestos: bridge96 92/96 y R23 98/100; el congelado da 95/96. R29 dio 12/12 con dos checkpoints retenidos, pero con n = 12 (IC95 del Top1 [0.735, 1]).
- HECHO (`experiments/r21_signal_confirmation_gpu_v2/`): el inventario filtrado de Zenodo da 951 identidades nuevas. De ellas, 480 están selladas: R21 (256) y R22 (224, disjunto de R10 por esqueleto). Quedan ≤471.
- HECHO-C: de las 678 «TOF», ~122 pasan los filtros de R10 y ~50 tienen solo espectros TOF. No hay timsTOF externo.

**Estado:** verificada con corrección: no hay ≥2300 identidades libres.

**Cambio:**
- Que Arturo decida si reasigna R21+R22 a la evaluación III, como mínimo las 352 consultas disjuntas de R10, con una enmienda preinscrita antes de abrirlas.
- Declararlo fuera de dominio: sirve como regla de parada, no para predecir el LB.
- R27 fold0 solo sirve si se demuestra B0 < 0.95 con ≥256 consultas.
- R32-1024 viene de train y está expuesta para la base: solo sirve para confirmar el componente aislado.

**Gate:**
- ΔMRR ≥ +0.015 y límite inferior del IC95 por esqueleto > 0.
- Para reordenamientos (SD 0.04–0.07), el semiancho es 0.003–0.007. Si el candidato cambia líderes (SD ≈0.14, n≈352), el semiancho es ≈0.015 y hace falta un efecto real de ≈+0.025–0.03.
- Coste: la base 0.480 tardó ≈49 s por consulta en R61-C; R21 v2 tardó 2h57m para 480 consultas. Estimación: ≈3–6 h de T4.

### H5. «R34 entra por `_swap_to_ours`» → portar la inferencia (A15)

**Evidencia:**
- HECHO: el gancho (notebook 0.480, celdas JSON 14 y 11) carga `SpectrumCandidateModel` con `load_state_dict(ck['state_dict'])` estricto y usa model, features y config del bundle público. R34/R63 es un `SpectrumFoundation` guardado bajo `'model'`.
- HECHO: PROTOCOL §VEREDICTO 4 y STATUS l.277 dicen lo contrario.
- HECHO: ningún kernel ejecuta `SpectrumFoundation`. `r37_strong_base_transfer/prepare.py` solo conoce 4 aductos y exige `len(ce)==0`.
- HECHO: un fallo total del componente da ERROR (`kernel_template.py` 285–290), pero un fallo por molécula pasa en silencio: el AND de neural_ok devuelve el orden congelado.
- HECHO: R29 ya ejecutó un modelo propio dentro del pipeline completo en Kaggle, con paridad 7.37e-8.

**Cambio (solo si pasa H3):** portar siguiendo el patrón de R29.
- Calcular own_scores por espectro sobre las 1213 filas visibles, fuera del gating.
- Si el componente falla en una molécula, usar el z público; nunca el AND.
- Mezclar solo en neural_score: neural_cos y neural_fp tienen umbrales en escala Sanpier.
- Aserciones que fuercen ERROR: own_ok ≥ 0.95; valores finitos; sha del checkpoint; correlación de rangos propio/público < 0.99; tiempo < 6.5 h; filas distintas del control dentro de [1, N_max].

**Gate:**
- Paridad local/kernel: |Δlogit| < .01.
- Envío de integración nula (peso 0), con una aserción dentro del mismo rerun de que el CSV coincide con el del control.
- No exigir un «0.480 exacto» en el LB.

### H6. «El test visible describe al oculto» → declarar el dominio no cubierto (A12, A13)

**Evidencia:**
- HECHO: el visible es un placeholder de enveda-180 (245–460 m/z, 7 aductos sin H2O).
- HECHO: el oculto tiene ~1500 espectros, 157–1159 Da y 10 aductos, 3 de ellos con pérdida de agua (`docs/FORUM.md` 24–27; `COMPETITION.md` 57–64).
- HECHO: solo el oculto lleva la corrección de masa del electrón, −0.000548 Da (`research/review_20261101/topic_748882_full.json`).
- HECHO: STATUS l.274/310 lo describen mal.
- HECHO-C:
  - el fit tiene 0 espectros timsTOF con pérdida de agua;
  - el precursor timsTOF del fit tiene p99 de 429 m/z;
  - el filtro de ppm toca 1 de 1 154 969 filas timsTOF;
  - R63-B gana en timsTOF +.0528, IC [.047, .059];
  - por encima de 460 Da da +.0054 con un IC que cruza 0, pero 228 de esas 230 consultas no son timsTOF.
- HECHO: R63-B es una sola semilla. R63-D, con la misma semilla y 8 rivales, da ≈+0.017 frente al congelado (STATUS 15:12): la magnitud depende del número de rivales. outer4096 se reutilizó de forma adaptativa de R34 a R65.

**Estado:** verificada; severidad baja-media. No afecta al 0.480 ya puntuado.

**Cambio:**
- Añadir una entrada nueva en STATUS que corrija la descripción del oculto.
- Estrato primario: timsTOF 245–460.
- Por encima de 460 Da y con pérdida de agua: «sin evidencia».
- Para la evaluación, usar pools sin la respuesta forzada.
- Si se integra el componente: armonizar la corrección del electrón y excluir las vistas con pérdida de agua cuando la molécula tenga otras. Ocultar el instrumento cuesta −.245 (R38).

**Gate:** aplicar el componente solo dentro del rango timsTOF entrenado, salvo que np-examples muestre un efecto ≥0 por banda de masa (decide Arturo).

### H7. «La plata no se mide» → capa de competencia (A03)

**Evidencia:**
- HECHO: los 4 documentos de R40–R69 no mencionan el privado ni los empates. `architecture_roadmap_20261104.json` declara `medal_probability_estimated: false`.
- HECHO: REVISION retiró el gate de 0.005. El criterio que se aplica es IC95>0 en desarrollo ya observado.

**Cambio:** un documento con:
- el objetivo en moléculas del privado;
- final A segura y final B diferenciada;
- selección manual registrada;
- ledger LB_pred;
- vigilancia de bases públicas dos veces por semana;
- corte el 30-nov.

**Gate:** si el 7-dic la final B tiene el mismo privado esperado que el montón, el objetivo de plata fracasó; el tiempo restante va a ASEGURAR.

## Puntos que nadie revisó

1. **Calibración del líder** (VALIDATION §7; A07, severidad baja). HECHO-C: el techo de un intercambio 1↔2 en R10-384 es 26/384, equivalente a +0.034. El AUC del margen R63 es .47–.49. Las sustituciones de líder ya medidas son negativas: w_top .5 cuesta −19 Top1; el fragment check da 0 en R10 y −3 en bridge96. Solo sirve como chequeo de futilidad en CPU sobre R10-512.
2. **Sondas §6 y ledger LB_pred §5.** Nunca se hicieron. HIPÓTESIS: los reruns de envío no descuentan cuota de GPU, porque la cuota pasó de 20.50 h a 19.26 h con dos reruns completos de por medio. Cada sonda cuesta ≈0.5 h de T4 y 4–6 h de reloj. Umbral: ≥0.012 público.
3. **Procedencia por activo** (`research/review_20261101/ANALISIS.txt` 56–57).
   - Riesgo vivo: activos sin código de entrenamiento (hilos 754292 y 753662) y si el entrenador de bgunshui sigue siendo público. NC dejó de ser un riesgo (hilo 750330).
   - El inventario v43 tiene 593 entradas: 590 de dmitriigluzdov, de las cuales 81 son solo head/tail, y no incluye sanpier ni la rueda.
4. **El 0.480 completo frente al 0.479 en R10** (A18, sobrevive con matiz). HECHO: `whole_0480_stack_executed=false`.
   - Para medirlo hacen falta `pool_popularity.csv` (180 875 134 bytes, no está en local), los espectros efectivos y recalcular el fragment check sobre V2.
   - Gate: reproducir fila a fila el sha256 del final de R10 (bcaeed60…, HECHO-C). Si la versión del prior no coincide, el resultado es inconcluso.
   - No supone un ahorro nuevo: el pase de motores lleva ≈3.5 h por cada 512 consultas. Su valor es cerrar la puerta (a) de H2.
5. **Reglas sin verificar:** el desempate, la de mejor de las dos finales y el docker. `kernels pull -m` da el docker del commit, que no tiene por qué ser el del rerun.
6. **timsTOF con pérdida de agua y por encima de 460 Da:** ningún panel tiene evidencia.

## Lo que se descartó

- **A05: «los nulos externos se deben a α .10». Falso.**
  - Con α .10 quedan fijos 2 puestos, no 3.
  - R37 ya probó α .20, .35 y .50, incluida la variante restringida a la fórmula. Dañó líderes: fp con α .50 corrigió 0 y dañó 27 en la calibración.
  - R52 usa α = 1, y R63-C sin fusión también da nulo (+.000132).
  - Lo que sí sigue en pie: una prueba externa con α .10, como la que prevé R65-G, solo comprueba que no hay daño. No evalúa la corrección de líderes.
- **A06: «el gancho de dos scorers no mueve líderes». Falso.**
  - Los mueve a través del fragment check, que lee neural_score, neural_cos y neural_fp del ensamble.
  - HECHO-C: un cambio dañino en bridge96 solo pasa la compuerta con el ensamble (nmargin .2406 frente a .0885).
  - En R10 cambió 1 líder (183→182, R48).
- **A11: «R10 sobrestima la pérdida por recuperación». Refutada.**
  - R10 se parece a la clase 2: 481 de 512 respuestas están en PubChem (R55).
  - Con las mezclas de clases plausibles, probablemente la subestima.
  - HECHO-C: sin timsTOF y sin energía, la ganancia propia no está establecida.
- **A17: «más épocas o más semillas de Sanpier como palanca prioritaria». No está medido limpiamente y no es prioridad.**
  - El diagnóstico 0.484→0.718 del modelo largo de Özer no se trasladó: el LB pasó de 0.472 a 0.453 (`research/review_20261029/alex/source.txt:930`).
  - El 0.480 añade un Sanpier configurado a 80 épocas y gana +0.001, que es ruido.
  - HECHO-C: c08d2101 lleva epoch = 52 según pickletools.
  - Un ensamble de K≥3 semillas queda como hipótesis de baja prioridad.
- **Correcciones a otras afirmaciones:**
  - El rechazo de bgunshui ocurrió en R61 v1, no en el kernel que se envió.
  - Un fallo total del segundo scorer da ERROR, no un 0.480 silencioso.
  - Reevaluar sin el filtro de ppm no cambia nada en timsTOF.

## Plan para 39 días (ordenado por esperanza de plata por hora de GPU)

| Tope | Acción | Bloque | Coste | Gate / parada |
|---|---|---|---|---|
| 6-nov | Capa de competencia (H7, P1); entrada en STATUS sobre el oculto y sobre el gancho; R65-G en pausa | ASEGURAR | 0 | Sin este documento no hay envío nuevo |
| 6-nov | Cribado H3 en R49-312 | APOSTAR | minutos de CPU | Si falla, ni R64/R65/R65-G como vía a plata |
| 7-nov | H2 en R10 (V1-ens, congelado, CUSTOM-ens, sin líder del fragment check) y futilidad de A07 | ASEGURAR | CPU | Fija la cobertura |
| 8-nov | Procedencia en solo lectura, tabla por activo, rebase preconstruido | ASEGURAR | 0 | Si bgunshui no tiene código público, la final A pasa a 0.479 o a otra base con código |
| 12-nov* | Push en modo muestra del kernel blindado y del fork de cobertura; un envío no final de la cobertura | ASEGURAR | ≈0.5 h de T4, 4–6 h de reloj, 1 envío | Paridad de sha; LB_pred registrado |
| 18-nov* | Si H3 pasó: portar SpectrumFoundation y enviar integración nula; Arturo decide sobre R21+R22 | APOSTAR | ≈1 día de CPU, ≈1 h de T4 | Paridad; CSV = control |
| 25-nov* | Evaluación III | APOSTAR | 3–6 h de T4 | ΔMRR ≥+0.015 e IC95>0 |
| 30-nov | Último estreno de un componente | — | — | Si nada pasó, la final B es la cobertura |
| hasta 7-dic | Vigilar bases públicas y copiarlas en horas | ASEGURAR | ≈0.5 h de T4 por rebase | Gate de H1 |
| 1–7 dic | Congelar; último rebase y límite de fusión de equipos el 7-dic | ASEGURAR | — | — |
| 8–13 dic | Ensayo y selección manual registrada; nada nuevo en las últimas 48 h | ASEGURAR | — | A = copia segura, B = diferenciada |

\* Con autorización de Arturo.

R64, R65-G, R69, maestro-alumno y RL solo entran si sobra calendario y con una estimación escrita de «moléculas afectables × fracción de su clase».

## Cómo medir la robustez de verdad para ESTE test

1. El estrato primario es timsTOF 245–460. El resto se reporta como «sin evidencia», no como «sin efecto».
2. Medir en el punto de integración:
   - fusión con Sanpier retenido en R49-312: es en dominio y a nivel de componente, declarando que las 312 ⊂ outer4096;
   - base completa en R21/R22: es fuera de dominio y sirve como regla de parada.
3. Contar líderes corregidos frente a dañados, además del ΔMRR.
4. Controles obligatorios: masa, prior P y evidencia permutada. Usar ≥3 semillas, porque R63-B es una sola.
5. Fijar la potencia antes y expresarla en moléculas: SD 0.04–0.07 para reordenamientos y ≈0.14 cuando cambian líderes.
6. Tratar outer4096 como desarrollo observado y reutilizado. La confirmación del componente aislado se hace una sola vez en R32-1024.
7. Mantener una matriz de exposición por componente y por panel.
8. Usar el LB público solo de forma pareada, con LB_pred escrito antes y para efectos ≳0.012.
9. Una prueba externa con α .10 solo sirve para comprobar que no hay daño.

## Límites de esta auditoría

- No se ejecutó ningún experimento; todo fue lectura.
- Las cifras HECHO-C (orden del montón, 66 361 identidades, 30.7 % solo COCONUT, p99 de 429 m/z, estratos de R63-B, 122 TOF, AUC .47–.49, nmargin, recálculo del electrón, época 52, sha bcaeed60) no están archivadas.
- Sin verificar: la regla de mejor de las dos finales, el desempate, la contabilidad de cuota de los reruns, el estado en vivo de bgunshui y del 0.482 de heliosli (este último solo aparece en una consulta en vivo) y el docker del rerun.
- `criticos_fable51_sin_verificar.txt` está truncado; los umbrales atribuidos a H1 y ROB-6 no se usan.
- No se calculó una probabilidad de medalla.
