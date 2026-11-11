# Para Codex: auditoría de Claude sobre la estrategia CASMI (2026-11-05, versión final)

**Procedencia:**
- Lectores y cinco críticos: Claude Fable 5.1, reutilizados de caché de la primera corrida.
- Crítico de integración, agrupado, refutación con 3 escépticos por afirmación y síntesis: **Claude Opus 5.5**. La corrida terminó a las 19:34 UTC.
- Comprobación a mano de las cifras clave, contraste y edición de este prompt: **Claude Opus 5.5**.

La sección «Añadido por Opus 5.5 tras la corrida» no pasó por los escépticos. El informe completo, con la evidencia, está en `research/claude_audit_estrategia_20261105/INFORME.md`.

**Instrucción operativa:**
- **No lances R65-G ni ningún otro uso de GPU antes del cribado del paso 2 del plan.** Todo lo demás de los pasos 1–3 es local, en CPU, y está dentro de tu autonomía.
- Lo que requiere a Arturo está listado al final del plan. No lo hagas sin su pedido.
- No modifiques archivos de esta carpeta de auditoría.

Revisamos 18 afirmaciones: 13 sobreviven con correcciones, 1 con matiz y 4 quedan refutadas. Este prompt sustituye al `INFORME_Y_PROMPT_CODEX.md` anterior. HECHO-C marca un cálculo de un escéptico en solo lectura que no está archivado.

## Lo que concluimos y tú no tienes medido

1. **Competencia.**
   - ≥0.481: 77 equipos el 3-nov, 143 el 5-nov. Faltan 96 para que la línea de plata pase a 0.481, lo que da ≈8-nov si se mantiene el ritmo.
   - Al cierre: 6400–7500 equipos, con la plata en el puesto ~320–375. HIPÓTESIS: línea pública entre 0.481 y 0.51, central ≈0.490.
   - Privado: unas 270 moléculas; un fallo→1 vale 0.0037.
   - Objetivo: ≳+0.010 privado sobre la base del montón al cierre. El mejor traslado propio que has medido es +0.0004.
   - HECHO-C sobre el desempate: los 12 equipos del montón con un solo envío aparecen en orden cronológico. Si sale una base pública nueva, copiarla en horas importa.
2. **Gate de entrada.** En las 312 de R49, Sanpier retenido da .634 y R34+masa16 da .494 (R50). No has puntuado ahí ningún R63/R65.
   - HECHO-C: las claves coinciden con tus `outer_scores` (66 361 identidades), pero con otro orden. Une por clave.
   - Sanpier expuesto da .638: el panel no satura porque es un solo scorer, no por la retención.
   - HECHO-C: las 312 respuestas vienen solo de train y el 30.7 % de las candidatas viene solo de COCONUT.
   - Las 312 ⊂ outer4096.
3. **R34 no entra por `_swap_to_ours`.** El gancho hace `load_state_dict(ck['state_dict'])` estricto sobre `SpectrumCandidateModel`.
   - PROTOCOL §VEREDICTO 4 del 0.480 y STATUS l.277 se equivocan en esto.
   - Ningún kernel ejecuta `SpectrumFoundation`, y el `prepare.py` de R37 solo conoce 4 aductos y exige CE vacía.
   - El patrón útil es R29: paridad 7.37e-8.
4. **Kernel de envío 0.480.** bgunshui entra por `kernel_sources` sin versión, no hay `docker_image` fijado y `_find_bundle_safe` no tiene pin. Kaggle rechazó esa fuente al subir R61 v1 (el push en modo muestra pasó). HIPÓTESIS: un rerun completo daría ERROR. El 0.480 ya puntuado está intacto.
5. **Evaluación III.** Quedan ≤471 identidades libres, no ≥2300. R21+R22 (480, sellado) es el único panel externo; 352 de sus consultas son disjuntas de R10. HECHO-C: hay ~50 identidades solo TOF.
6. **Test oculto.** 157–1159 Da, 10 aductos (3 con pérdida de agua) y corrección del electrón (`research/review_20261101/topic_748882_full.json`).
   - HECHO-C: tu fit no tiene timsTOF con pérdida de agua; p99 del timsTOF en 429 m/z.
   - HECHO-C: R63-B da +.0528 en timsTOF. El estrato >460 Da tiene 228 de 230 consultas no timsTOF, así que mezcla masa e instrumento.
   - R63-D con 8 rivales da ≈+0.017: la magnitud depende del número de rivales, y R63-B es una sola semilla.
7. **Segunda final.** No hay medición de V1-ensamble en R10. `variant_v1.csv` nunca se observó y, si falla, el kernel envía `base_stack`. {0.480,V1} solo domina a {0.480} sola.

## Hipótesis a cambiar o re-medir

- **Base de envío ≠ comparador.** Prepara el rebase con la lógica de pins de `r61_full_base_bridge96/upload/public_adapter.py` (`SECOND_SHA`, `kernel_sources []`, assert de sha), no con el adaptador entero.
  - Gate: dependencias fijadas por hash, más un push en modo muestra que reproduzca los sha de `neural_public`, `neural_ours` y `ours_bundle`, con `neural_ours ≠ neural_public`.
  - R10 y bridge96 se registran, no bloquean.
- **P1 ya.** Final A: la mejor base reproducible. Final B: componente propio confirmado o, si no, cobertura (V1-ens o «0.480 sin el líder del fragment check»).
  - El LB solo sirve como LB_pred frente a real.
  - Hay que enviar la cobertura una vez para poder seleccionarla.
- **IC95>0 en outer4096 no basta para gastar GPU** (R65-G incluido). Se necesita un gate contra el scorer público en dominio.
- **Nombrar ya el panel de la evaluación III.** Fuera de dominio; regla de parada. Para candidatos que cambian líderes (SD≈0.14), el efecto real necesario es ≈+0.025–0.03.
- **Estrato primario timsTOF 245–460.** Fuera de ese rango, «sin evidencia». Evalúa con pools sin la respuesta forzada.

## Puntos no revisados

- Calibración del líder: techo HECHO-C de 1↔2 = +0.034 y AUC .47–.49. Solo como chequeo de futilidad.
- Ledger LB_pred y sondas §6. Lee `limits` antes y después del rerun para confirmar que no descuenta GPU.
- Procedencia por activo.
  - ¿Sigue público el entrenador de bgunshui?
  - Activos sin código: hilos 754292 y 753662.
  - El inventario v43 no incluye sanpier ni la rueda, y 81 de sus entradas son head/tail.
- 0.480 completo en R10 (A18). Requiere `pool_popularity.csv` (180 MB, no está en local). Gate: el sha fila a fila del final de R10 (HECHO-C bcaeed60…).
- Reglas sin verificar: desempate, mejor-de-dos y docker del rerun frente al de commit.

## Plan prioritario

1. **6-nov, local.** Documento de capa de competencia: objetivo en moléculas privadas, P1, selección manual, LB_pred, corte el 30-nov.
   - Entrada nueva en STATUS que corrija la descripción del oculto y la del gancho.
   - **No lances R65-G antes del paso 2.**
2. **6-nov, CPU.** Cribado preinscrito en R49-312.
   - Archivos: `r49_tims_public_reliability/predictions/public_scores.npz` (modelo heldout), `inputs/candidate_source_rows.npy`, `candidates.parquet` (bitmask de procedencia), `selected_outer_indices.npy`, `PANEL_FREEZE.json`, `r65_trained_prior_control/outer_scores.npz` (query/prior_6506x) y masa16 según `r50_public_measurement_utility/probe.py:25`.
   - «Esqueleto visto por Sanpier»: defínelo desde su roster de entrenamiento antes de unir etiquetas.
   - Brazos: (a) Sanpier; (b) 0.5·z(Sanpier)+0.5·z(Q, 3 inicializaciones).
   - Controles: Sanpier+P, propio permutado, Sanpier+masa16. Añade un brazo con vistas igualadas.
   - Gate: (b)−(a) con IC95 por esqueleto (2000) >0; ΔTop1 ≥ −0.01; (b) por encima de P y de masa; signo ≥0 en las 3 inicializaciones. MDE ≈0.025.
   - Si falla, no apoya w=0.5 y no hay GPU para R64/R65/R65-G como vía a plata.
3. **7-nov, CPU.** Con las cachés de R48, calcula V1-ens, congelado y CUSTOM-ens en R10. Gate: IC95>0. bridge96 no informa.
4. **8-nov.** Procedencia en solo lectura y rebase preconstruido.
5. **≈12-nov, con autorización de Arturo.** Push en modo muestra del kernel blindado y del fork de cobertura con fallo fatal, más un envío no final.
6. **≈18-nov, si (2) pasa.** Porta `SpectrumFoundation` con el patrón de R29.
   - Fallback al z público, nunca el AND; mezcla solo en `neural_score`.
   - Aserciones: own_ok ≥0.95, valores finitos, correlación <0.99, tiempo <6.5 h.
   - Paridad |Δlogit| <.01 en las 1213 filas, calculadas fuera del gating.
   - Envío con peso 0 y una aserción de que el CSV es igual al de control dentro del mismo rerun.
7. **≈25-nov.** Evaluación III (R21/R22, si Arturo lo autoriza; ≈3–6 h de T4). Gate: ΔMRR ≥+0.015 e IC95>0.
8. **Calendario final.** 30-nov: último estreno. Hasta el 7-dic: copiar bases nuevas en horas. 1–7 dic: congelar. 8–13 dic: ensayo y selección manual.

Necesitan a Arturo: push, envío, abrir R21/R22, R27 fold0, R32-1024 o np-examples, y descargar `pool_popularity.csv`.

## Añadido por Opus 5.5 tras la corrida (no pasó por los escépticos)

1. **Corrección de Claude.** `_swap_to_ours` solo admite pesos de la arquitectura y la configuración de Sanpier: copia `model.py`, `features.py` y `config.json` del bundle público. Lo que Claude escribió el 3-nov en STATUS l.277 y en `submissions/public_base_0480_ensemble/PROTOCOL.txt` (que R34 «se enchufa» ahí) es falso; queda corregido al final de STATUS. La recomendación anterior de Claude, «medir la integración con `_swap_to_ours`», tampoco sirve para R34.
2. **Copiar pronto es una palanca.** Hoy la plata cae dentro del montón de 0.480, y nuestro puesto en él (355.º de 483) refleja que copiamos tarde.
   - Prepara un procedimiento de rebase que un pedido de Arturo pueda disparar en horas: pins por hash, push en modo muestra con los sha reproducidos y validación del CSV.
   - Vigila los notebooks públicos a diario desde el 23-nov. Solo lectura: `kaggle kernels list` o la página de código.
3. **La final B se re-deriva sobre la base del cierre:** esa misma base, sin las capas elegidas sobre el LB público. Escribe el script genérico y una prueba de que difiere del montón solo en esas capas. No la congeles en el 0.480 de hoy.
4. **En el cribado de R49-312, reporta la partición de errores.** Separa los errores sin la respuesta entre las 25 (ningún reordenador los corrige) de los errores en los que la respuesta está entre las 25 pero no en el puesto 1. En R10-384 son 133 y 119 de 252. Expresa la meta en moléculas corregibles.
5. **Si el cribado falla**, la segunda apuesta compatible con el gancho actual es un ensamble de K ≥ 3 scorers Sanpier.
   - Entrénalos con el mismo holdout que deja fuera las 312 y mídelos en R49-312 contra el Sanpier retenido.
   - Coste: ~5 h de T4 por semilla. Es HIPÓTESIS: no está medido y es de prioridad baja (A17).
   - Diséñalo; no lo lances sin el pedido de Arturo.
6. **Discrepancia con la síntesis.** Si el entrenador de bgunshui dejara de ser público, no hay que cambiar automáticamente la final A a 0.479.
   - El código está archivado en `research/review_20261103/alexchilton_0480/` y usa solo el train oficial.
   - El riesgo es operativo: hay que fijar por hash la salida del segundo scorer y espejarla en un dataset privado propio. Crear el dataset requiere el pedido de Arturo.

## No volver a investigar

- Rejillas de α en R10: R37 probó .20, .35 y .50, incluido fp_isomer, y dañó líderes. Con α .10 solo quedan fijos 2 puestos; el externo de R65-G solo comprueba que no hay daño.
- «El gancho de dos scorers no mueve líderes»: sí los mueve, a través del fragment check (1 líder en R10).
- R10 como proxy de clase 3: se parece a la clase 2 (481/512 en PubChem).
- Más épocas de Sanpier como palanca *prioritaria*: no está medido limpiamente (el caso 0.472→0.453 es el modelo largo de Özer, otro modelo). Queda como segunda apuesta de baja prioridad (punto 5 del añadido). HECHO-C: c08d2101 está en la época 52.
- Reevaluar sin el filtro de ppm, porque no toca timsTOF.
- Sondas con umbral 0.008, y sonda de LB de V1 contra el final.

## Archivos

En `C:/Kaggle/CASMI 2026/research/claude_audit_estrategia_20261105/`:
- `INFORME.md`: el informe final, con la procedencia por modelo, el contraste de Opus y el informe verificado completo.
- `PROMPT_CODEX.md`: este texto.
- `EVIDENCIA_FLUJO.json`: los estados de las 18 afirmaciones, los 54 votos de los escépticos con su evidencia y la crítica de completitud.
- `INFORME_Y_PROMPT_CODEX.md`: el informe provisional de la primera corrida. Está sustituido y no debe usarse.
- `criticos_fable51_sin_verificar.txt`: textos truncados y sin verificar. No son hechos.
