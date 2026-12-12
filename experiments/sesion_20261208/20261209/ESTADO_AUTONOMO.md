# Estado autÃ³nomo (2026-12-09)

## 13:15 Lima (18:15 UTC)

**EnvÃ­os de hoy:** 3 de 5. Los tres siguen PENDING en el rerun oculto.
- 59612401: Exp64
- 59612405: FRNet solo
- 59614075: Exp19 solo cola

**Kaggle:**
- Brazo 1 sigue QUEUED, esperando GPU de Kaggle.
- El replay del panel de 63 estÃ¡ RUNNING desde unos 17:58 UTC.

**GPU local:**
- WSL2 + Docker + la imagen exacta de Kaggle estÃ¡n listos, y torch 2.11 cu130 funciona en la RTX 5070 Ti.
- Siguen bajando los datasets: assets (20 GB) y PubChem (11,6 GB).

**Hallazgos en CPU:**
- Transporte Enveda: Exp64 +0,032, brazo 1 +0,018, FRNet solo +0,017, solo cola +0,0007 (ver TRANSPORTE_FINALES.md).
- Guarda de alcaloides: +0,0012 sobre Exp64, en 2 consultas.
- EXP86: con K=5 se generan 7 respuestas exactas de 37 omisiones con hermana; el control da 0. Ahora mismo se estÃ¡n puntuando con FRNet.

## 16:40 Lima (21:40 UTC): decisiones de la tarde

- **Guarda de alcaloides: NO se empaqueta.**
  - La versión con N básico no cambia nada.
  - La versión con la vía NP evita 1 sola pérdida de primer puesto en 357 consultas, y en el panel de 63 no dispara nunca.
  - Es demasiado poca evidencia para gastar cupo de GPU en Kaggle, un envío y arriesgar romper la verificación de procedencia del notebook.
- **EXP86 cerrado:**
  - Puntuador de sitio: 3 de 7 primeros puestos en el pool, pero como capa da ≤ +0,0013.
  - ICEBERG local: 0 aciertos en cabeza.
- **Aductos negativos:** masas correctas, sin corrección posible.
- **Finales provisionales:** Exp64 (59612401) y brazo 1 (59618238). Queda 1 envío hoy, sin usar.
## 15:25 Lima (20:25 UTC): resultado EXP87 (panel de 63) y envío 4

**Las 4 capas sobre el panel nuevo de 63 (40 MFSA + 23 Myco timsTOF), en la GPU local:**

| Capa | ΔMRR uniforme | ΔMRR Enveda | Primeros puestos (+/−) |
|---|---|---|---|
| FRNet | 0,000 | −0,001 | +1/−1 |
| Exp64 | **+0,030** | **+0,019** | **+4/−1**; Myco +0,083, 3 ganancias sin pérdidas |
| Brazo 1 | 0,000 | −0,001 | +1/−1 |
| Solo cola | 0,000 | 0,000 | 0/0 |

**Combinado, 357 consultas (pesos Enveda):**

| Capa | ΔMRR | IC 95 % | Primeros puestos (+/−) |
|---|---|---|---|
| Exp64 | **+0,0284** | [0,012, 0,048] | +23/−7 |
| Brazo 1 | +0,0136 | [0,004, 0,025] | |
| FRNet | +0,0130 | | |
| Solo cola | +0,0005 | | |

Exp64 domina en el panel ciego nuevo, que es independiente. Es la final 1, más la guarda de alcaloides.

**Envío 59618238:** brazo 1 (FRNet + cola). El CSV de smoke es válido e idéntico al 0,531. Queda 1 envío hoy.
## 14:20 Lima (19:20 UTC)

**Cupo de GPU en Kaggle:** se han usado 22,2 de 30 h (quedan ~7,8). Se renueva el sÃ¡bado 12-dic a las 00:00 UTC.
- Por pedido de Arturo, borrÃ© el notebook del replay de 63 en Kaggle, que estaba consumiendo cupo. El cÃ³digo estÃ¡ en exp83/replay/kernel.
- En Kaggle solo queda el brazo 1 (QUEUED).

**GPU local:**
- Paridad: los 400 primeros puestos son idÃ©nticos, 393/400 listas son idÃ©nticas byte a byte y 398/400 tienen el mismo conjunto. La corrida tardÃ³ 20 min.
- Ahora corre EXP87 en la RTX: replay de 0,531 sobre el panel de 63 mÃ¡s las 4 capas (FRNet, Exp64, brazo 1 y solo cola), extraÃ­das literalmente de los notebooks enviados. Tope de 7 h.

**EXP86 con el atlas ICEBERG/GLACIER:** las 7 respuestas generadas no estÃ¡n en las ventanas de PubChem, asÃ­ que el atlas no puede puntuarlas.

**Pendiente:**
1. Brazo 1: validar y enviar.
2. Panel de 63: recalcular los 4 candidatos.
3. Paridad de 0,531 en la RTX.
4. PolÃ­ticas de EXP86.



## 17:30 Lima (22:30 UTC): EXP88, EXP89 y hermanas sobre Exp64, todo negativo

- **EXP88, propagación transductiva:** el mejor ajuste en CIeaD (base lineal, λ=0,5, umbral 0,7, top-1) da +0,008 allí, pero falla en los demás paneles: MFSA −0,021, Myco-ext −0,022, Myco 0. En Rypar da +0,008 y su control −0,008. No se confirma.
- **EXP89, LambdaMART con validación cruzada por familia:** el híbrido da +0,017 frente a Exp64, IC [−0,005, +0,041], con primeros puestos +13/−14 y 4 pérdidas. Con etiquetas permutadas da −0,27, así que no hay fuga. No cumple el criterio.
- **Hermanas sobre Exp64:** las variantes a–c dan entre −0,0003 y 0; sus 2 rescates son de Rypar. Como variables del ranker (d): +0,017, IC [−0,007, +0,044]. Nada.
- **Finales sin cambios:** Exp64 y brazo 1.

## 18:10 Lima (23:10 UTC): EXP90 "agregar antes de rankear", negativo

FRNet ya puntúa un espectro consenso: `merge_spectra` une todas las energías de un modo con 0,005 Da.

| Variante (frente a Exp64, CIeaD) | ΔMRR |
|---|---|
| Suma de log-softmax por espectro | entre −0,029 y −0,095, según el margen |
| Consenso a 10 ppm con un solo logit | entre −0,037 y −0,096 |
| Consenso a 10 ppm dentro de la cabeza publicada | igual que la actual |

- La reconstrucción de las listas reproduce el 98 % de los votos. La variante actual reconstruida da −0,005, que es el error del método.
- Nada mejora a la cabeza lineal publicada.
- ICEBERG no se probó: haría falta volver a correr la simulación de Exp64.


## 19:45 Lima del 9-dic a 20:00 Lima (10-dic 01:00 UTC): EXP91–EXP94

- **EXP93, finales por escenario del test privado:** ver FINALES_POR_ESCENARIO.md.
  - Exp64: +0,020 en los escenarios base y estrés, y +0,024 en alt; brazo 1: +0,007 a +0,015. IC > 0 en todos.
  - Ninguna de las 357 consultas es de clase 1.
- **EXP92, clase 1 aproximada en las 250 NP de Enveda:** replay de 0,531 + 4 capas, con train sin esas 250 moléculas.
  - Los modelos de la base sí las vieron: MRR de la base 0,935. No sirve para estimar ganancia, solo pérdidas.
  - Exp64 pierde 4 primeros puestos correctos de la base (los 4 bajan del 1 al 2) y gana 2.
  - FRNet, brazo 1 y la cola sola pierden 0; FRNet y brazo 1 ganan 2.
  - **Riesgo para la elección final:** las 4 pérdidas de Exp64 vienen de cambios de cabeza por ICEBERG o ISDB, y el brazo 1 las conserva.
- **EXP91, GLACIER A:** pod RTX 4090 (3zg8697hio95k4), con autoborrado a las 04:02 UTC y topes de 12 USD y 6 h.
  - Payload rehecho desde train.parquet: enveda-180, sin hermanas de los paneles ni de las NP.
  - MAGMa + subfórmulas sobre 72.857 unidades (fin 23:11 UTC). Entrenamiento de A desde 23:11 UTC, con tope de 2,5 h.
  - El pod puntúa solo, con A y con Z, las listas con espectros negativos: p63 (30), NP (148) y 294 (164).
- **EXP94 (H2), FRNet con 3 semillas en la RTX local:** script público fr_train_clean_v1.py, con entradas sustitutas.
  - Train sin las 357 ni las 250; como base de estructuras, el pool v2 de 0,531.
- **Kaggle:** los 4 envíos del 9-dic siguen PENDING. Hoy (10-dic) no se ha usado ningún envío.


## 21:15 Lima del 9-dic (10-dic 02:15 UTC): público de Exp64, cierre de EXP91 y EXP94

- **Kaggle público:** Exp64 (59612401) **0,522**; FRNet protegido solo (59612405) **0,531**. Brazo 1 y la cola sola, pendientes.
  - La caída de Exp64 cuadra con la clase 1: en las 250 NP, sus cabezas por acuerdo ISDB + ICEBERG bajan 4 aciertos al puesto 2.
  - En las 357, esas cabezas dan +11/−3.
  - Recomendación de finales (coordinador): cola sola como segura y brazo 1 como techo. Exp64 queda fuera.
- **EXP91, GLACIER A como votante negativo (C1-NEG): negativo.**
  - val_loss 0,512 → 0,259. A solo: MRR 0,231 en las 194 consultas con negativo de las 357 (Z 0,166; la lista, 0,445) y 0,265 en las NP (la lista, 0,926).
  - Fusión de isómeros: Δ entre −0,003 y +0,004, igual que el barajado. El cambio de cabeza pierde de 3 a 64 primeros en las NP.
  - El pod se borró y se confirmó por la API (~1,7 USD). runner.pt queda guardado en la PC, en exp91/A_ckpt.
- **EXP94 (H2), ensamble de 3 semillas de FRNet:** val MRR 0,893, 0,894 y 0,895 (público 0,889).
  - En las 250 NP: 0 primeros perdidos y 2 ganados, igual que el brazo 1.
  - En las 357 (marco del brazo 1, escenarios base y estrés): ens3 +0,005 [−0,000; 0,015] y ens4 +0,004. Con abstención, 0.
  - **El control donante da lo mismo (+0,004):** la ganancia no viene del espectro. No se empaqueta.


## 22:50 Lima del 9-dic (10-dic 03:50 UTC): EXP95, EXP96 y EXP97 cerrados; bloqueo de la CLI

- **Kaggle público:** cola sola (59614075) **0,531**; brazo 1 (59618238) pendiente.
- **EXP96, cola de Exp19 + reserva de fusión: no pasa.**
  - De los 3 rescates de la reserva, 2 (Eupalinolide O y Citicoline, brazo PubChem en CIeaD) son casos de diseño. Fuera del diseño solo queda Deoxyarbutin (Engine 2).
  - Unión con la cola: 5 rescates limpios, por debajo del mínimo de 6.
  - Integrarla exige las etapas internas E004, que no existen para las 250 NP.
- **EXP95, más padres para Engine 1 (analog_gen): 0 rescates.**
  - La verdad aparece en el pool generado en 2, 5 y 5 de las 84 omisiones con 12, 30 y 60 vecinos espectrales. Con el top 25 propio como padres, en 5; en total, 7 distintas. Control con padres al azar: 0.
  - El ranker de Engine 1 deja la verdad, como mejor caso, en el puesto 13 entre los candidatos nuevos. Un rescate en cola exigiría el top 3.
  - Código: exp95/e95_parents.py, exp95/e95_rank.py.
- **EXP97, contabilidad de la métrica: sin margen.**
  - 0 duplicados por InChIKey14 y 0 inválidos en las 357. En las NP, 1 duplicado sin efecto en la verdad: deduplicar da ΔMRR 0.
  - Aductos: las 357 solo tienen [M+H]+ (78 omisiones de 342) y [M-H]- (46 de 194).
- **cosmorin, «0,532 Iter17»:** tres notebooks publicados hacia las 03:30 UTC (Apache 2.0). El código aún no está guardado y el puntaje no está verificado. El dataset cosmorin/casmi26-neon-3neural-scorers es público.
- **Bloqueo:** el token OAuth de la CLI de Kaggle caducó a las 03:19 UTC y no se renueva solo. Arturo tiene que ejecutar `kaggle auth login`.


## 00:45 Lima del 10-dic (05:45 UTC): envíos sobre el 0,532 de cosmorin; E-B y F-1 cerrados

- **Leaderboard público (04:08 UTC):** cosmorin 0,532 (puesto 304). El bloque de 0,531 son 1.318 equipos (puestos 314–1.631) y estamos en el 1.195. Dentro del bloque se desempata por fecha, así que con 0,531 idéntico no hay medalla.
- **Notebooks (exp98/build_kernels.py):**
  - Base: el notebook público de cosmorin (Apache 2.0), con las 40 celdas del 0,531 idénticas más la celda Iter17 (fusión de 12 puntuadores en los puestos 2–25, KEEP1 y escudo lib ≥ 0,8).
  - Encima va nuestra celda de capa, copiada tal cual: brazo 1 o solo cola.
  - Iter17 y nuestra celda van empaquetadas con lzma+b85 y verificación sha256 para caber en el límite de 1 MB.
  - Arturo eligió no correr código de cosmorin en la PC, así que no hay validación local.
- **Ejecución de prueba en Kaggle:** COMPLETA en ambos.
  - El submission.csv (sha 02d82175…) es idéntico al del brazo 1 (59618238); es lo esperado, porque Iter17 solo aplica en el rerun oculto.
  - Recibo exp84: commit_smoke, 2 votos FRNet, igual que el brazo 1.
- **Envíos:**
  - 59637501: 0,532 + FRNet protegido + cola Exp19.
  - 59637508: 0,532 + solo cola Exp19.
  - Quedan 3 hoy.
- **E-B, coincidencia directa con bibliotecas abiertas: no se adopta.**
  - 431 mil espectros de MassBank-open y sergiomalv; la de yehortelnov da 403.
  - 250 NP: 9 aciertos nuevos (todos ya en el puesto 2–5) y 6 daños. 357: 0 aciertos y 1 daño.
- **F-1, coseno ponderado de Enveda (IDF y baja intensidad): no se adopta.**
  - En todas las variantes, el daño a primeros puestos supera a los aciertos.
  - Correctos menos incorrectos frente a plain: low −29, idf 0, low+idf −56.
  - El rango del verdadero mejora poco (verdad 1.ª en 215 de 250 en vez de 210).


## 02:40 Lima del 10-dic (07:40 UTC): G-1 negativo; réplica en RunPod pausada (PC apagada)

- **G-1 (desempate estilo mzLogic, con MCS rdFMCS frente a los 12 análogos del canal TOP_NEIGHBOURS): no se adopta.**
  - 294 réplicas, solo con cabeza cerrada (ICE < 0,05): 2 cambios, +1 −1, neto 0, IC [−3, 3].
  - 250 NP: 3 cambios, 0 ganados y 2 perdidos.
  - Sin disparador: neto −2 en las 294 y −3 en las 250.
  - El control donante queda en el mismo nivel (+1 / 0), así que no hay señal.
- **Réplica del 0,532 en RunPod (exp100): no hay datos subidos todavía.**
  - La imagen de Kaggle trae sshd escuchando solo en 127.0.0.1 (puertos 2222 y 22).
  - Los pods 1–4 se borraron sin datos; el gasto total es de unos 1,3 USD.
  - Pendiente: lanzar sshd en otro puerto (por ejemplo 2200) con -o ListenAddress=0.0.0.0, que también tiene que vencer la línea ListenAddress de la configuración; o usar -f con un sshd_config propio.
  - Después, subir unos 45 GB con exp100/upload.py, correr run100.ipynb y luego f3.py (F-3).
- **Envíos 59637501 y 59637508:** pendientes en Kaggle.


## 11-dic, 01:10–02:10 UTC: 0,532 público (puesto 403); P-1, H-3 y H-3b positivos; H-1 nulo

- **Envíos 59637501 y 59637508: 0,532 los dos.** Puesto 403 de 7.258 en el público; el corte de bronce está en el ~725 y pide 0,531.
- **H-3, diagnóstico de prior:** reordenando el top-25 del 0,531 solo por popularidad (pool_popularity), el 1.º queda bien en 202 de 250 NP, frente a 223 del 0,531. 189 de esos 223 aciertos también los da el prior solo. En FRNet-cabeza, el espectro real suma +7 primeros y el de otra molécula +3.
- **H-3b, el prior como columna en los puestos 2–25 (KEEP1), con w = 0,3:**
  - 294: +0,0155 [0,010; 0,022].
  - 250 NP: +0,0025 [0,0004; 0,005].
  - Holdout de 63: +0,0109 [0,0015; 0,022].
  - Control con el prior barajado: negativo.
- **P-1, STRAT_ON=False** (reconstruido desde los snapshots pre_strat, con la C2 reaplicada):
  - 294: +0,0155 [0,008; 0,024], con +4 primeros y −0.
  - 250 NP: +0,0085 [0,002; 0,017], con +4 primeros y −0.
- **P-1 + H-3b juntos:** 294 +0,0283 [0,019; 0,039]; 250 NP +0,0117 [0,004; 0,021].
- **H-1, prior de familia estructural tipo SNAP-MS** (familias con coseno ≥ 0,7 y bonus Dice-Morgan): nulo, ΔMRR entre −0,001 y +0,0003 con IC que incluye 0, igual que el control aleatorio. No se adopta.
- **Kernels en Kaggle:**
  - jarturo/casmi26-0532-nostrat-frnet-tail: 59637501 con STRAT_ON=False.
  - jarturo/casmi26-0532-nostrat-prior-frnet-tail: lo mismo más la celda final de prior en los puestos 2–25.
- **RunPod (exp100):** pod 5 con SSH arreglado (sshd con config propia en 0.0.0.0:22). Subida de datos en curso.

## 11-dic 05:30 UTC — estado al apagar la PC
- Enviados: 59681173 (0.532 + sin STRAT + prior popularidad 2-25 w=0.3) y 59681180 (0.532 + sin STRAT). Puntaje público pendiente.
- Cerrados: H-1 nulo, P-5 (FRNet columna 2-25) no pasa, P-4 (C2 filtrado FRNet) nulo (C2 actúa en 8 casos).
- P-2 (auditoría por etapa, primer orden): la etapa VT (celda 33) resta -0.030 en 294, -0.012 en NP, -0.016 en 63; e160 recupera después.
- RunPod pod h3vaid5nc7dcuq (4090, 0.89 USD/h), con nohup: base (0.532 completa) -> novt (VT deshecha + STRAT off) -> nostrat (0.532 STRAT off) -> ana_pod.py.
  Resultados en /root/run/w_*, /root/run/ana/ana.txt (también https://h3vaid5nc7dcuq-8000.proxy.runpod.net/ana.txt).
  El temporizador del pod lo DETIENE ~17:15 UTC 11-dic (tope ~15.5 USD total). Detener borra el disco del contenedor: descargar antes.

## 11-dic 22:30 UTC — la VT vale ~0,05 en la LB; los paneles no sirven para juzgarla
- Puntajes: 59681180 (sin STRAT) 0,529; 59681173 (+ prior) 0,528; 59704742 (sin VT ni STRAT) 0,483; 59704752 (+ prior) 0,478. Base 0,532.
- LECCIÓN: quitar la VT daba +0,025/+0,010/+0,036 en los paneles 294/NP/63 y −0,049 en la LB. Nuestros paneles casi no tienen verdades alcanzables solo por la VT (la verdad está en la lista en 521/607). No usar los paneles para juzgar la VT ni el prior de popularidad.
- P-10b (RunPod, base sin VT ni STRAT) detenido; los 3 pods borrados. RunPod total ≈ 18–19 USD.
- E-1 (reordenador apilado sobre los rangos por etapa): no pasa (ajustado en NP, resta 0,017–0,030 en 294).
- Q-1 proxy (exp101/q1.py): verdad sacada de la lista y dada a la VT con su fz real, 519 consultas; control sin enmascarar.
  ΔMRR enmascarado / control: c05 +0,029/−0,018; fill12 +0,002/−0,003; k2 +0,001/−0,002; VT en todas (sin estrato) +0,066/−0,014; todas+c05 +0,108/−0,035.
  Con ~35 % de clase 3 (lo que encaja con el −0,049), lo esperado es: todas +0,014, todas+c05 +0,015, c05 −0,002.
- Kernels (exp101/build_kernels_vt.py; sobrescriben VT_RULE dentro del blob de la celda 34 de arm1 = 59637501):
  casmi26-0532-vt-c05, -vt-fill12 (corriendo); -vt-all, -vt-c05-all (se lanzan al liberarse GPU). exp101/kernels/chain.ps1 envía c05, vt-all y vt-c05-all al terminar.

## 12-dic 14:40 UTC — el linaje publico esta en su techo

Tablero publico (descarga del 12-dic 13:44 UTC): puesto 637 de 7299 con 0,532. Corte de bronce
(10 %) = 0,532, de plata (5 %) = 0,533, de oro (10 primeros) = 0,561, primero 0,591. **1414 equipos
estan en 0,532 o mas**, porque casi todos corren la misma tuberia publica. Falta +0,001 para plata.

### Lecciones medidas hoy, todas negativas salvo una

- **Reforzar la VT no sirve.** 59724575 (VT en todas) 0,531; 59721959 (c=0,5) 0,530; 59724571 (las
  dos) 0,529, contra 0,532 de la base. Monotono: mas VT, menos puntaje. El panel aproximado de Q-1
  decia +0,066; no se traduce. **No volver a decidir envios con ese panel.**
- **Las listas ya estan limpias** (exp102/c1.py sobre la replica de 607): 4 listas con menos de 25
  (49 puestos libres), 1 duplicado bajo la clave del scorer, 0 ilegibles, 0 vacias, 0 'CCO',
  0 sales con contraion. Techo de la limpieza: ~0,0001. El notebook ya desala y deduplica.
- **HSQC-Atlas (Zenodo 24566286, CC BY 4.0) descartado como capa.** 5450 de sus 7964 estructuras
  (68 %) faltan en el pool de 710.701, y 3 de las 607 verdades del panel son de ese grupo; 58 de las
  607 verdades no estan en el pool. Pero (exp102/p1b.py): en la cola +0,00015 en p294 y -0,0007 en
  p63; en el puesto 3 **-0,0035 con 45 listas peores y 2 mejores**; en huecos, 0 moleculas. Mediana
  de Tanimoto al vecino mas cercano del pool 0,573, solo 2,9 % >= 0,9: **la VT no puede alcanzarlas**,
  y sin un modelo espectral que las puntue, insertarlas es ruido.
- **S-2 (modelo de lenguaje de COCONUT, Tay 2023) imposible.** Los pesos piden 97 tokens; las 325.535
  moleculas de entrenamiento dan 86 (+3 especiales = 89), y el orden no se deduce de los pesos.
- **Bancos publicos (LOTUS, PubChemLite, ChEBI/LMSD) ya cubiertos** por los assets v4g.
- **Los 5 notebooks publicos mejor puntuados son un solo linaje**, V66AG -> e160 -> intercambio de
  puesto 1 de sanpier, con los mismos 23-24 datasets que nosotros y la misma cabeza. El
  "Twelve-Model Rank 2-25 Fusion" **ya es nuestra celda 41** (12-Architecture fusion, post-STRAT,
  KEEP1). No hay un 0,533 gratis en lo publico.
- **Unica candidata viva: MT8** (banda de masa timsTOF en los puestos 2-8, puesto 1 fijo, cola 9-25
  intacta, idempotente, falla cerrada). Offline: p63 +0,0008 (1 ganada, 0 perdidas), p294 +0,0001,
  np250 0. Kernel jarturo/casmi26-0532-mt8, se envia solo al terminar (exp102/submit_mt8.ps1).

### Que hace STRAT (para elegir finales)

No anade candidatas. Devuelve la lista anterior al overlay **solo al grupo debil** (196 de 607):
deshace consenso de formula, inserto del analogo en el puesto 2 y fusion de isomeros ICE+GL. Quitarlo
costo 0,003 reales (0,529 vs 0,532).

### Divergencia de cabeza entre candidatas a final (replicas de 607)

base 0,532 vs sin STRAT: 19 cabezas (3,1 %). base vs sin VT: 28 (4,6 %). Remezclado offline de VT
(exp101/v1.py): VT en todas cambia 196 listas y 10 cabezas; c=0,5, 118 listas y 41 cabezas; c=0,
246 listas y 115 cabezas.

### Operativa

El acceso OAuth de Kaggle caduco a las 14:15:47 UTC y paro todo. Arturo creo un token de API; quedo
en `~/.kaggle/access_token.txt`, que el CLI no lee, asi que se armo `~/.kaggle/kaggle.json` con su
usuario y esa clave. Ese token no caduca.
