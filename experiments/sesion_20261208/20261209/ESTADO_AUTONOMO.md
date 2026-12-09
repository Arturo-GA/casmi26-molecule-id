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
