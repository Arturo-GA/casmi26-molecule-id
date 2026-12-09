# Estado autónomo (2026-12-09)

## 13:15 Lima (18:15 UTC)

**Envíos de hoy:** 3 de 5. Los tres siguen PENDING en el rerun oculto.
- 59612401: Exp64
- 59612405: FRNet solo
- 59614075: Exp19 solo cola

**Kaggle:**
- Brazo 1 sigue QUEUED, esperando GPU de Kaggle.
- El replay del panel de 63 está RUNNING desde unos 17:58 UTC.

**GPU local:**
- WSL2 + Docker + la imagen exacta de Kaggle están listos, y torch 2.11 cu130 funciona en la RTX 5070 Ti.
- Siguen bajando los datasets: assets (20 GB) y PubChem (11,6 GB).

**Hallazgos en CPU:**
- Transporte Enveda: Exp64 +0,032, brazo 1 +0,018, FRNet solo +0,017, solo cola +0,0007 (ver TRANSPORTE_FINALES.md).
- Guarda de alcaloides: +0,0012 sobre Exp64, en 2 consultas.
- EXP86: con K=5 se generan 7 respuestas exactas de 37 omisiones con hermana; el control da 0. Ahora mismo se están puntuando con FRNet.

## 14:20 Lima (19:20 UTC)

**Cupo de GPU en Kaggle:** se han usado 22,2 de 30 h (quedan ~7,8). Se renueva el sábado 12-dic a las 00:00 UTC.
- Por pedido de Arturo, borré el notebook del replay de 63 en Kaggle, que estaba consumiendo cupo. El código está en exp83/replay/kernel.
- En Kaggle solo queda el brazo 1 (QUEUED).

**GPU local:**
- Paridad: los 400 primeros puestos son idénticos, 393/400 listas son idénticas byte a byte y 398/400 tienen el mismo conjunto. La corrida tardó 20 min.
- Ahora corre EXP87 en la RTX: replay de 0,531 sobre el panel de 63 más las 4 capas (FRNet, Exp64, brazo 1 y solo cola), extraídas literalmente de los notebooks enviados. Tope de 7 h.

**EXP86 con el atlas ICEBERG/GLACIER:** las 7 respuestas generadas no están en las ventanas de PubChem, así que el atlas no puede puntuarlas.

**Pendiente:**
1. Brazo 1: validar y enviar.
2. Panel de 63: recalcular los 4 candidatos.
3. Paridad de 0,531 en la RTX.
4. Políticas de EXP86.
