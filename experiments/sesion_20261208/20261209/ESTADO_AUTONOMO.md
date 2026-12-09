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

**Pendiente:**
1. Brazo 1: validar y enviar.
2. Panel de 63: recalcular los 4 candidatos.
3. Paridad de 0,531 en la RTX.
4. Políticas de EXP86.
