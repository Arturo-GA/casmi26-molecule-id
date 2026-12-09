# Exp71. Generación directa de SMILES con TTT‑MSMS

El checkpoint público TTT‑MSMS para MassSpecGym produjo SMILES con la fórmula correcta y ausentes de la lista de Exp64 en tres consultas del piloto. Ninguno de esos SMILES coincidió con la conectividad de referencia. Con 20 y 50 haces, hubo **cero rescates y cero pérdidas** frente al brazo 2 de Exp64. [Protocolo](PROTOCOL.md) · [Evaluación a 20 haces](pilot_evaluation.json) · [Evaluación a 50 haces](beam50_evaluation.json)

El modelo oficial recibe picos discretizados y una fórmula. Se cargaron el código de `rxn4chemistry/MultimodalAnalytical` en el commit `f12f4772a468b857ebc7c20718323b9a53a6be93` y el checkpoint `msg/ttt-msg/ttt-msg.ckpt` en la revisión `d5b005bb0bb770266794491cdbe6806dfc848a09`. El archivo de 1.867.965.992 bytes y el tokenizer coinciden con los hashes LFS del repositorio público. Se usaron el preprocesador, el modelo y la búsqueda por haces publicados. La inferencia local recibe solo los picos y la fórmula, sin catálogo. La licencia del checkpoint se declara OpenMDW-1.0. [Artículo](https://arxiv.org/abs/2510.23746) · [Código oficial](https://github.com/rxn4chemistry/MultimodalAnalytical/tree/ttt-msms) · [Pesos oficiales](https://huggingface.co/laura-mismetti/ttt-msms) · [Recibo](assets/download_receipt.json)

El piloto congeló 22 consultas protonadas, seis de Rypar, ocho de CIeaD y ocho de Myco. Seis estaban ausentes de la lista de Exp64. Las 22 fórmulas propuestas fueron correctas. El tokenizer no representó completamente `C36H58O11` y se abstuvo en esa consulta. El control intercambia el espectro por otro del mismo panel con precursor cercano y conserva la fórmula de la consulta. [Selección y dependencias](cohort_freeze.json) · [Predicciones selladas a 20 haces](pilot_freeze.json) · [Sensibilidad a 50 haces](SENSIBILIDAD_HACES.md)

| Haces y brazo | Beams emitidos | SMILES válidos | Con fórmula exacta | Conectividades nuevas para la lista | Aciertos exactos | Rescates / pérdidas |
|---|---:|---:|---:|---:|---:|---:|
| 20, espectro real | 420 | 180 | 1 | 1 | 0 | 0 / 0 |
| 20, donante | 420 | 164 | 0 | 0 | 0 | 0 / 0 |
| 50, espectro real | 1.050 | 456 | 6 | 6 | 0 | 0 / 0 |
| 50, donante | 1.050 | 366 | 1 | 1 | 0 | 0 / 0 |

En CPU, el humo de dos haces por brazo generó cadenas distintas en 2,83 s de inferencia. En la RTX 5070 Ti local, la inferencia de las 21 parejas procesadas tomó 73 s a 20 haces y 153 s a 50. PyTorch registró máximos de memoria de tensores de 1,25 GB y 2,12 GB. [Humo CPU](smoke.json) · [Recibo de 20 haces](pilot_freeze.json) · [Recibo de 50 haces](beam50_freeze.json)

Como control de transporte se pasaron también 12 estructuras del split público de prueba MassSpecGym, seleccionadas por menor masa de precursor en dos rangos fijos del TSV. Con sus fórmulas suministradas y 50 haces se decodificaron 336 SMILES válidos de 600, pero ninguno respetó la fórmula. El modelo es ejecutable en este entorno, aunque el control pequeño tampoco reproduce la exactitud publicada del benchmark. La ausencia de rescates describe la ejecución y el conjunto evaluados. [Control en el primer rango](benchmark_smoke.json) · [Control en el segundo rango](benchmark_smoke_mid.json)

El historial local ya evaluó FRIGID, MS‑GPT y el generador usado en Exp39. El código reciente de MS²Forge sigue público, pero sus autores indican que los checkpoints están temporalmente retirados. SpecTUS se entrenó para GC-EI, un régimen distinto del MS/MS experimental de estas consultas. El decodificador de Abril Risso publica pesos, pero declara 0% de exactitud en su propio test MassSpecGym. TTT‑MSMS era el candidato nuevo con código, pesos compatibles e inferencia directa verificada. [FRIGID local](../exp11/RESULTADOS.md) · [MS‑GPT local](../exp21/PROTOCOL.md) · [MS²Forge](https://github.com/huaqiyao/MS2forge) · [SpecTUS](https://github.com/hejjack/SpecTUS) · [Decodificador MassSpecGym](https://huggingface.co/abrilrisso/massspecgym-denovo-decoder)

```powershell
python -B exp71/generate.py prepare
python -B exp71/generate.py smoke --device cpu
python -B exp71/generate.py pilot --device cuda
python -B exp71/sensitivity.py
python -B exp71/evaluate.py pilot
python -B exp71/evaluate.py beam50
```
