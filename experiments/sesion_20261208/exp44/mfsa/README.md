# MFSA. Censo de MS/MS sodiado

Se parte de las 40 conectividades selladas de Exp29 y se auditan sus 40 viales principales y cuatro réplicas elegibles. Los tres archivos mzML que seguían disponibles localmente pertenecen al control externo de Exp18. El censo recupera los miembros pertinentes del depósito público de MFSA, valida su ruta, tamaño comprimido y CRC del ZIP, y compara el SHA-256 del mzML con el original de Exp29. El manifiesto previo cifra el alcance en 419 468 873 bytes comprimidos para los viales principales y 457 819 483 con réplicas. [MFSA, Zenodo 15503081, CC BY 4.0](https://doi.org/10.5281/zenodo.15503081) · [Artículo de la colección](https://pmc.ncbi.nlm.nih.gov/articles/PMC12356265/)

La selección usa el aducto `[M+Na]+` a masa neutra más 22,989218 Da y exige un precursor medido dentro de 10 ppm, tres fragmentos distintos bajo el precursor menos 1,5 Da y control del ápice de la XIC frente al tiempo de retención publicado. Se conserva la energía de colisión en las unidades originales. Los criterios completos están en [protocol.json](protocol.json).

| Viales | Verificados | Con MS2 a la masa de Na | MS2 que pasan control | Identidades cubiertas |
| --- | ---: | ---: | ---: | ---: |
| Seleccionados | 40 | 21 | 16 | 15 de 40 |
| Con réplicas | 44 | 22 | 17 | 16 de 40 |

En el conjunto primario, 19 viales carecen de MS2 dentro de la ventana de sodio y seis no aportan un escaneo que pase la cromatografía. Los 39 MS2 de masa compatible contenían fragmentos suficientes. Ocho cayeron por el ápice de sodio fuera del margen de RT y 15 por el tiempo del propio MS2. Las vistas retenidas corresponden a 12 daphnanes macrocíclicos y tres daphnanes normales. La réplica DA33 aporta una identidad más.

`vouchers/` conserva un recibo por adquisición. `census.json` verifica el inventario completo y `sodium_windows.json` conserva picos, energía y referencias al escaneo original. La carpeta `blind/` contiene la proyección con identificadores anónimos y el manifiesto de hashes para el contraste con propuestas de Exp38.

## Pérdida de ácido carboxílico

Las 13 listas completas de Exp38 cubren 31 313 hipótesis modulares y 31 073 conectividades únicas por consulta. Otras dos listas sobrepasan el límite original de Exp38. Solo una de las siete verdades generables de MFSA tiene MS2 medido de sodio. De las 30 400 hipótesis compatibles con la masa de precursor de sodio, 224 apoyan una pérdida de ácido en seis consultas. El MS2 de sodio apoya la única verdad alcanzable, empatada en 165–180 de los 180 candidatos positivos. La señal protonada/desprotonada previa la deja en un empate 1–16, y Full1 local ya la ubica primera. Ninguna de las 14 rotaciones de donante presenta esa pérdida para la consulta. [Regla sellada](SCORING.md) · [Hashes previos a la evaluación](losses_freeze.json) · [Resultados y donantes](losses_results.json)

La regla estricta de líder único propone una conectividad incorrecta. Al usar la propuesta como cola, Full1 local conserva 26/40 en top 25, cero ganancias y cero pérdidas, con MRR 0,390774. Entre las 13 consultas con listas completas conserva 8/13. Las seis verdades generables sin MS2 sodiado fijan el techo de esta validación.

## ICEBERG con sodio nativo

ICEBERG generó perfiles a 15 y 17,5 eV para las 224 estructuras que pasaron la pérdida ácida, con cobertura completa de las seis consultas. En cinco hubo varios candidatos. La única verdad alcanzable subió al **puesto 3 de 180**. Los seis líderes fueron incorrectos, incluido el caso con un solo candidato. La política de cola dejó Full1 local en 26/40 top 25 y MRR 0,390774, con cero ganancias y pérdidas. Entre las siete verdades generables de Exp38, la única alcanzable con espectros de sodio ya estaba primera en Full1. [Protocolo de la comprobación](NATIVE_ICE.md) · [Recibo de perfiles y ranking ciego](native_ice/score_receipt.json) · [Evaluación](native_ice/results.json)

Desde la raíz, con el entorno de Exp29, se puede comprobar el conjunto de control, recuperar miembros pendientes y regenerar los resultados locales.

```powershell
python -B exp44/mfsa/census.py controls
python -B exp44/mfsa/census.py acquire --workers 4
python -B exp44/mfsa/census.py finish
python -B exp44/mfsa/blind.py
python -B exp44/mfsa/score_losses.py --workers 6
python -B exp44/mfsa/evaluate_losses.py
```

Los cuatro lotes locales de ICEBERG son reanudables. `run --pilot` comprueba primero el lote inicial con el mismo método.

```powershell
python -B exp44/mfsa/native_ice.py setup
python -B exp44/mfsa/native_ice.py run --pilot
python -B exp44/mfsa/native_ice.py run
python -B exp44/mfsa/native_ice.py score
python -B exp44/mfsa/native_ice.py evaluate
```
