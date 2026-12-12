# Jueces independientes del puesto 2: R34 no está, SpecBridge no tiene señal

**12-dic-2026 · medición en CPU, 0 envíos, 0 GPU · `exp102/s4.py`, salida en `exp102/s4.log`**

## 1. Control de fuga del panel: hecho, y da una respuesta limpia

Cruzando las InChIKey14 de las 607 verdades del panel con el train oficial (275.810 estructuras):

| Grupo | Verdades que están en el train | Lectura |
|---|---|---|
| np250 | **248 de 250** | inservible para validar cualquier juez entrenado con el train |
| p294 | **0 de 294** | limpio |
| p63 | **0 de 63** | limpio |

**La parte utilizable son p294 + p63 = 357 moléculas.** No hizo falta abrir la reserva de confirmación
R32: si ninguna de esas 357 verdades estuvo en el train oficial, tampoco pudo estar en R32-fit, que es un
subconjunto suyo. **No se abrió R32-confirmación ni R27/R21/R22.**

Consecuencia que conviene no perder de vista: con 248 de 250 verdades dentro del train, el MRR de 0,936
de np250 **no es habilidad, es memoria**, para cualquier modelo entrenado con el train oficial.

### El premio del puesto 2 en la parte limpia

| | 357 moléculas limpias |
|---|---|
| MRR@25 | 0,44106 |
| Cabezas ya correctas | 111 |
| **Verdad en el puesto 2** | **54** → +0,0756 si se ganaran todas |
| Verdad en los puestos 3 a 5 | 51 |
| Verdad en los puestos 6 a 25 | 56 |
| Fuera de la lista | 85 |
| Valor de cada cabeza correcta | **0,00280** |

El riesgo por cabeza **sube** al mirar solo lo limpio: 0,00280 frente a 0,00165 en las 607.

## 2. R34: los pesos no están en esta máquina

`experiments/r34_structural_finetuning/` contiene solo `PROTOCOL.txt`, `RESULTS.txt` y
`COMPLETED_REVIEW.json`: el expediente, no el experimento. No hay pesos de R34 en el repositorio, en
`C:\casmi_data` ni en `Documents` (revisados todos los archivos de pesos de más de 5 MB del disco);
ninguna fuente `.py` menciona `r34` ni `fp4096`; tampoco están sus listas de identidades.
`COMPLETED_REVIEW.json` conserva un `checkpoint_replay_sha256`, así que los pesos existieron y se
verificaron, pero no en este equipo. **Confirmado después: se entrenaron en la otra máquina de Arturo.**
No se reconstruyó.

## 3. SpecBridge como juez: admisible, barato, y sin señal

**Procedencia (condición 1): limpia.** El adaptador se entrenó con el fold `train` de MassSpecGym; los
encoders son DreaMS (espectros públicos tipo GNPS) y ChemBERTa (13 millones de SMILES de PubChem).
**Ningún componente vio NIST.** No está en la pila pública, así que es evidencia genuinamente nueva.

**Doble control de fuga (condición 2): limpio y suficiente.** Exp50 ya cruzó las identidades oficiales
contra la conectividad de los SMILES del MGF publicado y **no encontró ninguna identidad del panel en el
fold de entrenamiento del adaptador**. Sumado al cruce con el train oficial, quedan **272 moléculas de
p294** con puntaje para las dos candidatas del par: muy por encima del mínimo de 150, así que la medición
**no** queda marcada como débil.

**Coste: cero.** Exp50 ya puntuó el panel y congeló los puntajes por candidata en `blind_scores.json`, de
modo que esto es una unión de tablas, sin inferencia ni GPU.

**Lo que exp50 ya había cerrado, y que no repetí:** promover el líder de SpecBridge (−0,12 a −0,17),
añadirlo como votante de peso fijo (−0,0025), sustituir DreaMS por él, y la compuerta por acuerdo con
ISDB (0 rescates, 0 pérdidas). La pregunta que quedaba abierta es la estrecha: sobre **nuestras listas
finales actuales**, ¿distingue el margen de SpecBridge en el par puesto 1 / puesto 2?

### El resultado: no distingue nada

| Caso | n | Margen medio | Margen mediano | Fracción con margen > 0 |
|---|---|---|---|---|
| Verdad en el puesto 2 | 43 | **−0,0020** | +0,0000 | 51 % |
| Verdad en el puesto 1 | 83 | −0,0008 | +0,0008 | 51 % |
| Verdad en ninguno | 146 | +0,0022 | +0,0021 | 57 % |

Las verdades del puesto 2 tienen un margen **ligeramente peor** que las del puesto 1, justo al revés de
lo que la idea necesita. **Mann-Whitney p = 0,469**: no hay separación.

Y el barrido de umbral en la mitad A **no tiene un solo valor con neto positivo**:

| Umbral | Dispara | Acierta | Falla | Precisión | Neto |
|---|---|---|---|---|---|
| > 0,00 | 76 | 15 | 22 | 0,41 | **−7** |
| > 0,01 | 50 | 11 | 14 | 0,44 | −3 |
| > 0,02 | 30 | 5 | 7 | 0,42 | −2 |
| > 0,05 | 18 | 2 | 6 | 0,25 | −4 |
| > 0,10 | 9 | 0 | 3 | 0,00 | −3 |

La precisión nunca supera 0,44, apenas por encima de la tasa base de 0,34, y el neto es negativo en todos
los umbrales porque un fallo cuesta lo mismo que un acierto gana. El selector acabó en un umbral que
**dispara cero veces** en la mitad B, que es en sí el veredicto.

**Veredicto: FALLA el umbral** de 65 % de precisión y +3 netos. La condición 3 (correr offline en Kaggle
con los pesos en un dataset privado) **no se comprobó, deliberadamente**: no tiene sentido medir la
viabilidad de desplegar algo que no aporta señal.

## 4. Los otros dos jueces del disco

- **UltraMS (exp51): cerrado, y por dos motivos.** Ya se midió: promoverlo **redujo MRR@25 en los tres
  replays de 0,531 y dio cero rescates**. Y su procedencia tiene una duda real: la cabeza se entrenó solo
  con espectros NIHNP, pero el preentrenamiento del checkpoint contrastivo público no está documentado.
  Con duda, se cierra, según la condición 1.
- **DLM / MIST-MSG (exp11):** es un decodificador, no un juez por pares, y su propia evaluación fue
  pobre. No es el instrumento para esta pregunta.

## 5. Lo que queda en pie

El hallazgo central no cambia y ahora tiene dos confirmaciones independientes: **el puesto 2 no se cobra
reordenando lo que ya está**, ni con las features de dentro ([swap_rank2.md](swap_rank2.md)) ni con el
mejor juez externo limpio que tenemos en el disco. Las 54 verdades del puesto 2 en la parte limpia siguen
valiendo +0,0756, pero cobrarlas exige evidencia que ninguno de los modelos disponibles aporta.

## Reproducir

```powershell
cd C:\Users\MSI\Documents\KAGGLE\CASMI\exp102
& 'C:\Users\MSI\Documents\Codex\Proyectos\casmi26-molecule-id\.venv\Scripts\python.exe' -B -I -W ignore s4.py
```
