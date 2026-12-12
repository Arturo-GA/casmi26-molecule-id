# R34 como juez del puesto 2: el control de fuga está hecho, pero los pesos no existen en esta PC

**12-dic-2026 · medición en CPU, 0 envíos, 0 GPU**

## 1. Control de fuga: hecho, y da una respuesta limpia

Cruzando las InChIKey14 de las 607 verdades del panel con el train oficial
(`train.parquet`, 275.810 estructuras distintas):

| Grupo | Verdades que están en el train | Lectura |
|---|---|---|
| np250 | **248 de 250** | inservible para validar cualquier juez entrenado con el train |
| p294 | **0 de 294** | limpio |
| p63 | **0 de 63** | limpio |

**La parte utilizable del panel son p294 + p63 = 357 moléculas**, y no hace falta abrir la reserva de
confirmación R32: ninguna de esas 357 verdades estuvo en el train oficial, así que tampoco pudo estar en
R32-fit, que es un subconjunto suyo. **No se abrió R32-confirmación ni R27/R21/R22.**

Esto es mejor de lo que parece: p294 y p63 son justo los grupos difíciles, donde está todo lo que falta.

### Cómo queda el premio del puesto 2 en la parte limpia

| | 357 moléculas limpias |
|---|---|
| MRR@25 | 0,44106 |
| Cabezas ya correctas | 111 |
| **Verdad en el puesto 2** | **54** → ganarlas todas vale **+0,0756** aquí |
| Verdad en los puestos 3 a 5 | 51 |
| Verdad en los puestos 6 a 25 | 56 |
| Fuera de la lista | 85 |
| Valor de cada cabeza correcta | 0,00280 |

Nótese que el riesgo por cabeza **sube** al restringir el panel: 0,00280 en vez de 0,00165. Una regla que
rompa dos cabezas aquí cuesta 0,0056.

## 2. El bloqueo: R34 no está en esta máquina

`experiments/r34_structural_finetuning/` contiene **solo tres archivos de texto**: `PROTOCOL.txt`,
`RESULTS.txt` y `COMPLETED_REVIEW.json`. Es el expediente del experimento, no el experimento.

Lo que busqué y no existe:
- **Pesos.** Ningún `.pt`, `.ckpt` ni `.safetensors` de R34 en el repositorio, en `C:\casmi_data`, en
  `Documents\KAGGLE` ni en `Documents` en general (busqué todos los archivos de pesos de más de 5 MB del
  disco: los que hay son de otros experimentos, DLM, SpecBridge, UltraMS, ms_gpt y similares).
- **Código.** Ninguna fuente `.py` del repositorio menciona `r34` ni `fp4096`.
- **Las listas de identidades** de fit e interna de R34, que el control de fuga habría necesitado si el
  cruce con el train no hubiera salido ya concluyente.

`COMPLETED_REVIEW.json` guarda un `checkpoint_replay_sha256`, lo que confirma que los pesos **existieron**
y fueron verificados, pero el archivo que resumía ya no está aquí. Encaja con el protocolo, que dice que
los pesos de las pruebas técnicas se descartan, y con que el repositorio excluye binarios grandes.

**Conclusión: los pasos 2 y 3 no se pueden ejecutar como están escritos.** No hay checkpoint que congelar
ni puntaje R34 que calcular. No lo he improvisado con otro modelo haciéndolo pasar por R34.

## 3. Lo que sí se puede hacer, si se quiere seguir esta vía

La idea de fondo es correcta y sigue siendo la única viable: **el puesto 2 solo se cobra con evidencia
nueva**, porque las features de dentro ya las usó la fusión para decidir el puesto 1 (ver
[swap_rank2.md](swap_rank2.md)). Los jueces independientes que **sí** están en el disco son SpecBridge
(entrenado en MassSpecGym), UltraMS y el decodificador DLM, y ninguno está en la pila pública.

Pero antes de usar cualquiera de ellos hay que resolver la cuestión que R34 tenía resuelta por diseño:
**la procedencia de sus datos de entrenamiento**. Varios modelos públicos de espectrometría se entrenaron
con NIST20, y nada entrenado con NIST puede entrar en un envío. MassSpecGym es un banco público sin NIST,
así que SpecBridge es el candidato más defendible, pero hay que confirmarlo antes de medir, no después.

**Decisión pendiente:** ¿reconstruir R34 desde el protocolo (son 8 épocas de entrenamiento, cabe en el
fin de semana con la GPU local pero consume todo el fin de semana), o usar SpecBridge como juez
independiente tras confirmar que no vio NIST?
