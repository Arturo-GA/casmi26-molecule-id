# CASMI 2026, cuarta ronda: ideas más alejadas que se pueden medir antes del 14-dic (10-dic-2026, ~04:10 UTC)

Pedido de Arturo: no cerrar la búsqueda y ampliarla a cosas alejadas, que se conviertan en experimentos.

## 0. Qué cambió en el foro en las últimas horas (dato)

- **766558 / 766560 (cosmorin, publicado 03:29–03:32 UTC de hoy):** 0,531 → **0,532 público** (envío 59614013, puesto 300). El cambio es una sola celda al final del stack 0,531 público (ozertuu / sanpier):
  - Fusión "Hybrid Z-RRF" (`0.75·z + 0.25·RRF_k4`, `w_log=0.31`) de 12 puntuadores.
  - Se aplica **solo a los puestos 2–25** (KEEP1, el primer puesto no se mueve).
  - No toca las listas con biblioteca ≥ 0,80.
  - Si algo falla, deja la salida base sin cambios.
  - Pesos: 55 % para 8 puntuadores propios entrenados con train.parquet, en el dataset público [cosmorin/casmi26-neon-3neural-scorers](https://www.kaggle.com/datasets/cosmorin/casmi26-neon-3neural-scorers) (CC0). 45 % para los puntajes V10/V9/V7/V11 de jnliang que el stack base ya exporta.
  - El notebook se hace público después del cierre, pero la receta está escrita en el post.
- **Divulgaciones de equipos (766292 Pink Matter, 766307 GODGOD3, 766212 kreggscode, 765986 zhenruiweng).** Ninguna revela un componente fuera de lo conocido. Todas usan el mismo stack público: FPNet, scorers v1/v2/v80/x1full, ICEBERG/GLACIER con pesos de serie, DreaMS, LightGBM de análogos, priors de NP y popularidad.
  - zhenruiweng declara un **GLACIER afinado con train.parquet**. Es la misma línea H1 que aquí dio 0,231.
  - Pink Matter añade un ranker "Engine 2" de seis semillas con pool reconstruido (ChEBI, LIPID MAPS, PubChemLite, COCONUT). También añade **referencias espectrales reconstruidas: MassBank 2026.03 y once colecciones GNPS bajadas el 6-dic**.
  - GODGOD3 tiene montajes opcionales de "refresh" (MassBank open 2026-11, open MS/MS, COCONUT 2026-09, PubChemLite) para los puestos 2–25, apagados por defecto.

Inferencia: la cola alta del tablero se explica por combinaciones del stack público más ajuste fino, no por una familia nueva que se nos haya escapado. No encontré un post que lo contradiga.

## 1. Barrido de campos vecinos (agente, solo web)

| Idea | Fuente | Veredicto |
|---|---|---|
| Re-puntuación tipo Percolator / COSMIC (SVM o GBM semisupervisado con señuelos sobre el propio test) | [COSMIC](https://pubmed.ncbi.nlm.nih.gov/34650271/), [MS2Rescore](https://pypi.org/project/ms2rescore/) | Es un stacker. Ya está medido en la familia de rankers. Los señuelos fáciles no enseñan a separar isómeros cercanos. Descartada. |
| Test-time tuning con vecinos de train | [TTT LMs, ICLR 2026](https://arxiv.org/abs/2510.23746) | La versión de generación ya falló (exp71). La versión discriminativa sobre FRNet no está probada. Ver E-C. |
| DreaMS congelado + cabeza al espacio ChemBERTa (SpecBridge) | [2601.17204](https://arxiv.org/abs/2601.17204) | Ya está descartada en el backlog: cae a 6,7 % al corregir el benchmark. |
| Pérdida listwise / contrastiva con isómeros | [ms-mole](https://github.com/gdewael/ms-mole) | FRNet ya entrena con `listwise_loss` (exp53/assets/model.py:113). Descartada. |
| Rasgos de factibilidad relativos al candidato + LightGBM | [2611.28096](https://arxiv.org/abs/2611.28096) | Los propios autores dicen que no aprende discriminación estructural. FRNet ya anota fragmentos. Descartada. |
| CASE (RMN/IR), expansión de consulta tipo Rocchio, agentes LLM | — | Sin transferencia útil o ya cubierta por propagación y hermanas. |

## 2. Experimentos propuestos (para el hilo de experimentos)

### E-A. Fusión "Neon" de cosmorin en los puestos 2–25 sobre nuestro final FRNet + cola — barata, medible hoy

- **Mecanismo:** la misma celda de 766558, pero aplicada a nuestras listas.
  - El primer puesto queda congelado.
  - Se mantiene la protección de biblioteca ≥ 0,80.
  - La cola Exp19 y la reserva de fusión ocupan los puestos 22–25 y la fusión Neon solo reordena los puestos 2–21. Otra opción es medir ambas variantes.
- **Por qué podría mover el MRR:** con el primer puesto fijo, solo puede mejorar o empeorar los puestos 2–25. Su ganancia pública declarada es +0,001. Eso equivale a ~1 molécula de 124 subiendo del puesto 3 al 2, o a ~2–3 subiendo del 5 al 3.
- **Coste:** 2–4 h. Inferencia de 8 redes pequeñas en T4 o en la GPU de casa sobre los paneles ciead / myco / rypar, más una pasada en Kaggle si se adopta.
- **Criterio de éxito:** en los replays (294 casos con verdad), MRR de los puestos 2–25 ≥ el de Exp19 solo cola, con primeros puestos idénticos por construcción. Se adopta solo si el número de verdades que suben es mayor que el de las que bajan.
- **Objeción más fuerte:**
  - +0,001 en público está dentro del ruido.
  - La ficha del dataset está vacía. La procedencia de los pesos ("zero-leakage", entrenados con train.parquet) es solo palabra del autor y no hay código de entrenamiento. Riesgo de elegibilidad bajo, pero no nulo.
  - Además pertenece a la familia de colas, no es una idea "alejada".

### E-B. Biblioteca espectral refrescada (MassBank 2026.11 / GNPS 6-dic) contra los espectros del test visible — barata, potencialmente la de mayor impacto

- **Mecanismo:** si alguna molécula del test tiene ahora un espectro de referencia depositado después de la extracción de `extlib-gnps-full`, pasa de clase 2/3 a clase 1. Un acierto en el primer puesto vale +1/400 en el privado.
- **Recursos públicos** (citados en las divulgaciones): `markbarney/casmi26-massbank-open-202611` (CC BY 4.0), `sergiomalv/casmi-open-msms-spectra` (CC BY-SA 4.0, espejos de NIST eliminados aguas arriba) y `yehortelnov/pm-v2-reconstructed-inputs` (licencias por registro).
  - **Antes de usarlos:** filtrar NIST por campo de fuente y comprobar que no haya registros de CASMI o Enveda que filtren la respuesta.
- **Coste:** 2–3 h en CPU.
- **Prueba:** coseno ≥ 0,8 de los 1.213 espectros visibles contra la unión nueva menos la biblioteca actual. Hay que contar:
  - (a) moléculas con un acierto nuevo;
  - (b) cuántas de ellas tienen hoy otra estructura en el primer puesto.
- **Criterio de éxito:** (b) ≥ 2 y sin conflicto con el umbral de protección actual. Si (a) = 0, se cierra en una hora.
- **Objeción más fuerte:** lo más probable es que la unión nueva sea casi un subconjunto de la actual, porque MSnLib y el grueso de GNPS ya están en train y extlib. Además, el host curó el test para que no tenga referencias públicas fáciles. Espero (a) pequeño. Aun así es la única palanca que puede dar primeros puestos sin riesgo de pérdida.

### E-C. Test-time tuning discriminativo de FRNet (lo "alejado") — caro, prior bajo

- **Mecanismo:** sin etiquetas del test.
  1. Para cada grupo de espectros del test (k-means sobre el embedding de FRNet), recuperar los 200–500 espectros de train más cercanos.
  2. Hacer 1–3 pasos de ajuste fino de FRNet con su `listwise_loss` sobre las listas de candidatos de esos vecinos.
  3. Puntuar el grupo y restaurar los pesos.
  - Es adaptación local al vecindario químico de cada consulta, sin usar el test como etiqueta.
- **Diferencia con lo ya hecho:** exp71 era TTT de un generador de SMILES y exp57 adaptaba intensidades de un simulador. Ninguno ajusta el ranker discriminativo que hoy es nuestra mejor cabeza.
- **Coste:** 1 día de implementación y 0,5 día de GPU en casa para los paneles. En Kaggle (T4), unos 400 ajustes pequeños pueden caber dentro de las 9 h si el ajuste es de una sola capa de cabeza, pero eso hay que medirlo.
- **Criterio de éxito:** en los replays, más primeros puestos ganados que perdidos con margen (≥ +3 netos en 294) y frente a un **control con vecinos aleatorios** del mismo tamaño. Así se separa "adaptación local" de "más entrenamiento".
- **Objeción más fuerte:**
  - El artículo reporta una ganancia mínima en NPLIB1 (12,42 → 12,88 % top-1).
  - Train y test ya vienen del mismo instrumento y la misma empresa.
  - El ensamble de tres semillas de FRNet empató con el control donante, lo que sugiere que FRNet está cerca de su techo con estos datos.
  - Con 4 días es la apuesta con más probabilidad de no terminar a tiempo.

## 3. Lo que sigo sin ver (dicho sin rodeos)

No encontré ningún componente de los equipos de 0,55–0,578 que sea público y no hayamos probado. Las divulgaciones confirman que usan el mismo stack. La diferencia está en cómo combinan los puntuadores y en ajustes finos al tablero público, y eso no se puede verificar desde fuera.

Orden recomendado:

1. **E-B** primero: una hora para saber si hay primeros puestos sin riesgo.
2. **E-A** en paralelo: la ganancia es pequeña, pero no puede perder primeros puestos.
3. **E-C** solo si sobra GPU después de tener los dos finales asegurados.
