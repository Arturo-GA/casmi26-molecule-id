# CASMI 2026, ronda 13: fuentes nuevas para moléculas ausentes de los catálogos (clase 3) (12-dic-2026, ~03:40 UTC)

**Pedido:** fuentes distintas a lo ya propuesto para las verdades que no están en PubChem ni en COCONUT. Cubre otras bases, reglas de biotransformación, generación desde el espectro, CASMI anteriores y Enveda. Lo de Kaggle lo cubre otro hilo; aquí solo dejo dos datos de las divulgaciones que vi de paso.

**Restricción de todo lo propuesto:** se mide solo en el panel enmascarado (Q-1), es decir, borrando la verdad T de todos los catálogos.

## Hallazgos

### 1. Biblioteca generada de 67 millones de productos naturales (Tay et al., *Sci Data* 2023)

**Dato:**
- Una LSTM entrenada con el 80 % de COCONUT (enero de 2022) muestreó 100 millones de SMILES; quedaron 67 millones válidos, únicos y con aspecto de producto natural.
- **Reprodujo el 37 % (30 229 de 81 384) de los productos naturales que se reservaron y que el modelo nunca vio.**
- Está en figshare (10.6084/m9.figshare.c.6482266) con un JSON de descriptores, la lista de SMILES, el modelo `coconut_rnn_model.pt` y las listas de entrenamiento y reserva. El artículo es CC BY 4.0; la licencia del dataset no figura en la página.
- Fuente: [PMC10199072](https://pmc.ncbi.nlm.nih.gov/articles/PMC10199072).

**Inferencia:**
- Es la fuente más directa de candidatos de clase 3 que he visto: estructuras plausibles fuera de COCONUT, con una tasa de acierto medida.
- El costo es la dilución: unas 100 veces más candidatos por ventana de masa. Solo sirve como capa restringida, por ejemplo vecinos por huella de los análogos espectrales o candidatas con logit alto de FRNet, nunca como catálogo abierto.

### 2. La frecuencia o verosimilitud de un modelo de lenguaje químico como prior (Skinnider, DeepMet, bioRxiv 2024)

**Dato:**
- Una LSTM entrenada con 2046 metabolitos humanos, de la que se muestrearon mil millones de SMILES.
- Si se ordena por frecuencia de muestreo y solo con la masa (±10 ppm), el metabolito reservado sale primero en el 29 % de los casos, entre los 3 primeros en el 51 % y entre los 10 primeros en el 72 %.
- Combinado con el espectro predicho por CFM-ID, sale primero en alrededor del 50 %.
- Fuente: [bioRxiv 2024.11.13.623458](https://www.biorxiv.org/content/10.1101/2024.11.13.623458.full.pdf).

**Inferencia:**
- La parte del VT donde perdemos es ordenar los derivados de una misma fórmula.
- La verosimilitud de un modelo de lenguaje entrenado con productos naturales (el `coconut_rnn_model.pt` del hallazgo 1 sirve) es un prior independiente de lo que ya usa el VT, que es el ajuste de huella más el prior de ruta.

### 3. Prior del sitio de modificación (BAM y GNN-SOM, grupo Hassoun; *Anal Chem* 2025 y *Bioinformatics* 2023)

**Dato:**
- BAM aplica en un solo paso las reglas de RetroRules (42 307 reglas únicas) sobre un vecino anotado de la red molecular con coseno modificado > 0,8.
- Ordena los derivados por la probabilidad de que el átomo modificado sea sitio de metabolismo, según GNN-SOM.
- **Cuando la verdad estaba entre los derivados, quedó primera en el 57,7 % de los casos (rango medio 2,1).**
- GNN-SOM se entrenó con KEGG RPAIR (sin NIST). Su código es abierto con licencia MIT: [HassounLab/BAM](https://github.com/HassounLab/BAM) y [GNN-SOM](https://github.com/HassounLab/GNN-SOM).
- Fuentes: [PMC11841678](https://pmc.ncbi.nlm.nih.gov/articles/PMC11841678/) y [PMC9991054](https://pmc.ncbi.nlm.nih.gov/articles/PMC9991054).

**Inferencia:**
- El VT aplica cada edición "en todo sitio químicamente válido", así que fabrica isómeros de posición que el espectro apenas distingue.
- Un prior de sitio es exactamente lo que le falta. GNN-SOM está entrenado con enzimas de KEGG, no con decoraciones de plantas, así que la versión barata y más pertinente sería un prior empírico sacado de COCONUT: cuántas veces aparece en productos naturales conocidos el entorno del átomo donde se agregó cada grupo (hexosa, metilo, acilo).

### 4. FOAM: algoritmo genético con fórmula fija, puntuado con ICEBERG (grupo Coley, arXiv 2602.07709, 2026)

**Dato:**
- Parte de estructuras de PubChem con la misma fórmula, quitando la verdad, y las muta y cruza conservando la fórmula. Puntúa cada candidata por la similitud entre el espectro que predice ICEBERG y el observado.
- Con ICEBERG entrenado con NIST'20, la verdad aparece durante la búsqueda en el 68,1 %, queda entre las 10 primeras en el ~31 % y primera en el ~11 %.
- El código tiene licencia MIT ([coleygroup/foam](https://github.com/coleygroup/foam)) y acepta semillas propias. Los pesos de ICEBERG entrenados con MassSpecGym están en Zenodo; los de NIST no se publican.
- El tope es de 1500 llamadas a ICEBERG por consulta.

**Inferencia:**
- Encaja con lo que ya tenemos (ICEBERG público del stack y semillas de VT o del catálogo con la fórmula del líder), pero es lo más caro de esta lista.
- Sus cifras vienen de un ICEBERG entrenado con NIST, que no podemos usar, así que con el nuestro rendiría menos.
- Para 400 consultas son hasta 600 000 llamadas a ICEBERG. Solo sería viable para el subconjunto sin coincidencia de biblioteca y con poco tiempo.

### 5. Más reglas de biotransformación (MINE 2.0 / Pickaxe y RetroRules)

**Dato:**
- MINE 2.0 tiene 500 reglas generalizadas que cubren el 93 % de las reacciones de MetaCyc.
- RetroRules tiene unas 350 000 reglas.
- En las divulgaciones de Kaggle, un participante (mikemordetsky, 765883) declara un generador propio con reglas de MINE sobre las estructuras de train.

**Inferencia:**
- Nuestro generador de análogos y el VT usan unas 25 ediciones escritas a mano.
- Las reglas de MINE son sobre todo de metabolismo primario. Su valor para la clase 3 depende de cuántas verdades enmascaradas recuperan y que el VT no, y eso hay que medirlo antes de usarlas.

## Lo que revisé y descarto por ahora

- **Generación de novo desde el espectro** (MSFlow 2026, MS-GPT 2026, ajuste en tiempo de prueba de 2025, DiffMS, MADGEN):
  - Las cifras altas de MSFlow (top-1 del 44,7 % en NPLIB1) salen de un decodificador preentrenado con COCONUT, HMDB y otras bases. Para nuestra clase 3 eso equivale a memorizar catálogo, no a inventar.
  - Todos necesitan la fórmula. MSFlow es de uso no comercial.
  - Un preprint de 2026 ([bioRxiv 2026.05.03.722532](https://www.biorxiv.org/content/10.64898/2026.05.03.722532v1.full.pdf)) muestra que un modelo que solo mira la estructura, sin espectro, saca 9,5 % de top-1 en MassSpecGym. Con esa referencia, las cifras publicadas son poco confiables.
- **PRISM de Enveda:** se entrenó con 1200 millones de espectros, la mitad propietarios, y no tiene pesos públicos.
- **CASMI 2022:** la página de resultados solo da porcentajes; el mejor 2D fue un 38 %, sin un método específico para estructuras nuevas.
- **Otras bases de productos naturales** (SuperNatural 3, NPAtlas, CMNPD, StreptomeDB): COCONUT 2.0 ya las agrega, así que el aporte marginal esperado es bajo y no verifiqué el solapamiento.
- **Post 759307 de Kaggle:** ya lo cubrí antes y es un codificador de juguete.

## Propuestas medibles para experimentos, por costo

| Id | Qué | Medición en el panel enmascarado | Criterio de éxito | Costo |
|---|---|---|---|---|
| **S-2** | Verosimilitud de la LSTM COCONUT (hallazgo 2) como columna del bloque VT: z(VT) + w·z(logP_LM), con w elegido en una mitad y comprobado en la otra | Rango de T entre los candidatos del VT; ΔMRR del bloque | ΔMRR > 0 con IC95 que no cruce 0 y más victorias que derrotas | Bajo: bajar un .pt y puntuar unos miles de SMILES en CPU, ~1–2 h |
| **S-4** | Prior empírico de sitio (hallazgo 3): log-frecuencia en COCONUT del entorno radio-1 del átomo donde se aplicó la edición | Igual que S-2, entre isómeros de posición del mismo padre | Igual | Bajo: CPU, ~2–3 h con el VT ya instrumentado |
| **S-1** | Capa de clase 3 desde la biblioteca de 67 millones, limitada a candidatas con Tanimoto alto a los análogos espectrales | **Solo verdades del panel que estén en la lista reservada del generador** (si no, el modelo la memorizó); cobertura frente al VT y MRR con la capa insertada | Cobertura mayor que la del VT y ΔMRR > 0 | Medio-alto: descarga grande de figshare en la PC y un índice por InChIKey14/masa |
| **S-3** | FOAM con semillas del VT, solo para consultas sin coincidencia de biblioteca | Rango de T en un subconjunto pequeño | Top-10 > VT | Alto; probablemente no cabe antes del 14-dic |

**Orden recomendado:** S-2 y S-4 primero. Son baratas, no cambian qué moléculas entran a la lista, solo el orden dentro del bloque VT, y atacan el punto débil medido (los isómeros de una misma fórmula). S-1 solo si sobra tiempo de PC para la descarga.
