# CASMI 2026, ronda 14: un puntuador de plausibilidad de productos naturales que venga completo (12-dic-2026, ~03:55 UTC)

**Pedido:** la LSTM de COCONUT (S-2 de la ronda 13) se descartó porque no se pudo reconstruir su vocabulario. Buscar otro puntuador de plausibilidad que venga completo y usable, sin descargas ni vocabularios que armar.

## 1. Ya lo tenemos instalado: el NP-likeness score de RDKit

**Dato, verificado por mí en este contenedor con RDKit 2026.09.3:**
- `rdkit/Contrib/NP_Score/npscorer.py` más `publicnp.model.gz` vienen **dentro del propio wheel de RDKit**, el mismo que Kaggle ya carga como wheel de la métrica.
- El modelo tiene **266 104 entradas**, cada una un entorno de átomo (Morgan radio 2) con su contribución a la "naturalidad", ajustado con productos naturales reales contra moléculas sintéticas.
- Velocidad: **53 µs por molécula** una vez parseada. Para 400 consultas por 25 candidatos son milisegundos.
- Sin internet, sin descarga, sin vocabulario, sin pesos aparte. Es un diccionario y una suma.
- Fuente del método: [Ertl 2008 y la reimplementación abierta](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3436723/).

**Dato de mi propio diagnóstico, y es negativo:** probé los cinco O-metil isómeros de la quercetina y el orden del NP score **no sigue** lo que ocurre en la naturaleza.

| Isómero | Frecuencia en la naturaleza | NP score |
|---|---|---:|
| azaleatina, 5-OMe | rara | **1,674** (el más alto) |
| 3-OMe | común | 1,605 |
| isorhamnetina, 3'-OMe | muy común | 1,566 |
| tamarixetina, 4'-OMe | común | 1,545 |
| ramnetina, 7-OMe | común | **1,440** (el más bajo) |

**Inferencia:** el NP score sí separa isómeros de posición, con un rango de 0,23 entre el mayor y el menor, así que como columna tiene varianza. Pero en este caso de cinco moléculas la dirección es la contraria a la esperada. Mi caso es pequeño y elegido a mano, no es una medición. Lo que dice es que **no se puede adoptar el NP score como prior de sitio sin medirlo**, y que si se mide hay que dejar que el peso tome signo negativo.

**Lo que sí es sólido:** es el puntuador completo y gratis que el pedido buscaba, y se puede probar hoy sin tocar nada del entorno de Kaggle.

## 2. La alternativa sin ninguna descarga: el prior de sitio sacado de train

**Dato:** el stack ya tiene en caché las **277 566 estructuras del train público** (lo registra R35). Son productos naturales reales con sus decoraciones reales.

**Inferencia:** se puede construir el prior de sitio contando, sobre esas estructuras, con qué frecuencia aparece el entorno radio-1 o radio-2 del átomo que lleva un grupo determinado (hexosa, metilo, acilo). Es el mismo mecanismo que el NP score, pero:
- ajustado a productos naturales, no a "natural frente a sintético";
- condicionado al grupo que el VT está pegando, que es la pregunta real;
- sin ninguna descarga ni dataset nuevo, porque la caché ya está dentro del notebook.

Esto reemplaza al S-4 de la ronda 13 con una fuente de datos que ya está dentro del stack, y es la propuesta que recomiendo.

## 3. Lo que busqué y no sirve

- **SAFE-GPT** (`datamol-io/safe-gpt`, Apache-2.0): tokenizador incluido y licencia buena, pero está entrenado con moléculas tipo fármaco de ZINC y UniChem. Mide parecido a fármaco, no a producto natural, que es justo lo contrario de lo que necesitamos.
- **ChemGPT** (`ncfrey/ChemGPT-4.7M`): entrenado con PubChem10M, sin licencia declarada en su página, y usa SELFIES. Mismo problema de dominio.
- **No encontré ningún modelo de lenguaje de productos naturales con pesos y tokenizador publicados juntos.** La LSTM de COCONUT de Tay 2023 era la candidata y ya falló por el vocabulario. Las búsquedas de "COCONUT" en Hugging Face devuelven el método de razonamiento latente de otro campo, no química.
- **SAScore**, también dentro del wheel de RDKit, es accesibilidad sintética. En mi prueba su rango entre los cinco isómeros fue de 0,07 contra 0,23 del NP score, así que casi no distingue posiciones. Sirve como control, no como señal.

## 4. Corrección sobre el margen del VT

**Dato que llegó de experimentos:** el autor del VT midió que sus candidatos solos valen alrededor de 0,02 en el público.

**Inferencia:** eso acota lo que puede ganar cualquier reordenamiento *dentro* del bloque VT. Si todo el bloque aporta ~0,02, reordenar sus 8 puestos tiene un techo de unas pocas milésimas. Es una ganancia real pero pequeña, y hay que decirlo antes de gastar cupo en ella. El techo más alto sigue estando en que entren candidatas que hoy no entran, no en permutar las que ya están.

## Propuestas medibles, actualizadas

| Id | Qué | Medición | Criterio | Costo |
|---|---|---|---|---|
| **S-2b** | NP score de RDKit como columna del bloque VT, z(VT) + w·z(NP), **permitiendo w negativo**, elegido en una mitad del panel y confirmado en la otra | ΔMRR del bloque en el panel enmascarado | ΔMRR > 0 con IC95 que no cruce 0, en la mitad de confirmación | Muy bajo: ya está instalado, milisegundos |
| **S-4b** | Prior de sitio contado sobre las 277 566 estructuras de train que ya están en caché, condicionado al grupo que pega el VT | Igual, entre isómeros de posición del mismo padre | Igual | Bajo: CPU, sin descargas |

Las dos son reversibles y no cambian qué moléculas entran a la lista. Recomiendo S-2b primero porque no necesita construir nada, y S-4b después porque es la que tiene la hipótesis más defendible. Con el techo de 0,02 del punto 4, ninguna de las dos justifica gastar cupo salvo que el panel enmascarado dé una mejora clara.
