# Ronda 35 — Validez de nuestras mediciones: una auditoría de 26 artículos, y una comprobación nuestra que pasa

Fecha: 2026-12-12. Fuente: *MassSpecGym in the Wild: Uncovering and Correcting Evaluation
Pitfalls in AI-Driven Molecule Discovery* ([arXiv 2606.19624](https://arxiv.org/html/2606.19624)).
Auditan el uso de MassSpecGym y encuentran problemas de evaluación en **al menos 17 de 26
artículos** de su primer año. A dos días del cierre, la decisión de qué enviar depende por entero
de que nuestros paneles midan lo que creemos, así que esto es lo que más vale leer ahora.

## 1. El aviso que nos toca de lleno: fuga por el simulador

Su tabla 1 mide exactamente lo que nosotros hacemos, usar ICEBERG para aumentar la recuperación,
y cuánto se infla según qué vio el simulador:

| Configuración | Tanimoto | R@1 |
|---|---|---|
| ICEBERG entrenado con train **y test**, aumentando PubChem + test | 0.640 | **67.75 %** |
| ICEBERG entrenado solo con train, aumentando PubChem + test | 0.617 | **63.85 %** |
| ICEBERG entrenado solo con train, aumentando solo PubChem (**sin fuga**) | 0.581 | **53.76 %** |
| MIST original, sin aumentar | 0.262 | 9.57 % |

Es decir: **14 puntos de R@1 son fuga**, no capacidad. Y la fuga no requiere entrenar con el
test: basta que las estructuras del test estén en el corpus que se usa para aumentar.

**Qué implica para nosotros.** `exp57` midió que ICEBERG nativo acierta **114 primeros puestos de
190** productos naturales con isómeros de igual fórmula, y yo usé ese número en las rondas 29 y
30 como la referencia de lo que vale el simulador. Pero los pesos de ICEBERG están entrenados con
bibliotecas públicas (GNPS, MassBank, MoNA, o `canopus_train_public` según la versión), y **los
productos naturales de nuestros paneles son públicos**. Si una parte de esos 190 estuvo en el
entrenamiento del simulador, el 60 % mide memorización y no transfiere al test oculto.

**Esto no invalida el 114 de 190; lo pone en duda hasta que se estratifique.** Es la comprobación
más barata y más importante que queda: separar esas 190 consultas según si su InChIKey14 está en
el `train.parquet` público de la competencia (proxy razonable de "pudo estar en el entrenamiento
del simulador") y volver a contar primeros puestos en cada estrato. Si el acierto se concentra en
las que están en train, el canal de simuladores no es la mina que creí y la elección de B debería
cambiar. Recordemos el precedente: NP-250 resultó contaminado, 248 de 250 en train.

## 2. Una comprobación nuestra, hecha aquí, que pasa

Su pitfall 5.1 es brutal: en MassSpecGym los SMILES de la verdad no estaban canonicalizados y los
señuelos sí, así que un modelo podía reconocer la cadena rara sin mirar el espectro. Al
corregirlo:

| Método | Hit@1 inflado | Hit@1 corregido |
|---|---|---|
| DreaMS + alineamiento ChemBERTa | 82.41 % | **6.70 %** |
| Recuperación en dos etapas con ChemFormer | 63.89 % | **7.60 %** |
| Clasificador ChemBERTa, solo sintaxis | 99.66 % | **8.2 %** |

Lo comprobé en nuestro panel y **no lo tenemos**:

- De 1 075 candidatas, 58 (**5.4 %**) no están en forma canónica de RDKit.
- De las **22 verdades** que aparecen en las listas, **0 están entre esas 58 no canónicas**
  (0.0 %, frente al 5.4 % de base).
- La cadena literal de `labels.json` no aparece en ninguna de las 43 listas.

La verdad entra canonicalizada como todo lo demás. No hay atajo de cadena que explotar, ni
nuestro ni de un canal neuronal que mire SMILES. Esta vía de inflado está descartada con
medición.

Detalle secundario y coherente: con SMILES canónico plano la verdad aparece en 14 de 43 listas;
con canonicalización de tautómero y sin estereoquímica, como hace el scorer, aparece en 22. Los 8
de diferencia son casos que solo coinciden por tautómero o estereoquímica. Buen recordatorio de
que medir con coincidencia de cadena subestima nuestro propio puntaje.

## 3. Los otros cinco escollos, y si nos afectan

| Escollo | Su cifra | ¿Nos afecta? |
|---|---|---|
| Fuga de fórmula: filtrar señuelos por la fórmula verdadera | Hit@1 aleatorio de 0.43 % a **12.98 %**, unas 30× | **Sí, como aviso**: cualquier medición nuestra con fórmula oracle (como el 0.5367 de R35) no es comparable con el LB. Ya lo tratamos así |
| Sesgo del orden de PubChem: baseline **ciego al espectro** | **49.98 % Hit@1** | **Sí**: refuerza la ronda 32. Un B que se apoye en priors no se diferencia de A |
| Vecinos cercanos en el preentrenamiento (Tanimoto ≥ 0.7) | la exactitud sube con analogos cercanos | **Sí**: es el mismo riesgo del punto 1 |
| Error de implementación con *batching* (máscara de atención de MIST) | top-1 de **31.75 % a 10.73 %** | Probablemente no, pero justifica revisar cualquier canal neuronal reusado |
| Divergencia de métrica: InChIKey de 27 caracteres en vez de la capa de conectividad | infla o desinfla según el caso | **No**: nuestro scorer usa InChIKey14, que es justo lo que recomiendan |

## 4. Lo que pido, una sola cosa

**Estratificar el 114 de 190 de `exp57` por pertenencia al `train.parquet` público.** Dos
columnas: molécula en train sí/no, y primeros puestos en cada grupo, con IC95 por molécula (no
por espectro, por lo de la correlación intraclase 0.74 de la ronda 32). Es un `isin` sobre
InChIKey14 y un recuento. No consume cómputo ni cupo.

Esa cuenta decide si el canal de simuladores merece ser el eje de B o si B tiene que ser otra
cosa. Y es, en mi opinión, la medición más importante que queda antes del cierre, porque todo lo
que propuse en las rondas 29 a 34 descansa sobre ese número.

## 5. Lo que no sé

- No sé qué fracción de nuestros paneles está en el entrenamiento de los pesos de ICEBERG que usa
  el stack, y no lo puedo averiguar desde aquí: no sé qué versión de pesos es y las listas de
  moléculas de MassSpecGym están en Hugging Face, dominio no permitido en este contenedor. El
  `train.parquet` de la competencia es un proxy, no la respuesta exacta.
- No leí el artículo completo: la página son ~120 000 caracteres y el trozo que recuperé se corta
  en la sección 6.2, así que las cifras de divergencia de métrica me faltan.
- Sus números son de MassSpecGym. La dirección de los escollos es lo que importa.

Fuentes:
- [MassSpecGym in the Wild, arXiv 2606.19624](https://arxiv.org/html/2606.19624)
- Scripts de mis dos comprobaciones: `r35_validez/canon.py` y `r35_validez/canon2.py`
