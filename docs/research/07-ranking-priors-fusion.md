# 07 · Ranking: priors, fusión, compuertas y clase 3

Cómo se combinan los canales en una lista de 25. La métrica es MRR@25: el primer
puesto vale 1, el segundo 0.5, el tercero 0.33. Casi todo lo que sigue es consecuencia
de esa forma.

Etiquetas: **[paper]**, **[LB]**, **[foro]**, **[lectura]** (inferencia nuestra).

## 1. Prior de popularidad: la lección más repetida de CASMI

"Los compuestos que la gente mide suelen ser compuestos que la gente ya estudió."

Las ediciones anteriores de CASMI están resumidas en
[`../PAST_COMPETITIONS.md`](../PAST_COMPETITIONS.md), con la conclusión de que el prior
es enorme cuando los compuestos son conocidos y nulo cuando son oscuros. Aquí van
las cifras que lo sostienen y dos fuentes que allí no están (MetFrag y el prior
taxonómico).

Lo que dice la literatura **[paper]**:

- **MetFrag** (Ruttkies et al. 2016): con PubChem, ordenar solo por número de
  referencias y patentes ya pone primero al 65 % de los compuestos; añadir
  fragmentación y tiempo de retención lo lleva al 69 % (PubChem) y al 87 %
  (ChemSpider). Los autores resumen el salto como "de 22 % a 89 % de top-1" al sumar
  referencias y tiempo de retención a la fragmentación.
- **CASMI 2016** (Schymanski et al. 2017): con solo fragmentación in-silico, los
  mejores métodos lograron algo más del 30 % de top-1; con metadatos, 70 %. Un
  equipo sumaba puntos por cada base de metabolitos en que aparecía el candidato
  (HMDB, ChEBI, FooDB, DrugBank y una base local de compuestos de plantas).
- **Blaženović et al. 2017**, sobre los mismos datos: las herramientas in-silico solas
  acertaron el 17–25 %; con prioridad por presencia en bases de datos y búsqueda
  MS/MS, 87–93 %. Y la advertencia: eso solo vale para compuestos que ya están en las
  bases; para los genuinamente nuevos no ayuda.
- **Rutz et al. 2019**: en productos naturales, puntuar por coincidencia taxonómica
  entre el organismo de la muestra y el del candidato llevó los aciertos en primer
  puesto de 214 a 1 510 (de 2 107) para una librería in-silico, y de 975 a 1 508 para
  SIRIUS. El test no trae organismo, así que no es aplicable tal cual.

Lo que se midió en esta competencia (cifras del notebook v29; el resumen del notebook
v44 atribuye al mismo prior +0.002, `../PUBLIC_PIPELINES.md` §1; todas están por debajo
del ruido del LB público):

- `pop = log(1 + nº de sustancias PubChem) + log(1 + nº de artículos PubMed)`.
- En la lista solo-PubChem, `z(huella) + 0.25·pop`: **+0.004 [LB]**.
- Reordenando el top-60 de la lista principal con `z(ranker) + 0.15·pop`: **+0.010
  [LB]**. Con 0.25 en la lista principal no mejoró.
- Aplicarlo también a la lista del segundo motor (peso 0.1): 0.395 frente a 0.406
  **[LB]**, una molécula y media de diferencia en el LB público.
- Tienen artículos de PubMed enlazados el 13.2 % de las estructuras con espectro en
  train, el 22.3 % de las de COCONUT y el 3.5 % de una muestra de PubChem **[foro]**.

Por qué funciona y dónde engaña:

- Funciona como desempate entre isómeros: de 60 estructuras con la misma fórmula, las
  que alguien aisló y publicó son pocas.
- En un panel de 250 productos naturales conocidos, el prior subió el top-1 del canal
  PubChem al 93 % (MRR 0.95). En el LB dio +0.004. El panel está hecho de moléculas
  famosas; el test, no **[foro]**.
- Va en contra de la clase 3 por construcción: una molécula nueva tiene popularidad
  cero.
- Los flags de pertenencia a bases curadas (ChEBI, LIPID MAPS, NPAtlas) se ven muy
  bien en holdouts públicos y bajan el LB, porque las moléculas de los holdouts están
  sobrerrepresentadas en esas bases **[foro]**. Un prior de NP-likeness como criterio
  de orden dio 0.037 de MRR (RESEARCH.md).

Lectura: el prior va como **término aditivo pequeño sobre un score estandarizado**,
nunca como feature libre de un ranker entrenado en moléculas conocidas, que le daría
un peso enorme.

## 2. Fusión de motores

Dos pipelines construidos por separado se equivocan en moléculas distintas. Un equipo
reordenó los puestos 2–25 por Tanimoto al mejor hit en vez de por probabilidad del
ranker: mismo score (0.324), pero los conjuntos elegidos diferían en ~90 % de las
filas **[LB]** (hilo [742088](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/742088)). Dos señales con el mismo total y respuestas distintas
se suman.

Fusión por rangos recíprocos (Cormack et al. 2009), como en los notebooks públicos:

```
score(c) = 1/(3 + r_principal) + 0.6/(3 + r_segundo)
```

- 0.390 → 0.413 al pasar a la base v4n y añadir el segundo motor con esta fusión
  **[LB]**. El resumen de v44 atribuye a la fusión sola +0.008.
- Un candidato que solo propone el segundo motor vale como mucho 0.6/4 = 0.15, menos
  que el tercero de la lista principal (1/6): no puede desplazar a los tres primeros.
- La fusión se aplica solo cuando no hay match fuerte de librería (`lib_max < 0.9`).
- Bajar el peso del segundo motor a 0.3: sin efecto distinguible **[LB]**.

## 3. La forma de la métrica

- Bajar una respuesta correcta del puesto 1 al 2 cuesta 0.5. Recuperar una molécula
  antes perdida y dejarla en el puesto 5 gana 0.2. **Un falso positivo que desplace a
  un acierto borra el beneficio de dos o tres rescates** (hilo [741659](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/741659)).
- Las respuestas que no quedan primeras están justo debajo: en 250 consultas de
  clase 2 simulada, 100 quedaron entre los puestos 2 y 25, de ellas 36 en el 2 y 23 en
  el 3; solo 4 faltaban del pool **[foro]** (hilo [742055](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/742055)). Los puestos 10–25 valen
  casi nada (0.04–0.1 cada uno): arriesgar ahí es gratis, pero también rinde poco.
- Una molécula del LB público vale ~0.0077 (1/130); una del test completo, 0.0025.

Consecuencias:

- **Proteger el puesto 1** cuando hay match de librería fuerte: con `lib_max ≥ 0.9` la
  lista principal queda como está.
- **Inserción por ranuras**: los candidatos de una fuente menos fiable entran en
  puestos fijos (2, 4, 6, 8, 10 si su evidencia supera con margen a la del pool; 4, 8,
  12, 16, 20 si no) en vez de competir por score. Conserva el orden relativo del
  resto.
- Deduplicar con **la clave del scorer**. ~8 % de las moléculas de un holdout tenía un
  tautómero de la respuesta con otra clave de PubChem **[foro]**; dos tautómeros o dos
  estereoisómeros en la lista son un puesto desperdiciado.
- Usar los 25 puestos, pero solo con SMILES válidos.

## 4. El ranker

Lo que usan los notebooks públicos: GBDT (HistGradientBoosting o LightGBM) sobre
31–160 features, varios modelos promediados, entrenados con filas simuladas de clase 1
y clase 2.

- Ruido por semilla: ±0.006–0.007. Fijar semillas y promediar varias; el motor
  público promedia 4.
- Features de candidato que aparecen en todos: similitud directa de librería,
  evidencia de análogo, acuerdo con la huella predicha, fracción de intensidad
  explicada por fragmentos, validez de subfórmulas, cómo se generó el candidato.
- No dar al ranker nada que revele si el candidato viene de train o de COCONUT, ni la
  librería de origen (STRATEGY.md, capa 0).
- Dos rankers mezclados (uno por tipo de evidencia) aparecen en varias recetas; el
  beneficio es de diversidad, como en la fusión.

Lo que NIST hace distinto **[paper]** y vale como feature: la confianza no depende
solo del mejor score sino del **hueco con el siguiente** (Stein 1994, citado en Cooper
2019: "puntuaciones más altas y un hueco mayor antes de las siguientes aumentan la
confianza") y del número de picos emparejados. Li 2021 recomienda lo mismo: ordenar
por diferencias de score y considerar varias moléculas con scores cercanos.

Para nosotros **[lectura]**: features de lista, no solo de candidato. Margen entre el
primero y el segundo de cada canal, número de candidatos dentro de 0.05 del mejor,
tamaño del grupo de la misma fórmula. Son las que le dicen al ranker cuándo fiarse.

## 5. Clase 3: generar sin romper lo demás

Qué se sabe **[LB]** / **[foro]**:

- Generador de clase 3 mucho más amplio: −0.024.
- Derivados de análogos fuertes (±O, ±CH₂, ±hexosa, +acetilo, ±2H): 0.337 → 0.335.
- Insertar candidatos generados solo en moléculas predichas como nuevas: sin ganancia.
- Simular clase 3 borrando la respuesta del pool sobreestima el alcance ~3× frente a
  moléculas realmente ausentes de las bases.
- Los LLM de propósito general son malos en esto: uno puso la respuesta correcta
  última entre las dihidroxiantraquinonas que propuso (hilo [745468](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745468)).

Qué reporta la literatura de generación *de novo* **[paper]**:

| Método | Resultado | Condición |
|---|---|---|
| MSNovelist (Stravs et al. 2022) | 25 % de estructuras correctas en primer puesto, 45 % recuperadas (GNPS); 26 % y 57 % en CASMI 2016 | parte de la huella predicha por CSI:FingerID |
| MS2Mol (Enveda, Butler et al.) | 21 % dentro de "coincidencia cercana" y 62 % con similitud significativa en EnvedaDark (226 productos naturales ausentes de las bases); mucho más alto en el 10 % de predicciones más confiadas | modelo de Enveda, no público |
| FRIGID (arXiv 2604.16648) | 18.3 % top-1 en MassSpecGym y 25.0 % en NPLIB1 (DiffMS: 2.3 % y 8.3 %) | **fórmula conocida**; 6.6–86 s por espectro |

Dos cosas a notar. Primero, el propio host construyó EnvedaDark y MS2Mol: la clase 3
es el problema que le interesa. Segundo, incluso el mejor generador acierta una de
cada cuatro o cinco **con la fórmula dada**. Con ~39 % del test en clase 3 (estimado),
un generador perfecto en ese nivel aportaría como mucho ~0.08 si pusiera todos sus
aciertos primeros y no desplazara nada.

FRIGID usa un truco reutilizable: genera, simula el espectro de cada generado con
ICEBERG, detecta qué átomos producen fragmentos que no están en el espectro medido
("fragmentos alucinados"), re-enmascara esa parte y vuelve a generar. Es decir,
**el simulador como juez del generador**.

Regla de inserción **[lectura]**, derivada de lo anterior:

1. Generar solo cuando la evidencia de librería es débil (`lib_max` bajo) **y** hay
   análogos fuertes con ΔM en la lista de transformaciones conocidas.
2. Pocos candidatos (decenas), todos con la fórmula que exige la masa.
3. La cola (puestos 16–25) es segura pero casi no vale: aunque toda la clase 3 se
   acertara en el puesto 16 sumaría +0.024 ([`../ARCHITECTURES.md`](../ARCHITECTURES.md)
   §1.1). Un candidato generado solo rinde si entra arriba, y solo debe entrar arriba
   con una probabilidad calibrada de que la respuesta esté fuera del pool (§3.7 del
   mismo documento) o cuando el simulador de espectro lo prefiere con margen claro
   dentro de su grupo de fórmula.
4. Medir por separado: respuestas nuevas ganadas y respuestas existentes desplazadas.

## Reglas

- **K1.** Prior de popularidad como término aditivo pequeño (0.15–0.25) sobre el score
  estandarizado; nunca sobre candidatos generados.
- **K2.** No usar flags de bases curadas ni NP-likeness como features de orden.
- **K3.** Segundo motor independiente + fusión por rangos recíprocos, con compuerta
  por `lib_max`.
- **K4.** Proteger el puesto 1 con match de librería fuerte; insertar fuentes menos
  fiables por ranuras fijas.
- **K5.** Deduplicar por la clave del scorer; 25 candidatos válidos siempre.
- **K6.** Promediar semillas del ranker; features de margen y de tamaño de grupo.
- **K7.** Candidatos generados: pocos, juzgados por el simulador, y arriba solo con
  probabilidad calibrada; la cola sola no paga.
