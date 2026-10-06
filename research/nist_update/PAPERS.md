# Literatura por etapa del pipeline (corte: 4-oct-2026)

Unos 45 trabajos, con lo que importa para construir: arquitectura, cifras, ablaciones,
límites y si se pueden usar en la competencia. Las cifras son las que reporta cada
trabajo. De la mayoría se leyó el texto completo en arXiv, bioRxiv o PMC; donde solo se
leyó el resumen se indica. No se pudo abrir: MS2Mol (chemRxiv bloqueó la descarga), el
paper de limpieza de librerías de matchms (redirige a un muro de acceso) y la
documentación de Enveda-180.

Elegibilidad: ver `RESOURCES.md`. Regla corta: nada entrenado con NIST.

## 0. Antes de creer una cifra

**MassSpecGym in the Wild** (2026, <https://arxiv.org/abs/2606.19624>). Auditoría de los
papers que reportan sobre MassSpecGym: al menos 17 de 26 tienen fallas que invalidan sus
conclusiones. Lo que encontró:

- *Atajo por formato de SMILES.* Los SMILES verdaderos conservaban el formato de origen y
  los señuelos estaban canonicalizados con RDKit. Un modelo puede acertar reconociendo la
  cadena con formato distinto. Una alineación DreaMS + ChemBERTa baja de 82.41 % a 6.70 %
  de hit@1; una recuperación en dos etapas con ChemFormer baja de 63.89 % a 7.60 %; un
  clasificador de SMILES que no mira el espectro logra 99.66 %. Por arquitectura y cifras
  esos dos casos corresponden a SpecBridge y GLMR (la identificación es nuestra).
- *Sesgo del orden de PubChem.* Rankear por el orden por defecto de PubChem, sin mirar el
  espectro, da 49.98 % de hit@1.
- *Bug de máscara de padding en MIST.* En inferencia por lotes la máscara sumaba +1 en vez
  de excluir el padding. MIST + MolForge pasa de 31.75 % a 10.73 % de top-1 al corregirlo.
  El checkpoint afectado se reutilizó en DiffMS y en varios pipelines de novo posteriores.
- *Fuga por espectros simulados.* MIST entrenado con espectros simulados por ICEBERG:
  67.75 % de hit@1 si ICEBERG vio train + test y se simulan también las moléculas de test;
  53.76 % si ICEBERG solo vio train y se simulan los candidatos de PubChem; 9.57 % sin
  aumentación. Para un benchmark es fuga. Para nosotros es la observación más útil del
  paper: simular espectros para el pool de candidatos (que en clase 2 contiene la
  respuesta) multiplica la recuperación.
- *Fuga de fórmula.* Con la fórmula verdadera un ranking al azar sube de 0.43 % a 12.98 %.
  MIST con un MIST-CF contaminado: 35.15 %; con uno limpio: 26.64 %.
- *Decodificadores preentrenados con análogos del test.* Excluir solo por InChIKey exacto
  deja pasar moléculas con Tanimoto 0.98 respecto del test.
- Recomendaciones que nos sirven tal cual: canonicalizar igual consultas y candidatos;
  comprobar que el modelo cae a nivel de azar si se enmascara el espectro; clave de 14
  caracteres; intervalos por bootstrap.

**Confronting spurious evaluations** (Gupta y Skinnider, 2026,
<https://www.biorxiv.org/content/10.64898/2026.05.03.722532v1>). Un modelo que solo mira
la estructura del candidato logra 9.5 % de top-1 en MassSpecGym (el mejor publicado con
espectro: 14.6 %) y 26.9 % en el split disjunto por estructura. Motivo: las moléculas que
tienen espectro de referencia no se parecen a los señuelos de PubChem. Con señuelos
generados por un modelo de lenguaje entrenado sobre moléculas medidas (100 millones de
SMILES) cae a 1.9 % (azar: 0.8 %). Para nosotros: un prior de "parece molécula medida o
natural" es señal real frente a señuelos de PubChem, pero cualquier holdout hecho con
estructuras de librería la exagera. Encaja con el foro (banderas de bases curadas que
dañan el leaderboard) y con el prior de popularidad público (+0.002).

Regla práctica: las cifras de recuperación en MassSpecGym por encima de ~45 % obtenidas
con codificadores de SMILES, y las de de novo por encima de ~10 %, hay que tratarlas como
no confirmadas hasta ver que usan MassSpecGym v1.5.

## 1. Datos, librerías y benchmarks

**MassSpecGym** (NeurIPS 2024, <https://arxiv.org/abs/2410.23326>). 231k espectros, 29k
moléculas; GNPS + MoNA + MassBank + MSnLib; filtros de matchms, m/z < 1000, se descartan
espectros donde más del 50 % de la intensidad no se explica por subfórmulas. Split por
MCES ≥ 10 (ninguna molécula de test a menos de 10 ediciones de una de train). Tres tareas.
Línea base de recuperación por masa: azar 0.37 %, FFN de huella 2.54 %, DeepSets con
features de Fourier 5.24 %, MIST 14.64 % (hit@20 59.15 %). Usando el modelo directo
FraGNNet para rankear: 46.64 % de hit@1 y 83.58 % de hit@20. De novo: 0 % en todos los
baselines. Solo modo positivo y casi solo `[M+H]+` y `[M+Na]+`: un modelo entrenado solo
aquí no sabe de modo negativo.

**Spectraverse** (Anal. Chem. 2026, <https://pmc.ncbi.nlm.nih.gov/articles/PMC12903054/>).
Parte de 1 672 217 espectros de GNPS, MoNA, MS-DIAL, HMDB, MSnLib y librerías sueltas de
publicaciones; termina con 488 630 de 44 237 moléculas. Es una de las fuentes de
`train.parquet`. Su receta está en la sección 2. Encontró 77 774 casi-duplicados en
MassSpecGym.

**MSnLib** (Nat. Methods 2025, <https://pmc.ncbi.nlm.nih.gov/articles/PMC12510872/>).
Orbitrap ID-X, positivo y negativo, 30 008 compuestos (incluye la colección de productos
naturales NIH NPAC y fármacos), más de 357 000 MS2 y 2.3 millones de MSn. CC BY 4.0. Es
`pluskal_ms2` en train.

**Enveda-180** (dataset; no hay paper localizable). 1 158 293 espectros de 184 330
moléculas sintéticas tipo fármaco en timsTOF, varios aductos, energías y polaridades, con
CCS. Release en Zenodo 21346580 (CC BY 4.0), permitido por el anfitrión.

**COCONUT 2.0** (NAR 2025, <https://academic.oup.com/nar/article/53/D1/D634/7908792>).
695 133 estructuras únicas de productos naturales.

**67 millones de estructuras tipo producto natural** (Sci. Data 2023,
<https://pmc.ncbi.nlm.nih.gov/articles/PMC10199072/>). LSTM sobre SMILES entrenado con
325 535 productos naturales de COCONUT (sin estereoquímica); 100 millones de muestras, de
las que 67 064 204 son válidas y únicas. Regenera el 37 % de los productos naturales
retenidos. CC BY 4.0, JSON en figshare, modelo y código en GitHub.

**ISDB** (<https://zenodo.org/records/14887271>). Espectros predichos con CFM-ID 4 para
los ~300 000 productos naturales de LOTUS, positivo y negativo, en .mgf. El anfitrión
aprobó CFM-ID 4 y los espectros simulados con él; un hilo del foro indica que ISDB es
CC BY 4.0 (verificar en Zenodo antes de usar).

**Tandem Mass Spectrometry across Platforms** (Anal. Chem. 2024,
<https://pubmed.ncbi.nlm.nih.gov/38529642>; solo resumen). 100 estándares en QTOF de
Agilent, Bruker, SCIEX y Waters y en Thermo QE, a 0, 10, 20 y 40 eV. Los espectros a 20 eV
son los que más consistentemente permiten identificar entre plataformas.

## 2. Preprocesamiento

**Receta de Spectraverse** (misma referencia). En orden: armonizar nombres de campo y
polaridad; quitar picos de intensidad cero y fuera de m/z 10–1000; reparar o derivar
SMILES/InChI/InChIKey; quitar espectros con todas las intensidades iguales; estandarizar
estructuras (sin hidrógenos explícitos, sin metales ni fragmentos desconectados, sin
estereoquímica, tautómero canónico, neutralizar con cuidado de sulfóxidos y fosforilos,
doble copia para zwitteriones); quitar adductos raros (< ~5 000 espectros) y los que
llevan pérdidas neutras; quitar baja resolución (todos los fragmentos con ≤ 2 decimales);
quitar espectros con todos los fragmentos por encima del precursor o con un solo fragmento
a ±1.6 del precursor; exigir que masa y aducto concuerden con el precursor a 0.1 Da y
luego a 10 ppm; quitar casi-duplicados (misma InChIKey14 y polaridad, coseno > 0.99,
conservando el de más picos); picos por debajo de 0.1 % fuera; top-4096 picos; quitar
triple cuadrupolo. Defectos que documenta en las librerías públicas: aductos incoherentes
con el precursor, precursor igual a la masa neutra, sodio metido dentro del SMILES,
pseudo-MS/MS con intensidades uniformes.

**Denoising Search** (Nat. Methods 2025,
<https://pmc.ncbi.nlm.nih.gov/articles/PMC12087458/>). Dos pasos. Ruido electrónico: en
230 000 espectros de Orbitrap, en más del 99.5 % hay menos de cuatro iones con
intensidades iguales dentro de ±0.1 %, así que los grupos de iones con intensidad repetida
se marcan como ruido. Ruido químico: cada fragmento debe poder explicarse como la fórmula
del precursor menos una subfórmula plausible; si no, se quita. Cuando la fórmula no se
conoce, se prueba con las fórmulas candidatas dentro de 10 mDa: la correcta limpia bien y
sube la similitud, las incorrectas no. Reporta que el corte fijo al 1 % del pico base
tiene impacto despreciable sobre la similitud porque quita fragmentos reales débiles, y
que dos métodos de proteómica (DNL, MS Reduce) crean falsos negativos. Optimizado para
Orbitrap. Código: <https://github.com/FanzhouKong/spectral_denoising>.

**Filtrado de ruido para similitud y redes moleculares** (Anal. Chem. 2025,
<https://pmc.ncbi.nlm.nih.gov/articles/PMC12311886/>). Ordena los iones por intensidad,
ajusta un modelo lineal robusto al 75 % inferior (donde el ruido es lineal) y quita todo
lo que queda por debajo del último ion que supera 3 desviaciones sobre la recta. En datos
ToF de GNPS el corte fijo óptimo fue 1–2 %; el 5 % habitual quita cerca de la mitad de los
iones estructuralmente plausibles; el 10 % destruye la red.

## 3. Fórmula

**Comparative Analysis of Formula and Structure Prediction** (2026,
<https://arxiv.org/abs/2601.00941>). SIRIUS frente a MIST-CF en NIST23 y MoNA. Top-1:
SIRIUS 0.284 / 0.193; MIST-CF preentrenado 0.296 / 0.402; MIST-CF reentrenado en el
dominio 0.378 / 0.744 (top-5 0.892 en MoNA). Por aducto (top-5): `[M+H]+` 0.87–0.99 con
MIST-CF reentrenado; `[M+H-H2O]+` 0.16–0.36 con MIST-CF y 0.73–0.95 con SIRIUS;
`[M+H-2H2O]+` 0.00–0.15 frente a 0.95–1.00. Añadir datos de otra fuente para los aductos
raros casi no ayudó. El error de fórmula se propaga poco a la estructura cuando se evalúan
las cinco mejores fórmulas (0.664 con fórmula verdadera frente a 0.662 con MIST-CF).

**MIST-CF** (JCIM 2023, <https://arxiv.org/abs/2307.08240>; resumen). Ranking por energía
de pares fórmula + aducto con un transformer de fórmulas; no usa patrón isotópico. En
CASMI 2022 quedó casi igual que la entrada ganadora en modo positivo.

**BUDDY** (Nat. Methods 2023, <https://www.nature.com/articles/s41592-023-01850-x>;
resumen). Fórmula de abajo hacia arriba desde los fragmentos; reduce el espacio de
fórmulas candidatas 42.8 % de media.

Para esta competencia la fórmula no es el cuello de botella: con ventana de 10 ppm el 72 %
de los candidatos ya comparte la fórmula verdadera y el filtro explícito reduce solo 1.4×
(`PUBLIC_PIPELINES.md`). El valor está en anotar *fragmentos* con subfórmulas, no en
filtrar candidatos.

## 4. Espectro → molécula: codificadores para recuperar

**MIST** (Nat. Mach. Intell. 2023,
<https://www.biorxiv.org/content/10.1101/2022.12.30.522318v1.full>). Cada pico se
representa por su subfórmula (vector de conteos de C, N, P, O, S, Si, I, H, Cl, F, Br, B,
Se, Fe, Co, As, normalizado) más la intensidad. Transformer de conjuntos sin codificación
posicional; las diferencias de fórmula entre pares de picos (pérdidas neutras) entran como
sesgo en la atención. La representación del espectro es el estado oculto del token del
precursor, que rinde mejor que el promedio. Objetivos auxiliares: predicción progresiva de
la huella de baja a alta resolución ("unfolding") y predicción de huellas de las
subestructuras que MAGMa asigna a cada pico. Aumentación con espectros simulados por un
modelo directo sencillo para 300 000 biomoléculas de KEGG/HMDB/KNApSAcK, mezclados en cada
época. Ajuste contrastivo para recuperar, con negativos duros de PubChem muestreados con
peso exponencial en el Tanimoto, y recuperación híbrida (distancia contrastiva + distancia
de huella). Ablación, de mayor a menor impacto: unfolding, arquitectura de fórmulas frente
a una red densa, espectros simulados (el acierto escala con el tamaño), pérdida auxiliar
de MAGMa, features de pérdidas neutras por pares. En el benchmark público: 30.7 % de top-1
y 75.7 % de top-20. Límite: depende de que la fórmula de cada pico esté bien asignada.

**JESTR** (2024, <https://arxiv.org/abs/2411.14464>). GCN para la molécula; para el
espectro, bins de 1 Da hasta 1000, log₁₀ de la intensidad, MLP de 3 capas. InfoNCE con
temperatura 0.05. Regularización: en el último 3 % de las épocas aleja del espectro a los
candidatos de PubChem con la misma fórmula (peso 0.1). Esa regularización da +11.4 % de
rank@1 en NPLIB1, +37.1 % en MoNA y nada (o negativo) en MassSpecGym. Rank@1 en
MassSpecGym por masa: 15.13 %.

**MVP** (Anal. Chem. 2026, <https://pmc.ncbi.nlm.nih.gov/articles/PMC12642559/>). Cuatro
vistas con contraste entre los seis pares: grafo molecular (GCN), huella Morgan (MLP),
espectro individual y espectro de consenso (picos como subfórmula + intensidad,
transformer de 2 cabezas). Consenso: unir los picos de todos los espectros de la molécula
y, si varios comparten fórmula, quedarse con la intensidad máxima. Resultado clave: con
candidatos por masa, rankear con el consenso da 35.99 % de rank@1 frente a 26.37 % con
espectros individuales (rank@20: 91.92 % frente a 86.88 %). Agregar primero y rankear
después supera a rankear por espectro y agregar rangos (probado con promedio de rangos y
con rango recíproco). Rankear contra el grafo supera a rankear contra la huella. Por
fórmula solo 13.96 %: representar picos como fórmulas no ayuda a separar candidatos de la
misma fórmula. Límite declarado: el consenso sirve si hay espectros a varias energías.

**FLARE** (2026, <https://www.biorxiv.org/content/10.64898/2026.01.27.702086v1>). Picos
como subfórmulas (asignadas a ±20 ppm) con transformer; molécula con GCN a nivel de átomo.
En vez de comparar dos vectores globales usa interacción tardía tipo FILIP: para cada pico
el máximo coseno contra todos los átomos, promediado; lo mismo de átomo a pico; el puntaje
es la media de ambos sentidos. Pérdida contrastiva simétrica; la correspondencia
pico–átomo no se supervisa. 43.15 % de rank@1 por masa y 22.66 % por fórmula en
MassSpecGym. Su ranking correlaciona poco (Spearman 0.34) con el de JESTR. En estándares
propios: 39.19 %. Las matrices de alineación se pueden inspeccionar: en los fallos se ven
difusas. Límite: la asignación de subfórmula toma la fórmula más cercana al m/z e
introduce errores. Código y pesos públicos.

**MSAlign** (2026, <https://arxiv.org/abs/2605.19752>). Dos modelos fundacionales
congelados (DreaMS para espectros, MolDeBERTa para moléculas), representaciones
precalculadas y adaptadores MLP ligeros. La pieza clave es la pérdida: InfoNCE usando como
negativos el conjunto real de candidatos (±10 ppm) en vez del batch. Ablación de pérdida:
regresión molécula → espectro 22.8 %, regresión espectro → molécula 16.7 %, InfoNCE en
batch 19.5 %, **InfoNCE con candidatos 47.5 %**. Ablación de codificadores: cambiar bins
por DreaMS +4.3; cambiar huella Morgan por MolDeBERTa +10.2; qué modelo molecular se usa
importa poco. Fusión de 7 puntuadores (cuatro alineaciones con distintos pares de
codificadores y tres puntuadores gaussianos de masa): de 47.5 % a 58.2 %, casi aditivo
porque los errores se solapan menos del 5 %. Interpretabilidad con LIME: la mayoría de las
predicciones depende de ≤ 60 picos y cerca de la mitad de ≤ 10. Cautela: es posterior a
la auditoría, usa su propio split por fórmula y codifica SMILES, justo el punto donde
apareció el atajo de formato.

**SpecBridge** (<https://arxiv.org/abs/2601.17204>) y **GLMR**
(<https://arxiv.org/abs/2511.06259>). Reportan 84.7 % y 64.2 % de recall@1 en MassSpecGym.
Coinciden con los dos casos que la auditoría baja a 6.7 % y 7.6 %. No usar como
referencia. De SpecBridge sí se rescata una observación barata de probar: con el
codificador molecular congelado, una pérdida de alineación directa (MSE sobre embeddings
normalizados) fue más estable que la contrastiva en sus curvas.

**DreaMS** (Nat. Biotechnol. 2025, <https://github.com/pluskal-lab/DreaMS>). Transformer
auto-supervisado sobre millones de espectros sin etiquetar de GNPS/MassIVE. Picos con
features de Fourier tolerantes a masa; el precursor entra como un pico más con intensidad
artificial. Preentrenamiento: se enmascara el 30 % de los m/z (muestreados en proporción a
la intensidad) y se predicen por clasificación, no regresión; además predice el orden de
retención. Embeddings de 1 024 dimensiones; código MIT. En esta competencia: elegibilidad
sin responder, y un notebook público reporta un negativo honesto.

**PRISM** (Enveda, 2024, <https://enveda.com/prism-a-foundation-model-for-lifes-chemistry/>).
BERT sobre espectros con 20 % de los picos enmascarados; 1 200 millones de espectros, la
mitad propios. Mejora relativa de 23 % en emparejamiento contra librería y de 7–16 % en R²
de propiedades. No hay pesos públicos; sirve para saber qué considera el anfitrión que
funciona.

**Contrastive Domain Generalization for Cross-Instrument Molecular Identification** (2026,
<https://arxiv.org/abs/2602.00547>; solo resumen). Alinea espectros al espacio de un
modelo de lenguaje químico preentrenado; 42.2 % de top-1 en recuperación de 256 candidatos
en un split disjunto por andamio.

**When should we trust the annotation?** (2026, <https://arxiv.org/abs/2603.10950>).
Predicción selectiva para recuperación. Compara puntajes de confianza a tres niveles: de
ranking (probabilidad máxima, brecha entre el primero y el segundo, incertidumbre total
con ensambles, varianza de rango), de huella (entropía por bit) y de entrada (distancia a
vecinos, Mahalanobis). Mejor: incertidumbre total a nivel de ranking (AURC relativa
~0.35–0.41 para hit@1/5); la probabilidad máxima es la alternativa barata competitiva. La
incertidumbre de la huella es casi azar (~0.91–0.96): una huella predicha con confianza
puede fallar si hay candidatos parecidos, y una ruidosa puede acertar si el correcto está
bien separado. El tamaño del conjunto de candidatos es un factor de dificultad propio.

## 5. Molécula → espectro: modelos directos

**GLACIER** (2026, <https://arxiv.org/abs/2606.29161>). Predicción de espectro planteada
como detección de objetos sobre el grafo. Graphormer codifica la molécula (átomos pesados;
los hidrógenos van como features). Unos tokens de consulta aprendibles atienden a los
nodos y predicen *puntos de ruptura* (hasta 3) con una capa que impone cardinalidad; los
fragmentos son las componentes conexas que quedan. Predecir máscaras de nodos directamente
no convergió; predecir bordes sí. Emparejamiento húngaro contra patrones de MAGMa durante
el entrenamiento. Las intensidades salen de embeddings de fragmento agregados desde la
representación global (sin volver a pasar mensajes por fragmento) y se predicen 26 valores
por fragmento: 13 desplazamientos de hidrógeno × 2 modos. Entradas: energía de colisión
(codificación posicional), aducto (one-hot) e instrumento. MassSpecGym: 69.95 % de top-1
por masa y 49.88 % por fórmula, con ajuste contrastivo (antes 63.95 % y 44.35 % con
ICEBERG 2.0). NIST'20: 52.5 % en split aleatorio y 46.0 % por andamio, desde 33.5 % y
31.6 % sin ajuste contrastivo. 1.3 ms por espectro (368.7 por segundo y GPU), ~8× más
rápido que ICEBERG 2.0. Ablaciones: sin supervisión de MAGMa al inicio no converge, y hay
que irla apagando (0.177 frente a 0.243 de pérdida); el ajuste contrastivo empeora un poco
la similitud espectral y mejora mucho la recuperación; bins más finos mejoran la
recuperación. Límites: no modela reordenamientos que cambian la conectividad de átomos
pesados. Código MIT y pesos de MassSpecGym en <https://github.com/coleygroup/ms-pred>.

**ICEBERG, versión 2025** (<https://www.biorxiv.org/content/10.1101/2025.05.28.656653v1>).
Dos etapas: ICEBERG-Generate construye de forma autorregresiva un grafo de fragmentación
podado (hasta tres pasos, etiquetas de MAGMa) e ICEBERG-Score predice intensidades con GNN
y set transformer, 26 valores por fragmento (±6 hidrógenos y los dos modos de carga,
retención y migración). Novedades: energía de colisión como entrada continua (embedding
posicional de 64 dimensiones) en lugar de fusionar energías; diez aductos incluidos
negativos (`[M−H]−`, `[M+Cl]−`, `[M−H2O−H]−`, `[M−CO2−H]−`); ajuste contrastivo con
Sinkhorn donde los negativos son 50 % isómeros de PubChem de la misma fórmula y 50 %
mutaciones del grafo. Cómo rankea: similitud de entropía; solo los 20 picos más intensos
de cada espectro; el pico del precursor enmascarado; para varias energías, intensidades
sumadas si el m/z coincide a 4 decimales. NIST'20 `[M+H]+`: 40.0 % de top-1 (antes
25.1 %), 92 % de top-10; por andamio 33.5 %. Costo de entrenamiento: 6.2 + 9.2 + 7.9 horas
de GPU. Límites: hasta 1 500 Da; elementos C, H, N, O, S, P, halógenos, Si, B, Se, Fe, Co,
As, Na, K; cae en el split por andamio; leve correlación negativa entre masa y similitud.
ICEBERG 2.1 (en ms-pred) es 3× más rápido; pesos de MassSpecGym abiertos. En una T4 de
Kaggle los notebooks públicos miden 40.6 predicciones por segundo.

**FraGNNet** (2024, <https://arxiv.org/abs/2404.02360>). Grafo de fragmentación por
eliminación recursiva de enlaces sobre el esqueleto de átomos pesados, profundidad 3 o 4,
con tolerancia de ±4 hidrógenos por fragmento. Dos GNN (GINE): una sobre la molécula y
otra sobre el grafo de fragmentos; la ablación mostró que las aristas del grafo de
fragmentos no hacen falta. Salida de alta resolución (masas de fórmula exactas). Coseno
0.709 con profundidad 4 frente a 0.693 con 3. Recuperación en NIST20 por andamio: 30.3 %
(ICEBERG original 27.9 %, MassFormer 20.4 %). El conjunto de masas que puede generar
cubre 80–90 % de la intensidad real; el 10–20 % restante son reordenamientos. Solo
`[M+H]+`.

**FIORA** (Nat. Commun. 2025, <https://pmc.ncbi.nlm.nih.gov/articles/PMC11889238>). GNN
relacional de 6 capas que predice, por enlace, la probabilidad de ruptura a partir del
vecindario local; pérdidas de hasta 4 hidrógenos por fragmento. Covariables: energía
(0–100 eV), polaridad, instrumento, peso molecular. Solo `[M+H]+` y `[M−H]−`. FIORA-OS
está entrenado solo con MSnLib (abierto); la versión por defecto usa NIST'17. Coseno
mediano: 0.81 en su test positivo (CFM-ID 0.67, ICEBERG 0.72), 0.79 en negativo, 0.65 en
MSnLib, 0.77 en CASMI 16, y **0.29 en CASMI 22** (CFM-ID 0.38). La causa es estructural:
solo modela una ruptura, y el coseno máximo alcanzable es la raíz de la fracción de
intensidad que cubren sus fragmentos; en CASMI 22 esa cobertura mediana es 32 %.
Generaliza razonablemente a compuestos disímiles (coseno 0.63 con Tanimoto 0.2–0.3 al
entrenamiento). 0.03 s por espectro en GPU. También predice CCS (R² 0.93) y tiempo de
retención, que aquí no se pueden usar. MIT.

**FOAM** (2026, <https://arxiv.org/abs/2602.07709>). Elucidación como optimización: un
algoritmo genético sobre grafos que conserva la fórmula (cruces que intercambian
fragmentos de fórmula compatible; mutaciones de orden de enlace, anillos, migración de
heteroátomos), con ICEBERG como juez y similitud de entropía como aptitud (promedio por
energía ponderado: peso 4 si el espectro tiene ≥ 5 picos, 1 si tiene menos), más SAScore
como segundo objetivo con NSGA-II. Semillas: todos los isómeros de PubChem o las muestras
de un modelo inverso. NIST'20: encuentra la estructura verdadera en 68.1 % de las
búsquedas, top-10 en 31 %, top-1 ~11 %; ~20 minutos y hasta 7 500 llamadas por espectro.
Con semillas de DiffMS en MassSpecGym: top-10 de 4.25 % a 10.28 %. El hallazgo que
importa: en el 95.2 % de las búsquedas aparece al menos un señuelo con mejor similitud
predicha que la estructura verdadera; cuando la predicción de ICEBERG para la verdadera
supera 0.8 de similitud, el top-10 sube a 53.4 %; con semillas lejanas (Tanimoto 0.2–0.4)
cae a 8.1 %. La precisión del modelo directo es el cuello de botella, no la exploración.

**CFM-ID 4** (vía otros trabajos). 3.43 s por espectro en CPU (medido en el paper de
FIORA). En la comparación de JESTR sobre MassSpecGym queda muy por debajo de los modelos
neuronales. Está aprobado por el anfitrión y existe ISDB ya calculado.

## 6. Análogos, priors y candidatos nuevos

**MS2Query** (Nat. Commun. 2023, <https://pmc.ncbi.nlm.nih.gov/articles/PMC10060387/>).
Preselecciona las 2 000 entradas de librería con mayor MS2DeepScore, sin filtro de
precursor, y reordena con un random forest de cinco features: similitud Spec2Vec, m/z del
precursor de la consulta, diferencia de m/z, MS2DeepScore promedio ponderado sobre las 10
moléculas de librería químicamente más parecidas al candidato, y el Tanimoto promedio de
esas 10. La de más impacto es el promedio sobre vecinos químicos. Encuentra análogos
fiables para 35 % de los espectros con Tanimoto medio 0.63 (coseno modificado: 0.45 al
mismo recall). Peor en modo negativo y por encima de 400 Da.

**ModiFinder** (JASMS 2024,
<https://www.biorxiv.org/content/10.1101/2024.02.17.580849v1.full>). Dado un análogo
conocido y un desconocido que difiere en una modificación, localiza el sitio. Alinea picos
(40 ppm) y los separa en desplazados (difieren en la masa de la modificación) y no
desplazados; anota cada pico con subestructuras del conocido (MAGMa, profundidad 2); los
átomos en subestructuras de picos desplazados suman, los de picos no desplazados restan;
pondera cada pico por lo ambiguo de su anotación (entropía). 12 909 pares de evaluación,
8 033 con al menos un pico desplazado anotado. Supera al azar en 81 % de los pares (0.625
frente a un máximo teórico de 0.652 con oráculo). Mejora con más picos desplazados, con
compuestos "ayudantes" de la misma librería y filtrando subestructuras por fórmula. Más
anotaciones por pico (profundidad 4) detecta más picos desplazados pero la ambigüedad
empeora el resultado. Falla con pocos picos desplazados, moléculas simétricas y ciclos.

**DeepMet** (Nature 2025/2026, <https://www.nature.com/articles/s41586-025-09969-x>; leído
el preprint). Modelo de lenguaje químico entrenado con 2 046 metabolitos humanos; se
muestrean mil millones de SMILES y se cuenta la frecuencia de cada estructura única. La
frecuencia es el prior: los metabolitos retenidos quedan entre los más frecuentes (AUC
0.98), y de 313 metabolitos añadidos después a HMDB generó el 81 %. Elucidación de
retenidos solo con la masa: top-1 29 %, top-3 51 %, top-10 72 %. Sumando CFM-ID sobre 2.4
millones de estructuras frecuentes: top-1 52 % en positivo y 49 % en negativo. Reproduce
el 77.5 % de las transformaciones enzimáticas de un paso que predice BioTransformer.
Límites: asigna verosimilitudes muy distintas a SMILES distintos de la misma molécula (por
eso cuenta frecuencias); 10 % de los retenidos nunca se genera, sobre todo los que no se
parecen a nada de train.

## 7. De novo

Lectura conjunta de esta sección: todos los métodos recientes son "espectro → huella →
molécula", y todos concluyen que el generador ya es bueno y el codificador de huella es el
límite. Los aciertos reportados en MassSpecGym por encima de ~10 % están bajo sospecha por
el bug de MIST.

**DiffMS** (ICML 2025, <https://arxiv.org/abs/2502.09571>). Codificador MIST y difusión
discreta sobre la matriz de adyacencia con los átomos pesados fijados por la fórmula.
Decodificador preentrenado con 2.8 millones de pares huella–molécula: sin preentrenar 2.22 %
en NPLIB1, con él 8.34 %. Genera 100 moléculas por espectro y las ordena por frecuencia.
NPLIB1 8.34 % / 15.44 % (top-1 / top-10); MassSpecGym 2.30 % / 4.25 %. 131–160 s por
espectro.

**MADGEN** (ICLR 2025, <https://arxiv.org/abs/2501.01950>). Recupera un andamio por
contraste y lo completa con un puente de Markov guiado por el espectro. Con andamio
predicho: 4.6 % (NIST23), 2.10 % (CANOPUS), 1.31 % (MassSpecGym). Con el andamio correcto:
49.0 %, 18.7 %, 10.5 %. El andamio se acierta 40.3 %, 17.7 % y 13.2 % de las veces.

**MS-BART** (2025, <https://arxiv.org/abs/2510.20615>). Vocabulario unificado: cada bit
activo de la huella predicha por MIST es un token; salida en SELFIES. Preentrenado con 4
millones de pares; un término de ranking contrastivo penaliza que el modelo prefiera
candidatos menos parecidos a la verdad. 7.45 % en NPLIB1, 1.07 % en MassSpecGym. Con la
huella verdadera: 73.50 % y 47.56 %. ~3 s por espectro. Descarta los `[M+Na]+` del
entrenamiento.

**Test-time tuned language models** (2025, <https://arxiv.org/abs/2510.23746>).
Codificador-decodificador de extremo a extremo (150 M de parámetros): picos como texto
`[m/z, intensidad]` más la fórmula; un MLP auxiliar predice la huella. Preentrenado con
3 971 930 espectros simulados de 789 328 moléculas (CFM-ID a 10, 20 y 40 eV, ICEBERG,
SCARF): sin esa simulación el acierto sin ajuste en NPLIB1 es 0.62 %, con ella 3.84 %.
Ajuste en test: agrupa las huellas predichas del test, recupera los ejemplos de train más
parecidos y da pasos de gradiente solo con ellos. MassSpecGym 3.16 % (el ajuste fino
normal empeora: 1.13 % frente a 1.89 % del preentrenado). NPLIB1 12.88 %. Límites: 0.09 %
en aductos de sodio (el preentrenamiento solo tenía `[M+H]+`); 0 % por encima de 800 Da.

**FRIGID** (2026, <https://arxiv.org/abs/2604.16648>). MIST predice una huella de 4 096
bits; un modelo de lenguaje de difusión enmascarada (12 capas, 896 dimensiones) genera
secuencias SAFE condicionado a fórmula y huella; la longitud se predice con NGBoost.
Preentrenado con hasta mil millones de estructuras sin etiquetar; el acierto escala
log-linealmente con el cómputo. Escalado en inferencia: se simula el espectro de los
mejores candidatos con ICEBERG, se marcan los átomos que participan en picos predichos
pero no observados, se re-enmascaran esos tokens y se vuelve a denoisar. Reporta 25.03 %
en NPLIB1 y 18.29 % en MassSpecGym (base sin refinar: 19.80 % y 16.09 %). 6.58 s por
espectro la base, 86.49 s con refinamiento. El refinamiento con ICEBERG aplicado a DiffMS
lo sube de 8.34 % a 13.33 %: es independiente del generador. Código Apache 2.0; pesos en
Zenodo, incluidos `mist_msg.pt` (MIST entrenado con MassSpecGym) y los ICEBERG usados.

**MARLIN** (2026, <https://arxiv.org/abs/2607.04774>). De novo sin fórmula: sustituye la
fórmula por la masa del precursor. Poda segura: la masa de los átomos pesados ya generados
es cota inferior de la masa total, así que se descartan los tokens que la harían superar
el techo; se acepta un candidato solo si su masa exacta cae en la tolerancia. Recupera la
fórmula correcta en 76.7 % de los espectros sin haberla predicho. NPLIB1 sin fórmula:
16.94 % (FRIGID en esa condición: 13.95 %). Ablación: la mayor caída (−4.11) es quitar la
"diversidad de condicionamiento", es decir, decodificar cada candidato desde una huella
perturbada distinta; sin eso todas las muestras colapsan a la misma molécula. Entrenar el
decodificador con huellas corrompidas simétricamente (quitar y añadir bits) da +3.7. Sus
errores son isómeros de posición (regioquímica de lactonas, posición de dobles enlaces).
Por encima de 500 Da baja a 11.4 %.

**CoRe-Gen** (2026, <https://arxiv.org/abs/2605.12980>). Ataca el desajuste entre entrenar
el decodificador con huellas perfectas y usarlo con huellas predichas. Tres piezas:
preentrenar el codificador con ~790 000 moléculas sintéticas simuladas con cinco
simuladores (los bits muy raros aparecen 1 165 veces más que en los datos reales);
corromper las huellas al entrenar el decodificador con tasas de error por tramo de
frecuencia del bit (precisión 0.198 en bits muy raros frente a 0.692 en frecuentes);
pasar probabilidades blandas en vez de umbralizar, lo que permite ajuste fino conjunto.
NPLIB1 21.49 % / 35.42 %. Ablación: sin preentrenar el codificador cae a 11.46 %; sin
corrupción, a 14.77 %. Con huella verdadera: 82.91 %. Con fórmula predicha en vez de
verdadera: NPLIB1 13.94 %, MassSpecGym 4.88 % (la fórmula se acierta 49.93 %). Su cifra de
MassSpecGym (20.02 %) usa el checkpoint publicado de DiffMS, que es el que la auditoría
señala por el bug de máscara.

**MS-GPT** (2026, <https://arxiv.org/abs/2607.23607>). No umbraliza la huella predicha una
sola vez: calibra una banda de umbrales para que la densidad de bits activos coincida con
la real, lanza varias consultas interpolando umbrales dentro de la banda, genera varias
muestras por consulta y ordena por frecuencia. Modelo de lenguaje molecular (SAFE-GPT)
preentrenado con ~100 millones de estructuras, con lotes agrupados por fórmula para que
los isómeros se contrasten entre sí. Reporta 29.8 % en NPLIB1 y 23.9 % en MassSpecGym.
Un umbral único pierde más de 4 puntos.

**FlowMS** (2026, <https://arxiv.org/abs/2603.18397>). Flow matching discreto en lugar de
difusión, mismo esquema que DiffMS. NPLIB1 9.15 % de top-1, pero peor top-10 (12.05 %
frente a 15.44 %). Solo NPLIB1, sin ablaciones.

**Revisión: De Novo Structure Prediction from Tandem Mass Spectra** (2026,
<https://pmc.ncbi.nlm.nih.gov/articles/PMC12985711/>). Buen mapa del campo. Conclusiones:
las cifras antiguas (~45 % de top-10) eran fuga; con splits limpios el top-10 ronda 4 %;
todos los modelos se entrenan en un tipo de instrumento y la generalización entre
analizadores, energías y polaridades está sin resolver.

## 8. Qué reutilizar

| Idea | De dónde | Estado para nosotros |
|---|---|---|
| Negativos = candidatos reales de la ventana de masa | FPNet público, MSAlign, MIST, ICEBERG | imprescindible en cualquier modelo que entrenemos |
| Espectro de consenso antes de rankear | MVP, FPNet "merged" | usar, respetando la distribución con la que se entrenó cada modelo |
| Modelo directo para reordenar isómeros | GLACIER, ICEBERG, FraGNNet en MassSpecGym | ya en notebooks públicos sin adaptar; afinar es la oportunidad |
| Ajuste contrastivo del modelo directo contra isómeros | ICEBERG 2025, GLACIER | +14 a +19 puntos de top-1 en NIST'20 (GLACIER) |
| Espectros simulados del pool para entrenar el codificador | auditoría de MassSpecGym, MIST, CoRe-Gen, TTT | nadie público lo hizo |
| Interacción pico–átomo en vez de vector global | FLARE | complementaria a lo demás (correlación 0.34) |
| Parsimonia de rupturas | foro, FIORA (cobertura) | feature barata, ya medida |
| Confianza a nivel de ranking para decidir cuándo insertar | predicción selectiva | reemplaza a la compuerta por huella |
| Localizar la modificación con picos desplazados | ModiFinder | para separar derivados posicionales |
| Frecuencia de muestreo de un generador como prior | DeepMet, MS-GPT, DiffMS | única señal barata para clase 3 |
| Decodificar desde huellas perturbadas y bandas de umbral | MARLIN, MS-GPT, CoRe-Gen | si se monta un generador |

