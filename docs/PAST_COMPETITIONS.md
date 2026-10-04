# Competencias anteriores con algo en común (corte: 4-oct-2026)

Para cada una: en qué se parece a CASMI 2026, qué pasó y qué regla se lleva uno. Las
ediciones previas de CASMI son el mismo problema; las de Kaggle comparten estructura
(test por estratos de novedad, recuperación frente a generación, validación engañosa,
datos externos).

## CASMI 2016 (categorías 2 y 3)

Fuente: <https://pmc.ncbi.nlm.nih.gov/articles/PMC5368104/>

208 retos. Categoría 2: solo fragmentación in silico. Categoría 3: cualquier metadato.

- Solo fragmentación: top-1 de 30–34 % (el mejor, 70 de 208) y top-10 ~50 %. Participaron
  CSI:FingerID y CSI:IOKR (aprendizaje sobre árboles de fragmentación), CFM-ID (modelo
  generativo probabilístico), MS-FINDER (reglas de reordenamiento de hidrógeno), MetFrag y
  MAGMa+ (combinatorios).
- Con metadatos: top-1 de 70 % y top-10 de 87 %. El número de referencias del candidato
  fue el metadato más influyente: solo con eso, 143 de 208 en primer lugar; con tiempo de
  retención, 164.
- Combinar los seis enfoques de fragmentación con pesos iguales superó a cualquiera por
  separado: fallan en casos distintos.
- El modo positivo rindió claramente mejor que el negativo, por falta de espectros de
  entrenamiento en negativo.
- El rendimiento cae con conjuntos de candidatos de 200 a 1 000.
- Ningún método distingue estereoisómeros, y ninguno resuelve desconocidos de verdad:
  todos necesitan que el compuesto esté en una base.

Regla: el consenso de canales distintos es una ganancia segura; el modo negativo necesita
atención propia.

## CASMI 2012–2017 revisado con las herramientas de la EPA

Fuente: <https://pmc.ncbi.nlm.nih.gov/articles/PMC7345619/>

CFM-ID sobre ~760 000 estructuras curadas más el número de fuentes de datos de cada
candidato.

- Solo CFM-ID: 36–66 % de los compuestos en el top-5 según el año.
- CFM-ID + número de fuentes: 64 % (2012), 88 % (2013), 76 % (2014), 96 % y 94 % (2016),
  53 % (2017). Superó a los ganadores originales en tres años.
- En 2017 el número de fuentes casi no ayudó: los compuestos eran oscuros.
- Antes de curar la base faltaba el 31–71 % de los compuestos según el año.
- El puntaje espectral crudo varía mucho entre años; normalizado como cociente frente al
  mejor candidato, el correcto queda cerca del tope de forma consistente.

Regla: un prior de popularidad es enorme cuando los compuestos del test son conocidos y
nulo cuando son oscuros. El test de 2026 está diseñado con compuestos poco conocidos
(clases 2 y 3), lo que explica que el prior de popularidad público valga +0.002 y que las
banderas de bases curadas fallen. Y los puntajes de modelos directos conviene usarlos
normalizados dentro de cada conjunto de candidatos, no en crudo.

## CASMI 2022

Fuente: <https://fiehnlab.ucdavis.edu/casmi/casmi-2022-results>

500 compuestos (250 prioritarios, 250 de bonificación), 16 participantes.

- Aducto correcto: hasta 93–94 %. Fórmula correcta: hasta 94 %. Clase química: hasta 69 %.
  Estructura 2D correcta: 38 % el mejor, luego 25 % y 21 %.

Regla: fórmula y aducto están resueltos; toda la dificultad es la estructura. Aquí el
aducto viene dado y la masa es exacta a pocos ppm, así que partimos de ese mismo punto.

## Stanford RNA 3D Folding (Kaggle, 2025)

Fuente: <https://www.biorxiv.org/content/10.64898/2025.12.30.696949v1.full>

Es la más parecida en espíritu: un problema donde la comunidad había pasado a modelos
generativos profundos y la competencia la ganó la recuperación.

- Los dos primeros usaron modelado por plantillas: buscar en el PDB estructuras parecidas
  y adaptarlas. El primero, sin deep learning. El tercero reentrenó una reproducción de
  AlphaFold con más datos.
- El ganador obtuvo 0.593 usando solo plantillas en los 20 blancos privados y 0.577
  mezclando con un modelo profundo para algunos blancos.
- 19 de los 20 blancos tenían una plantilla utilizable (56 % en CASP16, 25 % en CASP15).
- Un blanco sintético sin homólogos fue difícil para todos.
- Los once primeros acertaron en blancos distintos; el modelo posterior que integró todo
  (RNAPro) llegó a 0.640.
- Los organizadores refrescaron el test público a las siete semanas para quitar blancos
  que iban a publicarse, y mantuvieron dos blancos como leaderboard privado visible solo
  para ellos.

Regla: mientras la base de referencia cubra el test, recuperar y adaptar gana a generar.
La pregunta útil es qué fracción del test tiene "plantilla" (análogo), y aquí el propio
linaje público midió que ~57 % de las respuestas está a una o dos transformaciones de su
mejor análogo. También: los anfitriones pueden cambiar el test a mitad de camino (aquí
hay una fuga de ids pendiente).

## BELKA (Kaggle / NeurIPS 2024)

Fuente: <https://leashbio.substack.com/p/belka-results-suggest-computers-can>

Predicción de unión de moléculas a proteínas, con el test en tres estratos: bloques
compartidos con train, bloques nuevos sobre el mismo núcleo, y una librería química
distinta.

- Bien en bloques compartidos, peor en bloques nuevos, y azar en la librería nueva: de las
  100 predicciones más confiadas del ganador, 2 aciertos en un blanco y 0 en los otros
  dos.
- Tres de los cinco primeros usaron notebooks de tutorial con cambios mínimos.
- El primer lugar: transformer pequeño (4 capas) preentrenado con enmascarado de SMILES y
  luego con predicción de huella ECFP. No le funcionaron tokenizaciones complejas, más
  capas, modelos multi-entrada, preentrenar con ZINC ni pérdidas a medida.

Regla: con test por estratos de novedad, el estrato más nuevo puede valer cero para todos
y la clasificación se decide en no perder en los otros. No apostar el plan a la clase 3.

## Bristol-Myers Squibb Molecular Translation (Kaggle, 2021)

Fuente: <https://analyticsindiamag.com/winning-solutions-from-kaggles-molecular-translation-hackathon/>

Imagen de una molécula → cadena InChI. Es la tarea más cercana a "generar una estructura
exacta".

- Tercer lugar (el único descrito en la fuente): varios modelos distintos (Swin
  Transformer + decodificador BERT, transformer-in-transformer) generan candidatos por
  beam search; se reordenan primero por validez según RDKit y luego por la pérdida media
  que varios modelos asignan a cada candidato.
- El test tenía más ruido de sal y pimienta que train; lo resolvieron aumentando ruido al
  entrenar.

Regla: si se llega a generar, generar con varios modelos y reordenar por el acuerdo entre
ellos más un filtro de validez; y cerrar la diferencia train/test con aumentación antes de
tocar la arquitectura.

## NeurIPS Open Polymer Prediction (Kaggle, 2025)

Fuente: <https://arxiv.org/abs/2512.08896>

Predecir cinco propiedades de polímeros con pocos datos etiquetados.

- Todos los premiados ampliaron los datos con fuentes externas y los limpiaron con
  agresividad.
- Dominaron los modelos de boosting con miles de features (huellas Morgan, descriptores);
  las arquitecturas neuronales sofisticadas rindieron menos.
- La aumentación agresiva (enumerar tautómeros al azar) sobreajustó.
- Hubo fuga: datos publicados antes y retirados seguían circulando.
- Hubo un cambio de distribución entre train y test en una de las etiquetas (media de
  102.9 frente a 179.8) por dos métodos de ajuste distintos; los equipos lo corrigieron a
  mano con un sesgo y una escala.

Regla: datos curados y modelos simples bien ajustados ganan a la complejidad cuando hay
poco dato en el dominio del test. Y vigilar diferencias sistemáticas entre cómo se generó
train y cómo se generó test (aquí: instrumento, aductos, calibración).

## Biohub – Cell Tracking During Development (Kaggle, cerró el 29-sep-2026)

Fuente: postmortem de un equipo, <https://github.com/TaeyanG4/biohub-cell-tracking-during-development>

Seguimiento de núcleos en microscopía 3D. Tarea distinta, misma lección de validación.

- Los 199 videos de train venían de dos embriones; el test oculto era de otro. Público
  0.954, privado 0.918.
- El detector público se había entrenado con todos los videos de train: las mejoras
  locales eran optimistas.
- Varias soluciones empataban en el público y diferían 0.007 en el privado; el equipo
  eligió mal entre empates.
- La métrica tenía un componente de peso 0.1 (divisiones celulares) que acabó separando a
  los líderes en 0.03–0.05.
- No les funcionó: supervisión aprendida de divisiones, re-enlace por apariencia, ajuste
  fino de transformers.

Regla: validar con datos de otra fuente que train; no elegir entre empates del público; y
buscar qué componente de la métrica separa a los líderes (aquí: el puesto 1 frente al 2,
que vale 0.5).

## OTTO Recommender (Kaggle, 2023)

Fuente: <https://github.com/cdeotte/Kaggle-OTTO-Comp>

El patrón candidatos + reordenador, con métrica de ranking.

- Etapa 1: unos 100 candidatos por caso con matrices de co-visita y reglas. Etapa 2:
  boosting que reordena y elige 20.
- La validación replica el corte temporal del test (entrenar con las primeras 3.5 semanas,
  inferir sobre 4.5).
- La calidad de los candidatos pesó tanto como el reordenador.

Regla: medir el recall de la etapa de candidatos por separado y construir la validación
igual que el test.

## Lo que se repite

1. Recuperar y adaptar gana a generar mientras exista referencia cercana (Stanford RNA,
   CASMI 2016, BELKA).
2. El consenso de métodos distintos es la ganancia más fiable (CASMI 2016, Stanford RNA,
   BMS).
3. La validación local miente cuando comparte origen con el entrenamiento (Biohub, Open
   Polymer, el linaje público de esta competencia).
4. Los priors de popularidad funcionan solo si el test es de compuestos conocidos
   (CASMI 2012–2017).
5. El estrato de mayor novedad suele valer poco para todos (BELKA, CASMI 2016).
