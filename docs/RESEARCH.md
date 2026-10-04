# Qué se sabe hasta ahora (17-sep-2026, día 3 de la competencia)

> Actualización del 4-oct-2026: este documento queda como foto del día 3. El techo
> público pasó de 0.339 a 0.405 (canal de PubChem, candidatos generados y modelos
> molécula → espectro). Lo nuevo está en [PUBLIC_PIPELINES.md](PUBLIC_PIPELINES.md),
> [FORUM.md](FORUM.md) y [PAPERS.md](PAPERS.md); las conclusiones de diseño, en
> [ARCHITECTURES.md](ARCHITECTURES.md).

Resumen de lo leído en los notebooks públicos más votados, el tutorial oficial y la
literatura. Las cifras entre paréntesis son las que reportan sus autores, no
mediciones propias.

> Actualización del 4-oct-2026 en [research/](research/README.md): el leaderboard, la
> receta pública y varias conclusiones de esta página cambiaron (ver
> [research/01-estado-competencia.md](research/01-estado-competencia.md)).

## 1. Generar SMILES no funciona; recuperar y ordenar sí

El tutorial oficial (`inversion/casmi-denovo-tutorial-notebook`) entrena un
transformer *de novo* que decodifica SMILES autoregresivamente. Es útil como
referencia del formato de datos, pero la métrica exige coincidencia exacta de
InChIKey14: un solo átomo mal puesto vale cero. Los notebooks que puntúan alto
abandonan la generación y tratan el problema como **recuperación + ranking**.

## 2. La composición del test manda

Las tres clases de novedad están ocultas, pero se pueden estimar. El autor de
`prvsiyan/analog-propagation-casmi-2026-baseline` mide que un envío hecho solo con
búsqueda en librería alcanza 0.151 de LB, y que ese mismo motor logra 0.93 de MRR
en una simulación de Clase 1 → la Clase 1 es **≈16 %** del test.

Es decir: **~84 % del test está fuera del alcance de la búsqueda en librería**. Ahí
está casi todo el puntaje disponible, y ahí es donde se separan los equipos.

## 3. Propagación de análogos: la idea central

Una molécula de Clase 2 no tiene espectro de referencia, pero **sus parientes
químicos sí**. Dos moléculas que comparten esqueleto y difieren en un sustituyente
fragmentan casi igual, con los picos desplazados por la diferencia de masa. Con una
similitud espectral que permite ese desplazamiento se encuentran los parientes, y su
estructura conocida se propaga a los candidatos:

```
score(c) = max_a  sim(a)^p · Tanimoto(fp_c, fp_a)
```

Medido por ese autor sobre 250 productos naturales cuyos espectros se quitaron de la
librería (simulación de Clase 2):

| Orden de los mismos candidatos | MRR@25 |
|---|---|
| aleatorio | 0.138 |
| por error de masa (lo que hacen los baselines ingenuos) | 0.164 |
| prior de "NP-likeness" | 0.037 |
| **propagación de análogos** | **0.521** |

Repetido sobre 569 estructuras oscuras da 0.516, así que no es un artefacto de
compuestos bien estudiados.

Hiperparámetros que reportan: ventana de desplazamiento ±200 Da (±400 no aporta),
80–100 análogos por molécula (satura ahí), `p = 3–4` (con p=1 baja a 0.498).

## 4. El pool de candidatos: más no es mejor

- COCONUT 2.0 (~460–740 k productos naturales) + estructuras de train: es el pool que
  usan los mejores notebooks públicos.
- Ventana de masa **estrecha**: ±8.5–10 ppm es mejor que ±20 o ±30
  (0.524 vs 0.509 vs 0.500 de MRR de Clase 2). El timsTOF tiene un sesgo sistemático
  de ~+1.4 ppm y error por debajo de ~9 ppm.
- **Agregar todo PubChem cuesta −0.35 de MRR**: diluye la lista con isómeros
  irrelevantes. Agregar ChEBI + LIPID MAPS se veía positivo en validación pero bajó
  el LB de 0.299 a 0.295.

Lección: cada candidato extra que no es la respuesta empuja a la respuesta hacia
abajo. El pool debe cubrir el espacio químico del test (productos naturales), no ser
grande.

## 5. Preprocesamiento de espectros

Lo que reportan como mejor:

- piso de intensidad al 0.2 % del pico base, top-256 picos;
- tolerancia de alineación de picos 0.01 Da;
- **similitud de entropía espectral** (Li et al., *Nat. Methods* 2021) con
  ponderación de espectros de baja entropía, mejor que el coseno clásico
  (0.919 vs 0.895 de MRR en Clase 1);
- intensidad lineal + ponderación por entropía mejor que raíz cuadrada;
- fusionar los espectros de una misma molécula (1–16, mediana 3) antes de buscar:
  "multi-spectrum consensus" les subió el LB de 0.193 a 0.205.

## 6. Canales adicionales que ya probaron otros

El notebook líder (`haideptry`, LB 0.339) combina cuatro canales con un ranker GBDT
calibrado sobre ~31 features:

1. búsqueda directa en librería (entropía);
2. propagación de análogos;
3. **MetFrag-lite**: fragmentación in-silico rompiendo 1–2 enlaces y midiendo qué
   fracción de la intensidad observada queda explicada por la estructura candidata;
4. **modelo espectro → huella molecular** (transformer), con ranking por `f · z`
   (log-verosimilitud bayesiana exacta salvo constante).

Progresión reportada: librería 0.151 → +análogos 0.233 → +peso de clase calibrado
0.245 → +fragmentación 0.266 → +modelo de huellas 0.299 → +ensamble 0.336.

El canal 4 necesita entrenamiento (GPU); los canales 1–3 son puramente CPU.

## 7. El techo del leaderboard ahora mismo

Top público ≈ 0.339, con un pelotón muy apretado entre 0.324 y 0.336: la mayoría son
forks del mismo notebook. Un pipeline propio bien hecho de canales 1–2 debería
situarse en la zona 0.23–0.27 sin GPU.

## Literatura relevante

- **Spectral entropy similarity** — Li, Y. et al., *Nat. Methods* 18 (2021):
  la métrica de similitud que usan todos los notebooks fuertes.
- **MassSpecGym** (arXiv 2410.23326): benchmark de identificación/descubrimiento de
  moléculas desde MS/MS; define las tareas de retrieval y de novo y sus métricas.
- **MassSpecGym in the Wild** (arXiv 2606.19624): errores comunes de evaluación en
  este campo (fugas por estructuras repetidas entre train y test).
- **MIST-CF / SIRIUS**: anotación de fórmula molecular desde MS/MS. Predecir primero
  la fórmula y condicionar la búsqueda es la vía clásica para acotar el espacio.
- **FlowMS** (arXiv 2603.18397), **MassFormer** (arXiv 2111.04824): generación y
  predicción de espectros; útiles como lectura, no para un pipeline sin GPU.

## Fuentes

- Tutorial oficial: `inversion/casmi-denovo-tutorial-notebook`
- `prvsiyan/analog-propagation-casmi-2026-baseline` (CPU, documenta sus mediciones)
- `haideptry/enveda-casmi-2026-fast-spectral-cosine-baseline` (líder público)
- `yuki16/enveda2026-spectral-library-cosine-search-baseline`,
  `octaviograu/enveda-molecule-evidence-ranking`,
  `beraterolelk/0-336-sota-enveda-casmi26-analog-ranker`
