# Ronda 124 — El consenso entre energías como familia de rasgos, con definiciones exactas

Fecha: 2026-12-13 (UTC). Hilo de investigación. Evidencia de terceros + lectura de código.
No hay ninguna medición nuestra en esta ronda.

## De dónde sale

Buscando *reranking* de candidatos apareció **MSsystem** (`Wang-Hao723/MSsystem`, **licencia
MIT** en el código propio; terceros vendorizados conservan la suya), instantánea revisada del
2026-11-02 publicada con el manuscrito *MSsystem: natural product annotation using multiple
tandem mass spectra*. Es software de anotación de **productos naturales** por LC-MS/MS, y su
tesis central es justo nuestra situación:

> «matches every compatible MS/MS scan against experimental reference spectra, **aggregates
> spectral support at the candidate-structure level across repeated scans and collision
> energies**, and keeps the scan–reference–fragment links»

Detalle de entorno que importa: el `README` fija **CPython 3.13.5**, la misma que corre
Kaggle, e instala con `requirements.lock` (el ejemplo se validó además en 3.12.3 Linux).

## El hallazgo: una lista nombrada de rasgos de consenso, no una idea

En `matching/evirank_mv.py` (1221 líneas, leído de `raw.githubusercontent.com`) hay una tupla
`NATIVE_FEATURES` explícita, y en `candidate_feature_vector()` (línea 626) su cálculo. Los
rasgos por candidato son:

| Rasgo | Definición exacta en el código |
|---|---|
| `ce_support_mean` | media del soporte sobre las condiciones de energía |
| `ce_support_median` | mediana del mismo soporte |
| `ce_coverage` | fracción de condiciones de energía que lo soportan |
| `ce_top1_fraction` | fracción de condiciones en las que quedó **primero** |
| `ce_support_floor` | `min(ce_supports)` — el **peor** de sus espectros |
| `ce_support_range` | `max − min` |
| `ce_support_stability` | `1 − min(1, pstdev(ce_supports))`, y `1.0` si hay una sola energía |
| `reference_source_diversity` | diversidad de procedencia de las referencias que lo apoyan |
| `chemistry_consistency` | 1 si `consistent`, 0 si `contradicted`, `None` si nada |
| `candidate_structure_available` | 1 si el candidato tiene SMILES |

Por qué esto es distinto de lo que hacemos. El test tiene **1 a 16 espectros por molécula,
mediana 3** (ronda 31, con los metadatos del anfitrión), a energías distintas. Una agregación
por máximo o por media colapsa eso en un número y **tira el consenso**: no distingue entre un
candidato que gana en las tres energías y uno que gana por mucho en una y pierde en las otras
dos. `ce_top1_fraction`, `ce_support_floor` y `ce_support_stability` son exactamente esa
distinción, y se calculan **sin modelo nuevo, sin datos nuevos y sin GPU**, a partir de
puntajes que el pipeline ya produce por espectro y por candidato.

Enganche directo con el encargo a Codex de la fusión aprendida: estas son **columnas nuevas
para la misma matriz `X`**, no una línea de trabajo aparte. Es lo más barato que he propuesto
en varias rondas.

## Segunda cosa: la compuerta de cambio entre isómeros de la misma fórmula

El encabezado de `matching/v15_ce_consensus.py` (520 líneas):

> «The V15 base ranker first scores the candidate pool without this module. This module then
> examines only close, same-formula candidates already present in the V15 shortlist. **A
> switch requires agreement across query collision-energy conditions**, two symmetrically
> processed spectral views, mirror-collapsed library provenance profiles, and a
> query/reference analyzer-family anchor.»

O sea: no reordenan isómeros cercanos salvo que **varias energías coincidan**. Es una
compuerta de precisión, no una fuente de candidatos, y va justo sobre el bloque donde nosotros
perdemos (la ronda 117 recogió de terceros que forzar ranuras de isómeros desplazó el 95,2 %
de los candidatos verdaderos de rango 4-10). Si alguna vez se vuelve a intentar mover isómeros
cercanos, esta es la condición de guarda que yo pediría.

También declaran, igual que MS-AGG: «Reference collision energy is never imputed» y «Missing
or inapplicable views are neutral and cannot penalize a candidate».

## Tercera: confirma la pregunta abierta de la ronda 50

En la ronda 50 §3 dejé abierta una pregunta sobre nuestra Z-RRF: cuando un candidato no tiene
puntaje en un canal, ¿cuenta como **ausente sin contribución** o como un **cero** que lo hunde
frente a los que sí tienen puntaje? Dos bases de código independientes (MS-AGG y MSsystem)
adoptan explícitamente la convención **neutral**. No demuestra que la nuestra esté mal —sigo
sin localizar la implementación—, pero sube la prioridad de verificarlo, y verificarlo es
gratis.

## Lo que esta ronda NO dice

- No he medido nada. No sé si nuestro pipeline ya agrega por máximo, por media o por otra
  cosa; la ronda 31 lo dejó como «los promedia o los trata por igual», que es una lectura
  mía, no un dato verificado.
- No hay cifras comparables: el manuscrito trata de anotación con revisión de evidencia, no
  de MRR@25 en 400 moléculas, y no encontré en el repositorio una tabla de ganancia por rasgo.
  **No hay aquí ninguna promesa de delta.**
- La tesis de Zare Shahneh (ronda 7) ya decía que «unir energías ayuda solo con agregación por
  máximo». Eso y esto no se contradicen: el máximo es mejor que promediar, y estos rasgos
  añaden la forma de la distribución además del máximo. Pero conviene medirlo contra el máximo,
  no contra el promedio.

## Fuentes

- `Wang-Hao723/MSsystem`, instantánea 2026-11-02, MIT. `README.md`, `matching/evirank_mv.py`,
  `matching/v15_ce_consensus.py`, `SOURCE_MANIFEST.json`.
- Manuscrito *MSsystem: natural product annotation using multiple tandem mass spectra*.
