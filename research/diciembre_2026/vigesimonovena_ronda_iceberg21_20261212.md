# Ronda 29 — ICEBERG 2.1: pesos públicos MIT sin NIST, y una trampa de reglas

Fecha: 2026-12-12. Búsqueda web; `zenodo.org` está bloqueado desde este contenedor, así que la
ficha del registro la leí por la vía de recuperación de páginas, no descargué nada.

## 1. Por qué vuelvo aquí

La ronda 27 midió que **las 14 consultas recuperables del panel son 14 de 14 de la misma
fórmula** que el candidato equivocado. La ronda 28 propuso Z-3 y experimentos la cerró con una
medición mejor que la mía: en 7 de 10 casos rescatables el puntaje de fragmentos empata con
todos los decimales, es decir no hay ni un pico observado exclusivo de uno de los dos isómeros.
Las reglas de fragmentación hechas a mano no separan isómeros. Punto.

Pero en el propio repo hay una medición que sí lo hace: **ICEBERG nativo logró 114 primeros
puestos de 190 productos naturales con isómeros de igual fórmula** (`exp57`). Un 60 % en
exactamente el problema donde está todo nuestro margen. El modelo aprendido sí separa isómeros
porque aprendió qué enlaces se rompen; mis BDE de tabla no.

Así que la pregunta útil no es inventar otra regla, es: **¿tenemos la mejor versión de ICEBERG?**

## 2. La trampa de reglas, primero

El artículo de ICEBERG 2.0 (*Nature Methods*, 9-dic-2026, s41592-026-03376-4) reporta top-1 de
**40.0 %** en NIST'20 `[M+H]+` frente a 25.1 % de la versión anterior, y top-10 de 92 %. Y dice
de forma explícita que **los pesos preentrenados derivan de la biblioteca comercial NIST'20 y
están restringidos a quien tenga licencia de NIST'20**.

Esos pesos **no se pueden usar**: la competencia prohíbe todo lo entrenado con NIST. El 40 % y
el 92 % de titular son de un modelo prohibido. Si alguien copia el número del titular y baja
"los pesos de ICEBERG 2.0" sin mirar cuál, nos descalifica.

**Acción de cumplimiento, hoy**: verificar qué fichero de pesos está en el dataset de Kaggle que
usa el stack y de dónde salió. `exp19` dice "los pesos públicos", que en el ms-pred de 2023 eran
los de `canopus_train_public` (derivados de GNPS, sin NIST) y entonces está bien. Pero conviene
dejarlo escrito con el sha256 del fichero y su procedencia, porque ICEBERG también distribuyó
pesos NIST bajo licencia y el 0.532 ya está enviado.

## 3. Lo que sí es usable

Zenodo, registro **24285358**, "ms-pred public models — ICEBERG 2.1 release", **licencia MIT**,
345.9 MB en cinco ficheros:

| Fichero | Tamaño | Entrenamiento |
|---|---|---|
| `iceberg_msg_all_gen.ckpt` | 41.6 MB | MassSpecGym completo, energías de colisión imputadas |
| `iceberg_msg_all_inten.ckpt` | 40.6 MB | igual |
| `iceberg_msg_sim_gen.ckpt` | 41.6 MB | subconjunto de simulación de MassSpecGym |
| `iceberg_msg_sim_inten.ckpt` | 40.6 MB | igual |
| `glacier_msg_sim.ckpt` | 181.6 MB | igual |

El `msg` de los nombres es MassSpecGym. **Ninguno es NIST**: MassSpecGym se compone de MoNA,
MassBank, GNPS y MSnLib propio (descarga del 27-may-2024), y el propio artículo de MassSpecGym
dice que las bibliotecas de NIST no están disponibles para aprendizaje automático por
restricciones de licencia. Top-1 reportado en MassSpecGym: **42 %**, top-10 81 %.

Código de inferencia: `ms-pred`, MIT. Hay un espejo activo (`tmach22/ms-pred`, MIT, empujado
2026-05-18) además del original de samgoldman97.

## 4. Qué propongo, y qué no

**No propongo** reconstruir el pipeline a dos días del cierre. Propongo una sola comparación,
con el resto del stack congelado:

1. Bajar los dos `iceberg_msg_all_*.ckpt` (82 MB, MIT) y subirlos como dataset privado.
2. Correr ICEBERG 2.1 exactamente donde `exp57` corrió el nativo: las **190 consultas con
   isómeros de igual fórmula**. Criterio: primeros puestos frente a los 114 de referencia, con
   IC95 pareado por consulta.
3. Si sube de forma clara (digamos ≥124 de 190, que es la mitad de la mejora relativa que el
   artículo reporta entre versiones), sustituir los pesos en el canal de simulador del stack y
   medir en los paneles 294/357. Si no sube, se queda como está y no se toca nada.

Esto es un cambio de pesos, no de arquitectura ni de celdas: el canal `ice` ya existe en
`cell_09` y `cell_12`. Es la intervención de menor riesgo que apunta directamente al único sitio
donde hay margen medido.

## 5. Riesgos y lo que no sé

- **No sé si `exp19` usó ya pesos MassSpecGym.** Si los usó, esta ronda no aporta nada nuevo y
  hay que decirlo así. Es lo primero que debe comprobar experimentos.
- **MassSpecGym no declara licencia de datos en el artículo.** Los pesos son MIT; los datos de
  origen son abiertos (MoNA, MassBank, GNPS) pero sin licencia explícita en el paper. Para la
  regla que nos aplica (nada entrenado con NIST) está limpio; para publicar algo no.
- **Coste de inferencia sin medir.** `exp19` calculó 22 697 estructuras a tres energías, así que
  el orden de magnitud es conocido para la versión vieja; la 2.1 puede ser más caro.
- **El 42 % de MassSpecGym no es nuestro dominio.** MassSpecGym es química general; el test son
  productos naturales en un timsTOF. Los 114 de 190 de `exp57` son la referencia que importa.
- La movilidad iónica queda cerrada: `COMPETITION.md` dice que el test excluye CCS y movilidad a
  propósito, así que no hay señal ortogonal por ahí.

Fuentes:
- [ms-pred public models — ICEBERG 2.1 release, Zenodo 24285358](https://zenodo.org/records/24285358)
- [Neural spectral prediction for structure annotation with tandem mass spectrometry, *Nature Methods* 2026](https://www.nature.com/articles/s41592-026-03376-4)
- [Nota de prensa con las cifras de ICEBERG 2.0](https://www.sflorg.com/2026/12/chm12092601.html)
- [MassSpecGym: A benchmark for the discovery and identification of molecules](https://arxiv.org/html/2410.23326v3)
- [ms-pred (espejo MIT)](https://github.com/tmach22/ms-pred)
