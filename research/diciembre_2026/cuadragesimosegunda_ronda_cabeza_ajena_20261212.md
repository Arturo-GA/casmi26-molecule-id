# Ronda 42 — Dónde buscar una decisión de cabeza que no venga de sanpier

Fecha: 2026-12-12 (hora de Perú). Corrige y sustituye la lista de la ronda 41.

## La corrección (del hilo de experimentos, 13:50 UTC)

- **"LB 0.531 Neural Rank-1 Swap" (sanpier) ES nuestra base**, la que lleva dentro el 0,532. No es
  un candidato a B, es A.
- **Iter17 de cosmorin solo reordena los puestos 2-25 con `KEEP1`**: el 0,531 y el 0,532 **comparten
  la cabeza**, así que no sirven como pareja (es exactamente el caso "cola divergente" de la
  ronda 40, +0,0024).
- Entre nuestros envíos, el que más cabezas mueve es **FRNet** (59637501 frente a 59637508), y solo
  en unas pocas moléculas.

Mi lista de la ronda 41 estaba mal: eran todos el mismo linaje. **Retirada.**

## El encargo, replanteado

Buscar un **linaje público de 0,52-0,53 cuya decisión del puesto 1 venga de otra fuente** y que no
herede de sanpier.

## Los cuatro candidatos del inventario que pueden no heredar

**[dato, de `kaggle_recursos_20261212/notas_crudas.md`]** Notebooks públicos en 0,531 cuyo linaje no
está registrado como copia de sanpier, más uno con mecanismo de cabeza explícitamente distinto:

| Notebook | Público | Por qué puede servir |
|---|---|---|
| **"Six-Model Fusion"** | 0,531 | Fusión con otro número de modelos. Si los pesos de fusión difieren, la cabeza puede diferir |
| **"Casmi26"** | 0,531 | Linaje sin registrar en nuestras notas |
| **evgendvorkin (EDA)** | 0,531 | Linaje sin registrar |
| **"0.522 explained ICE/GL rank-1 lock"** | 0,522 | **El único público con un mecanismo de cabeza declaradamente distinto**: fija el puesto 1 con ICEBERG/GLACIER, que son modelos de fragmentación, no el scorer del kit. Aviso: a 0,010 de la base, que por la ronda 37 ya entra en "algo peor" y recorta mucho la ganancia |

**Descartados por herencia:** `gaozheng123 "531 mqs10"` (copia de sanpier 0,531),
`c0nn1e np4ens` (ensemble de 2 scorers **del kit sanpier**), `banany338 v7/v8` (código de cosmorin
sin cambios), `dennis6886 Parent Spectrum Reranking` (ya está en el linaje), `TsingyuL` (mismo stack
público).

## Qué mirar en el código de cada uno (3 comprobaciones, minutos)

Para cada notebook, con `kg.ps1 kernel-pull <slug> <dest>` (solo lectura, no consume cómputo):

1. **¿De dónde sale la posición 1?** Buscar la variable o la función que construye la lista final y
   ver qué la ordena: el scorer del kit, una fusión de rangos, o un modelo de fragmentación.
2. **¿Importa `prvsiyan/casmi26-fp-models-v2` o el kit de sanpier?** Si sí, hereda la cabeza y no
   sirve, por mucho que la fusión de arriba sea distinta.
3. **¿Tiene una puerta tipo `LIB_TAU` o `KEEP1`?** Si la cabeza queda fijada por la biblioteca, la
   divergencia posible se reduce a las moléculas que la biblioteca no reconoce.

## Dos pistas de nivel más alto que no son envíos

Las divulgaciones de los puestos **206 (Japan OpenData Lab)** y **222 (abhishekgodara)** están por
encima de nosotros y su cabeza **no sale del scorer**: usan **tablas de quimiotaxonomía**, consenso
por género de origen sobre LOTUS, propagación de estructuras dentro del test y exclusión de ejemplos
publicados. Eso es una **fuente de decisión de cabeza distinta de verdad**, no una perilla. No es
algo que se pueda integrar en 48 horas, pero **es la dirección** en la que existe un segundo final
genuino, y conviene saberlo aunque esta vez no dé tiempo.

## Lo que esto NO dice

- **No he leído el código de ninguno de los cuatro.** No puedo: las páginas de código de Kaggle se
  renderizan con JavaScript y el navegador en la nube está retirado de este flujo porque genera
  avisos de permiso a Arturo. El `kernel-pull` hay que hacerlo desde la máquina de Arturo.
- "Linaje sin registrar en nuestras notas" **no** es lo mismo que "linaje distinto": puede ser otra
  copia y simplemente no haberse anotado. Por eso la comprobación 2 es la que decide.
- Los puntajes son los del inventario del hilo de Kaggle, no verificados hoy por mí.
- No se tocó ningún archivo del repositorio ni ninguna submission.
