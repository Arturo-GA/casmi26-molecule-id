# Inputs montados por A, B, 59704742 y C — ¿hubo degradación silenciosa?

Medido el 2026-12-12 con `exp102/inputs_finales.py` → `exp102/inputs_finales.log`. Solo lectura de
los cuatro `kernel-metadata.json` locales.

## La hipótesis que se quería matar

En un repo público el 0,531 se rehízo y salió 0,519 porque al kernel le faltaban 7 de sus 23 inputs
(e160, ICEBERG/GLACIER) y el pipeline **siguió sin esas etapas, sin dar error**. Si 59704742 —el
«sin STRAT + sin VT» que cayó a 0,483— montaba menos datasets que B, su −0,049 sería un artefacto de
inputs ausentes y no diría nada sobre VT, y la conclusión de `vt_capa.md` habría que retirarla.

## Resultado: no hubo nada de eso

| kernel | dataset_sources | kernel_sources | competition_sources | model_sources |
|---|---|---|---|---|
| A, 59637501 (`arm1`) | 27 | 1 | 1 | 0 |
| B, 59681180 (`nostrat`) | 27 | 1 | 1 | 0 |
| 59704742 (sin VT, 0,483) | 27 | 1 | 1 | 0 |
| C (`cartera_c`) | 27 | 1 | 1 | 0 |

Comparados contra B uno por uno: **faltan 0, sobran 0 en los cuatro campos, en los tres kernels.**
Los conjuntos son idénticos, no solo del mismo tamaño. **La caída de 59704742 no se explica por
inputs ausentes**, y la lectura de `vt_capa.md` se mantiene: en público esa capa costó 0,049 de
verdad.

## Lo que sí apareció, y no era lo que se buscaba

**C corre en P100; A, B y 59704742 corrieron en T4.** Es la única diferencia de configuración entre
los cuatro (`machine_shape`: `NvidiaTeslaP100` contra `NvidiaTeslaT4`).

Esto no invalida nada por sí solo —la P100 no es más lenta que la T4 en fp32—, pero **sí abre la
puerta a la degradación silenciosa que se estaba buscando**, por otra vía: si alguna etapa del
pipeline tiene guarda de tiempo, un GPU distinto cambia qué cabe dentro de ella, y el pipeline
recortaría etapas sin dar error, igual que en el caso público. **Queda como comprobación obligatoria
antes de enviar C:** leer su log de commit y confirmar que e160, ICE/GL, extlib, analog y FRNet se
ejecutaron, y con cuántas filas cada una, contra el log de A. Si alguna etapa se recortó, C no se
envía.

## Pendiente

- El recuento de filas por etapa en el log de C, cuando termine. C arrancó a las 23:16 UTC del 12-dic
  tras casi tres horas en cola.
- Si la etapa `e180x` quita o degrada estructuras de `enveda-180`. Sin medir todavía; importa porque
  `enveda-180` es la única biblioteca timsTOF del entrenamiento (ver `i69_instrumento.md`).
