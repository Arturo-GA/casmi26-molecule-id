# Ronda 65 — ¿vale reentrenar R34 antes del lunes? Números del commit 3672517

Fecha: 2026-12-12. Autor: hilo "Averiguar cómo es el test oculto".
Fuente: `origin/main` commit `3672517`, carpetas `experiments/r34_structural_finetuning`,
`r33_spectral_pretraining`, `r32_representation_foundation` y `r37_strong_base_transfer`.

## 1. Qué ganancia midió R34, y en qué panel

**Panel: NO es el np250 contaminado.** Es el desarrollo externo de R32: **4.096 identidades**
sacadas del train oficial, disjuntas en identidad y en esqueleto respecto del fit de 106.531
identidades. De esas 4.096, **3.556 tienen al menos dos candidatas de igual fórmula** en el
catálogo R32 de 117.324 estructuras.

**Pero la tarea de ese panel no es la de la competencia.** Cita textual del `RESULTS.txt`: *"La
formula es verdadera y la respuesta esta incluida por construccion"*. Es decir: fórmula verdadera
dada y respuesta presente. Resultados:

| modelo | MRR@25 | Top-1 | Top-3 |
|---|---|---|---|
| R33 + ajuste estructural (R34) | **0,649249** | 48,63 % | 77,38 % |
| misma arquitectura desde cero | 0,508130 | 33,41 % | 61,57 % |
| solo condiciones de adquisición | 0,322282 | 16,85 % | 38,63 % |
| prior de frecuencias | 0,268047 | 12,24 % | 32,19 % |

ΔMRR frente a desde cero **+0,141118**, IC95 [+0,130622, +0,151588]. En 56 consultas con rival de
igual fórmula, esqueleto y Tanimoto ≥ 0,65: 16/56 primero frente a 10/56. El grupo raro **no**
mejora (Top-1 38,68 % frente a 42,41 % desde cero).

El propio archivo lo acota: *"desarrollo observado, NO confirmacion independiente"*, y la reserva
de 1.024 identidades de R32 **sigue sin abrirse**. Además R34 eligió sus checkpoints en las 4.096
internas, cuyos espectros R33 ya había visto sin supervisión.

## 2. En cuántos primeros puestos difería de la base

**En ninguno, y está medido.** R37 (`DECISION.json`) hizo el incremento pareado sobre la base
pública fuerte, misma lista de candidatas, 384 consultas de evaluación:

```
"status": "KEEP_PUBLIC_BASE_UNCHANGED",
"selected_neural_weights": {"fp":0.0,"fp_mass16":0.0,"fp_isomer":0.0,"acquisition":0.0,"scratch":0.0},
"component_adopted": false, "submission": false, "public_test_score_of_R37": null
```

Los cinco pesos de fusión salieron **0,0** porque las ganancias de calibración quedaron por debajo
del umbral preinscrito de 0,002. Base: MRR 0,421494 y **132/384** primeros puestos; el control de
masa daba 134/384, y R34 ninguno. O sea: **cero cabezas cambiadas sobre la base**.

Y en recuperación abierta (R35, panel de 4.096 con el catálogo de 725.059 a 20 ppm) R34 da
**MRR 0,337024 / Top-1 18,94 %**. Como envío autónomo está muy por debajo de la pila pública.

## 3. Qué necesita para reentrenarse y cuánto costaría

Los pesos no están en ninguna máquina (`.gitignore` en las dos carpetas). Habría que rehacer la
cadena entera:

| paso | qué necesita | coste medido |
|---|---|---|
| instalar `torch` con CUDA | el `CLAUDE.md` dice que **no está instalado** en local | minutos a 1 h |
| `r32/prepare.py` | `train.parquet` (3 GB, está) → 113.228 identidades de fit, 631.801 espectros | ~50 min CPU (día 1 de R32 fue 23:19→00:07 UTC) |
| `r33/train.py` | 8 épocas, 57.467 pasos, FP32, 1 hilo, 6 GiB | **4 h 29 min** GPU |
| `r34/train.py` | 8 épocas, 54.062 pasos conjuntos a 0,5108 s/paso | **7 h 53 min** los tres brazos; ~4 h si solo el preentrenado |

**Total ≈ 9-10 h de GPU local**, una sola semilla, más la instalación y la preparación. Ocuparía
la RTX 5070 Ti casi todo el domingo, justo en la ventana de los envíos finales.

## 4. Recomendación: no reentrenarlo

1. **Ya está medido que no aporta a la base**: pesos de fusión 0,0 en el incremento pareado. No es
   que falte medirlo; se midió y salió cero.
2. **Como base de una final B autónoma sería mucho peor**: 0,337 de MRR y 18,94 % de Top-1 en
   recuperación abierta. La ronda 60 midió que un segundo final **0,004** peor ya cuesta
   probabilidad de medalla; uno que es decenas de milésimas peor la hunde.
3. **El 0,649 no es comparable con el tablero**: es una tarea cerrada con fórmula verdadera y
   respuesta garantizada. Compararlo con 0,532 sería un error de categoría.
4. El coste son 9-10 h de GPU el domingo y una semilla sin repetición, a cambio de un resultado ya
   conocido.

**Lo que sí tiene sentido** si hay ganas de una B distinta: la X‑1 que el hilo de papers propuso
(cambiar la constante de la fusión por rango recíproco sobre la rama de B), que reordena los
puestos 2-25 sin tocar los líderes y cuesta minutos, no horas.

## 5. Lo que no afirmo

No he ejecutado nada de R33/R34: todo esto es lectura del commit. Las duraciones son las que los
propios archivos registran en la RTX 5070 Ti con CPU a un hilo y tope de 6 GiB; una máquina
distinta daría otras. Y no puedo descartar que R34 aportara algo **fuera** de la fusión calibrada
que R37 probó, por ejemplo como filtro en consultas sin coincidencia de biblioteca: eso no se
midió.
