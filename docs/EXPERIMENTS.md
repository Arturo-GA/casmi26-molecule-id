# Bitácora de envíos

Actualización del 5-oct-2026: consultar la [tabla completa E1–E11 y submissions](CIERRE_20261005.md)
y [experiments/STATUS.txt](../experiments/STATUS.txt). El baseline medido actual
es V29/E10 **0.397**, E9 **0.397**, E7 **0.227**; E11 pendiente al cierre.
Trabajo experimental pausado. La tabla inferior conserva el inicio histórico.

Una fila por envío. `MRR val` es la métrica medida en la simulación propia (cuando
exista); `LB` es el puntaje público de Kaggle. Los detalles de cada corrida van en
`experiments/<id>/`.

| id | fecha | descripción | MRR val | LB | notas |
|---|---|---|---|---|---|
| exp_000 | 17-sep-2026 | v1: ventana ±10 ppm + propagación de análogos (sim³·Tanimoto), pool train+COCONUT, CPU | — | **0.230** | 47.7 min de 9 h; sin validación propia todavía |

Referencia del leaderboard el 17-sep-2026: top público 0.339, pelotón 0.32–0.34
(mayormente forks del mismo notebook), búsqueda en librería sola ≈ 0.151.

## Plantilla de notas por experimento

```
experiments/exp_000/
  config.json     CFG usado
  metrics.json    LB, tiempo de ejecución, diagnósticos del run
  notes.md        qué se cambió respecto al anterior y por qué
```

## Diagnósticos que conviene mirar en cada corrida

El script escribe `diagnostics.csv` con una fila por molécula:

- `n_candidates`: candidatos dentro de la ventana de masa. Si la mediana es muy baja
  el pool no cubre el espacio químico; si es muy alta, la ventana dilata el ranking.
- `best_direct`: mejor similitud contra un espectro de la misma masa neutra. La
  fracción de moléculas con `best_direct ≥ 0.60` es una estimación de la Clase 1.
- `best_analog`: mejor similitud de análogo. Si es baja, la propagación no tuvo de
  dónde agarrarse.
- `n_peaks`, `n_spectra`: tamaño de la evidencia disponible por molécula.
