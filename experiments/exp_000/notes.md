# exp_000 — v1: recuperación + propagación de análogos (CPU)

Kernel: `jarturo/casmi26-analog-retrieval-cpu` v1 · 17-sep-2026 · **LB público 0.230**

## Qué hace

Pipeline de `kaggle/casmi26_retrieval.py` con la configuración de `config.json`:
ventana de masa neutra ±10 ppm sobre un pool de 729 322 estructuras
(275 705 de train + 453 617 nuevas de COCONUT), búsqueda espectral con
desplazamiento de masa ±200 Da sobre 2 535 152 espectros de referencia,
80 análogos por molécula y propagación `sim³ · Tanimoto`.

## Coste

| | |
|---|---|
| Tiempo total | 47.7 min (límite: 9 h) |
| Carga y limpieza de la librería | 70 s |
| Pool + masas exactas (RDKit) | 45 s |
| Búsqueda + ranking | 6.9 s por molécula × 400 |

Queda muchísimo margen de cómputo: se puede pagar un canal extra (fragmentación
in-silico, pérdidas neutras) o buscar por espectro en vez de fusionar.

## Diagnósticos: cuidado al leerlos

`diagnostics.csv` corresponde al `test.parquet` **visible**, que según el host está
formado por ejemplos tomados del propio train. Por eso:

- `best_direct` mediana 0.924 y **100 %** de moléculas con hit directo ≥ 0.60;
- eso es un artefacto del archivo visible, no una estimación de la Clase 1 real
  (que otros estiman en ~16 % del test oculto).

Lo único que sí es representativo aquí es el coste computacional y la salud del
formato: 400 filas, 25 candidatos cada una, 0 nulos, 0 fallbacks.

Lo que sí informa del test real: la mediana de 107 candidatos por ventana de masa
(mín. 2, máx. 604). Con 25 huecos y ~107 candidatos, el ranking tiene que subir la
respuesta desde una lista cuatro veces más larga de lo que cabe en el envío.

## Siguiente paso

Construir la validación propia (simulación de Clase 1 y Clase 2 quitando espectros
de la librería). Sin ella no se puede distinguir una mejora real de ruido, y el LB
solo permite 5 envíos por día.
