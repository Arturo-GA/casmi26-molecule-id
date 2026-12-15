# Ronda 95 — Una compuerta de una línea para el canje de cabeza (C2)

Fecha: 13-dic-2026. Sale de la ronda 94: de las 10 consultas del bloque 2-3 que pierden el primer
puesto dentro del pipeline guardado, 6 lo pierden en C2, que es el canje de rango 1.

## Qué son esas pérdidas

Caractericé las 10 comparando la cabeza vieja (la verdad) con la nueva:

- **En las 10 la cabeza nueva ya estaba en la lista.** Son reordenamientos, no inserciones.
- 8 de 10 conservan la fórmula molecular; las 2 que no, difieren en 2 y 3 anillos y tienen
  Tanimoto 0,20 y 0,09 contra la verdad, a masa de precursor prácticamente idéntica.
- Esqueleto de Murcko igual solo en 3 de 10; Tanimoto de 0,09 a 0,63.

## La compuerta y su medición

Regla candidata, calculable sobre salidas guardadas: **permitir el canje de cabeza solo si el
candidato entrante conserva la fórmula molecular del saliente.**

| Panel | Cabezas cambiadas por C2 | Ganancias de 1.º | Pérdidas de 1.º | Ganancias conservadas con la compuerta | Pérdidas evitadas |
|---|---|---|---|---|---|
| CIeaD (200) | 28 | 5 | 5 | **5 de 5** | **1 de 5** |
| Rypar (43) | 18 | 2 | 2 | **2 de 2** | **2 de 2** |
| Myco (51) | — | — | — | — | — (C2 no dejó estado guardado) |

Total medido: **conserva 7 de 7 ganancias y evita 3 de 7 pérdidas**. Las 7 ganancias conservan la
fórmula; 3 de las 7 pérdidas no la conservan.

## Honestidad sobre el tamaño

- El efecto es **+3 primeros puestos sobre 243 consultas**, del orden de **+0,006 de MRR**. Es
  pequeño.
- La evidencia de que el canje entre fórmulas distintas es malo son 3 casos de 3; bajo azar, la
  probabilidad de que ninguna de las 7 ganancias fuera de otra fórmula es **0,096**. No es
  significativo, es direccional.
- La regla se definió mirando los mismos datos con los que se evalúa. Para que cuente de verdad hay
  que comprobarla en np250 y en las 74 de myco, que es la regla de tres ejes.
- Lo que sí tiene a favor, además del dato: es **coherente con R36**, donde el canal de masa domina
  y la discriminación entre isómeros no quedó establecida. Cambiar la cabeza por un candidato de
  otra fórmula a la misma masa de precursor es justo el movimiento que el canal de masa no respalda.

## Lo que esto cierra

No existe otro criterio que separe los buenos canjes de los malos. Entre las 7 ganancias y las 7
pérdidas, el Tanimoto se solapa (ganancias 0,19-0,74; pérdidas 0,09-0,47) y el cambio de anillos
también. **La fórmula es el único separador que encontré, y vale una cabeza por panel.**
