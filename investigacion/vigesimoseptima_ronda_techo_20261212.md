# Ronda 27 — Techo real de la línea de fragmentos, medido contra la verdad

Fecha: 2026-12-12. Medido en este contenedor, CPU, sin red. Panel Rypar de 43 consultas
(`exp03/panel/labels.json` + `exp03/base531/results/replay_ranked.csv`). Código en
`/mnt/project-files/investigacion/r27_techo/`.

## 1. Dónde está la verdad en las listas del panel

Localicé la verdad por InChIKey14 (canonicalización de tautómero con RDKit, igual que el
scorer) en las 25 candidatas de cada consulta:

| Situación | Consultas |
|---|---|
| Verdad en el puesto 1 (acierto) | 8 de 43 |
| Verdad en los puestos 2–13 (recuperable reordenando) | **14 de 43** |
| Verdad ausente de las 25 (ningún reordenador la alcanza) | **21 de 43** |

Puestos de las 14 recuperables: 2, 2, 2, 2, 3, 3, 3, 4, 4, 5, 6, 9, 11, 13.

Esto coincide con lo que ya había medido en la ronda 18 por otra vía (21 de 22 fallos con un
hermano en la lista) y lo cuantifica: **la mitad del problema del panel no es ordenar, es
generar.** Ningún reordenador, por bueno que sea, toca esas 21.

## 2. Las 14 recuperables son todas del mismo problema

| Medición sobre las 14 | Valor |
|---|---|
| Misma fórmula molecular que el top-1 equivocado | **14 de 14** |
| Jaccard de la firma de fragmentos, verdad vs top-1 | mediana 0.655 |
| Masas en la diferencia simétrica | mediana 48 |
| Casos casi degenerados (≤4 masas de diferencia) | **3 de 14** |

Las 14 son isómeros de la misma fórmula. El término de masa y el de composición (R36, y el
`mass_lead` del stack) no pueden hacer nada ahí por construcción: ya están empatados. La única
evidencia disponible es la espectral. Eso explica por qué todo el esfuerzo de masa y
composición de las rondas anteriores dio incrementos de milésimas y por qué la celda de Codex
no movió ningún top-1 con fragmentos solos: hay que atacar exactamente estos 14.

De los 14, **11 son estructuralmente separables por fragmentos** (diferencia simétrica de 8 a
157 masas) y **3 son casi degenerados** (4, 4 y 4 masas de diferencia): justo la clase de
isómero de posición a la que Z-1 es ciego, medida en la ronda 26 con isorramnetina.

## 3. Cuánto valdría

MRR del panel ahora, contando solo las consultas donde la verdad está en la lista: **0.2825**.
Top-1: 8 de 43 (0.186).

| Escenario | MRR del panel | Top-1 |
|---|---|---|
| Actual | 0.2825 | 8/43 = 0.186 |
| Los 11 separables suben al puesto 1 | 0.4582 (**+0.1757**) | 19/43 = 0.442 |
| Los 14 suben al puesto 1 (techo del reordenador) | 0.5117 (+0.2292) | 22/43 = 0.512 |
| Techo absoluto, si además se generaran las 21 ausentes | 1.0000 | 43/43 |

**Dato**: +0.1757 de MRR en este panel es el premio de un reordenador de fragmentos perfecto.
**Inferencia, no dato**: no se traslada al leaderboard. Rypar es el panel de clase 3 más duro
y el test de 400 moléculas tiene otra composición; además un reordenador perfecto no existe.
Pero fija la escala: el reordenamiento de isómeros de la misma fórmula es, con diferencia, la
bolsa de valor más grande que he medido en todas las rondas, y todo lo demás que he propuesto
(el margen de confianza R-2, las constantes de fusión X-1/X-2, los pesos de MetFrag Y-1…Y-4)
son ajustes dentro de esa misma bolsa, no bolsas nuevas.

## 4. Consecuencia para lo que hay que hacer

1. **Dejar de buscar señal fuera de la misma fórmula.** 14 de 14 de los fallos recuperables son
   isómeros de fórmula idéntica. Masa, composición, fórmula y prior de popularidad están
   agotados en este panel por construcción, no por mala implementación.
2. **Z-1 (ronda 26) apunta al lugar correcto**, y su techo aquí es 11 de 14, no 14 de 14. Los 3
   degenerados necesitan algo que distinga posición de sustituyente, no masa de fragmento:
   pérdidas neutras características y efecto orto (Y-2 e Y-4), o la intensidad relativa de la
   misma masa entre isómeros, no su presencia.
3. **Las 21 ausentes son el otro 50 %** y son un problema de generación, que es el terreno del
   otro hilo (clase 3, bibliotecas generadas, ronda 13). No lo duplico aquí, pero el número es
   el argumento más fuerte a favor de ese trabajo: vale tanto como todo el reordenamiento junto.

## 5. Advertencias sobre estas cifras

- Mi canonicalización de tautómero puede no coincidir exactamente con el scorer oficial en
  algún caso; 8 de 43 aciertos es el número que sale con la mía, no una lectura del LB.
- `replay_ranked.csv` es la lista reproducida del bloque 0.531 sobre el panel Rypar, no la
  submission final; el orden puede diferir del que se envió.
- No pude puntuar Z-1 real sobre estos 14 casos: hace falta `train.parquet` con los espectros,
  que no está en este contenedor. La separabilidad medida es **estructural** (existe una
  diferencia de masas), no **observada** (que esa diferencia aparezca en el espectro). Esa
  segunda medición es exactamente lo que debe hacer el hilo de experimentos, y es barata: son
  14 consultas.
