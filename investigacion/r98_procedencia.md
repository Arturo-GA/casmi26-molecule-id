# R98: reordenar cada lista poniendo primero las candidatas que vienen del motor. **Pierde.**

Medido el 2026-12-13 con `exp102/r98_procedencia.py` → `exp102/r98_procedencia.log`. 4000
repeticiones de bootstrap, semilla 20261213.

Reordenamiento **estable**: primero las candidatas cuya InChIKey14 está en `eng_lists.json` de **esa
misma consulta y ese mismo replay**, después las forasteras, conservando el orden relativo dentro de
cada grupo. No se añade ni se quita nada, así que la columna «fuera del top 25» no puede moverse.

Las listas de motor **existen** en los dos replays (`w_base` y `w_nostrat`), con 607 consultas y una
media de **35,4 claves de motor por consulta**. `eng_lists.json` tiene la forma
`{molecule_id: {'smiles': [...]}}`.

## A (arm1)

| población | n | ΔMRR | IC 95 % | cabezas | forasteras |
|---|---|---|---|---|---|
| 357 limpias | 357 | **−0,01709** | [−0,03617, +0,00115] | 66 (4 ganadas, 11 perdidas) | 4832 de 8876 (54,4 %) |
| 74 timsTOF | 74 | −0,02560 | [−0,08115, +0,02154] | 20 (2, 3) | 861 de 1850 (46,5 %) |
| np250 | 250 | **+0,00835** | [+0,00057, +0,01765] | 3 (3, 0) | 3830 de 6250 (61,3 %) |
| 607 completo | 607 | −0,00662 | [−0,01835, +0,00446] | 69 (7, 11) | 8662 de 15126 (57,3 %) |
| ciead | 200 | +0,00471 | [−0,01311, +0,01993] | 23 (1, 2) | 53,5 % |
| rypar | 43 | −0,01907 | [−0,06630, +0,02478] | 15 (1, 0) | 62,6 % |
| myco | 51 | −0,02984 | [−0,08990, +0,01890] | 11 (1, 2) | 45,2 % |
| **mfsa** | 40 | **−0,10824** | **[−0,21252, −0,02294]** | 8 (0, **6**) | 65,1 % |
| mycoext | 23 | −0,01619 | [−0,13213, +0,08132] | 9 (1, 1) | 49,6 % |

## B (arm1 sin STRAT)

Prácticamente idéntico: limpias **−0,01823** [−0,03798, +0,00098], timsTOF −0,02344, np250 +0,00668
[+0,00015, +0,01480], 607 −0,00797. mfsa **−0,11517** [−0,21453, −0,02690], con 0 cabezas ganadas y
**6 perdidas**. Que A y B den lo mismo era de esperar: comparten las listas de motor.

## Lectura

**Línea cerrada en negativo, y con un caso que no admite duda.** En mfsa el intervalo de confianza
está **entero por debajo de cero** y el reordenamiento rompe **6 primeros puestos sin ganar ninguno**.
Eso no es ruido.

El único sitio donde gana es **np250** (+0,008, IC sin cruzar el cero, 3 cabezas ganadas y 0
perdidas), y tiene sentido: np250 son moléculas memorizadas, así que estar en la lista del motor es
señal de verdad. En las limpias la señal se invierte: **el 54 % de las candidatas del top 25 son
forasteras, y bajarlas en bloque empeora**, porque buena parte de las verdades llega por vías que no
son el motor (biblioteca, análogos, PubChem).

Dicho de otro modo: **la procedencia no es una señal de calidad en las limpias**, y las limpias son
el único sitio del panel que se parece al problema del test en el sentido de no estar memorizado.

## Las dos variantes que se pidieron y no están

- **Reordenar solo donde la brecha de puntaje entre el 1.º y el 2.º esté bajo la mediana:** no se
  puede hacer. El replay **no guarda el puntaje final por candidata**. `frozen_candidate_evidence.parquet`
  guarda rangos (`baseline_rank`, `main_rank`, `prefusion_rank`, `engine2_rank`, `pubchem_rank`) y
  puntajes de simulador (`ice`, `gl`, `proxy_gl`, `library_max`), pero **no el puntaje final fusionado
  con el que se ordenó la lista**, así que no hay brecha 1-2 que medir. No lo reconstruyo: una brecha
  recalculada por mí no sería la del pipeline.
- **`engine1_initial_verified.json`:** existe, pero solo en los replays viejos de `exp03`, `exp07` y
  similares, **no en `w_base` ni en `w_nostrat`**. Para estos dos replays la única lista de motor
  disponible es `eng_lists.json`, que es la que se usó.
