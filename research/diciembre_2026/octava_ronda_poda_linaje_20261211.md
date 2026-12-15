# CASMI 2026, octava ronda: podar del 0,531 lo que resta fuera del tablero público (11-dic-2026, ~02:00 UTC)

Arturo pide líneas nuevas que nos separen del 0,532. Esta ronda no viene de un artículo. Sale de nuestros propios replays: las etapas del linaje 0,531 se ajustaron contra 124 moléculas públicas, y **los 1.207 equipos empatados llevan exactamente las mismas etapas**. Si una etapa resta en datos que no son el tablero público, quitarla es la forma más barata de quedar por encima de todos ellos en el privado.

## Método

Los replays nativos del 0,531 en Rypar (43), CIeaD (200) y Myco (51) guardan la salida de cada etapa del notebook:

- `submission_pre_*.csv` en `exp03/base531/results`, `exp03/base531/ciead/results` y `exp07/base531/results`;
- el orden de las etapas se tomó de `baseline/kaggle_v1/source_decoded/cell_14..40.py`.

Para cada etapa calculé el MRR@25 antes y después de aplicarla:

- InChIKey14 con RDKit, con y sin canonicalización de tautómero;
- IC95 % por bootstrap de consultas (2.000 réplicas);
- solo 294 consultas, todas de clase 2 y 3. Ninguna tiene espectro en train.

Scripts y salida completa: [ablacion_linaje/](ablacion_linaje/) (`stage.py` por panel, `pair2.py` agregado, `salida.txt`).

## Resultado (dato)

| Etapa (celda) | ΔMRR@25 en 294 | IC95 % | Primeros +/− | Listas cambiadas |
|---|---:|---|---|---:|
| Merge del nivel virtual + acuerdo (35) | −0,0297 | [−0,039; −0,021] | +0/−2 | 67 |
| e160: overlay de consenso de fórmula, AN2 y fusión de isómeros (39) | **+0,0469** | [+0,033; +0,061] | +9/−2 | 111 |
| **STRAT (39, últimas líneas)** | **−0,0155** | **[−0,024; −0,009]** | **+0/−4** | 42 |
| C2, swap neural del primer puesto (40) | −0,0013 | [−0,021; +0,018] | +8/−8 | 116 |
| APRIOR + UNIQ (21-22) | −0,0083 | [−0,015; −0,002] | +0/−0 | 54 |

Por panel, STRAT da: Rypar 0 (no actúa), CIeaD −0,017 (−4 primeros), Myco −0,023. **Nunca suma.**

### Qué hace STRAT

`experiments/sesion_20261208/baseline/kaggle_v1/source_decoded/cell_39.py` (rama exp/sesion-8-dic) toma el "grupo débil":
- sin biblioteca ≥ 0,825;
- líder sin cambios en las etapas APEX, FR325 y APRIOR;
- solo modo positivo.

A ese grupo le devuelve la lista anterior al overlay. Es decir, deshace allí e160, que en estos paneles es la etapa que más suma. El autor eligió el grupo "weak" mirando el tablero público.

En el test visible, STRAT cambia 12 de 400 listas y 1 primer puesto (`baseline/kaggle_v1_outputs`, `submission_pre_strat.csv` frente a la salida de STRAT).

## Inferencia: cuánto vale en el privado

- En los paneles, cada lista que STRAT toca pierde en promedio ~0,108 de rango recíproco: −0,0155 × 294 / 42.
- Si esa tasa se transfiere a las 12 listas del test, quitar STRAT vale **≈ +0,003 MRR** en el test completo. En el privado serían unas 8 listas, con un rango de +0,002 a +0,004.
- Es más que el +0,001 del notebook de cosmorin, y actúa sobre otra parte del linaje: STRAT corre antes que la fusión de los puestos 2–25.

**C2** es una moneda al aire en local (+8/−8). En el público se le atribuye +0,004, que es medio cambio de primer puesto sobre 124 moléculas. No recomiendo quitarlo por EV. Sí sirve como fuente de varianza en un segundo final, si se busca alejarse del empate.

**APRIOR** también resta en los paneles, pero es un prior de adquisición diseñado para el timsTOF de Enveda, y los paneles vienen de otros instrumentos. **No recomiendo tocarlo** sin medirlo antes en datos de Enveda (ver criterio).

## Experimento propuesto: P-1, final 0,532 + FRNet + cola sin STRAT

- **Cambio:** `STRAT_ON = False` en la celda 39 del notebook del final 59637501 (0,532 de cosmorin + FRNet + cola). Nada más. El resto del notebook queda byte a byte igual.
- **Validación previa (CPU, 1–2 h):**
  1. Repetir mi tabla con los replays de las **357** consultas de EXP93 (añade MFSA y Myco-ext) y con los pesos del perfil privado (`exp93/perfil_test_privado_pesos.json`).
  2. **Medirlo sobre las listas con FRNet + cola**, no solo sobre la base: comprobar que la cabeza FRNet no anula ni invierte el efecto. Si la cabeza corre sobre Exp19 y Exp19 hereda STRAT, el efecto se mantiene.
  3. Si existe replay por etapas del panel NP-250 de Enveda, medir allí STRAT y APRIOR. Es el único panel del mismo dominio que el test.
- **Criterio para gastar un envío:** ΔMRR ponderado > 0 con IC95 % que excluya 0 en las 357, cero primeros puestos perdidos atribuibles a quitar STRAT y, si existe el replay NP-250, ΔMRR ≥ 0 en NP-250.
- **Coste:** la validación, 1–2 h de CPU. El notebook, una ejecución en T4 (la misma duración que el final actual) y un envío.
- **Qué esperar del público:** STRAT entró al linaje porque subía el público. Quitarlo puede bajar el público entre 0,001 y 0,003, o dejarlo igual (toca ~4 listas públicas). **Eso no invalida la idea.** La apuesta es justamente que esa etapa está sobreajustada a las 124 públicas. Hay que decidirlo con los replays, no con el público.
- **Objeción más fuerte:**
  - Las 294 consultas son estándares externos de clase 2 y 3, no extractos de Enveda.
  - En el test, STRAT solo toca 12 listas, así que la ganancia esperada es pequeña en valor absoluto. Pero es positiva con IC claro, y nadie del empate la tiene.
  - El grupo débil se define por biblioteca y modo, no por instrumento, así que la transferencia a esas 12 listas es razonable. Aun así, no está demostrada en datos de Enveda.

## Línea derivada (si P-1 se confirma)

**P-2. Revisar el resto del linaje con la misma lupa.** Las etapas añadidas después del 0,509 (P5tail, APEX_EXTLIB, E180X, NPX/NPF y la propia fusión de cosmorin) suman, cada una, entre +0,001 y +0,004 en el público, es decir, menos de un primer puesto sobre 124. Cualquiera que reste con IC < 0 en las 357 y en NP-250 es candidata a quitarse.

Con la tabla de este documento:
- P5tail resta un poco en los tres paneles (−0,0003 / −0,0011 / −0,0009);
- APEX_EXTLIB quita 2 primeros en CIeaD;
- FR3-25 suma en los tres (+0,005 / +0,005 / +0,008) y debe quedarse.

---

## Adenda 11-dic ~02:30 UTC: P-1 confirmado; siguientes cortes en la misma veta

EXP101 confirmó P-1:
- NP-250: +0,0085 [0,002; 0,017], con +4/−0 primeros puestos.
- 294: +0,0155, con +4/−0.
- Junto con el prior en los puestos 2–25 (H-3b), la suma da +0,028 en las 294 y +0,012 en NP-250.

Quedan estas propuestas, por orden de coste:

**P-2. Ablación completa por etapa en NP-250 y en el holdout de 63 (CPU, 1 h).**
- Cómo: correr `ablacion_linaje/stage.py` (o la lógica de `exp101/p1.py`) sobre `exp92/np_out` y `exp87/p63_out`, que tienen snapshots `submission_pre_*`.
- Etapas a mirar: APEX_EXTLIB (−2 primeros en CIeaD), P5tail (resta un poco en los 3 paneles), APRIOR (−0,008 en 294, posible efecto de dominio), E180X, NPX/NPF y **C2** (+8/−8 en 294).
- Criterio para quitar una etapa: ΔMRR < 0 con IC que excluya 0 en NP-250 **y** en 294. Si es una etapa tardía, se revierte con el snapshot, como STRAT. Si es temprana, se pasa a la réplica de RunPod para correr el stack sin ella.

**P-3. Medir el Iter17 de cosmorin y C2 en la réplica de RunPod sobre 357 + NP-250.**
- Hoy sostiene la base 0,532 un +0,001 público, es decir, menos de un primer puesto.
- Si Iter17 resta en local, la mejor base para el privado es 0,531 sin STRAT + prior, sin Iter17.
- Lo mismo con C2. Su +0,004 público equivale a medio cambio de primer puesto, y en 294 da +8/−8.

**P-4. C2 filtrado por FRNet (CPU, 1–2 h, con los logits de FRNet ya calculados).**
- Cómo: conservar el cambio de primer puesto de C2 solo si FRNet pone al nuevo líder primero o segundo entre las tres primeras. Si no, revertir al líder previo a C2.
- Razón: C2 es una moneda al aire (+8/−8) y FRNet-cabeza es +12/−4. Usar el acuerdo como compuerta debería quedarse con los aciertos de C2 y descartar sus errores.
- Criterio: primeros puestos netos ≥ +3 frente a C2 nativo en 357 + 250, sin pérdidas en NP-250.

**P-5. FRNet como columna de rango en los puestos 2–25, junto con el prior (CPU, 2 h).**
- Hoy FRNet solo actúa sobre la cabeza.
- El prior como columna 2–25 dio +0,0155 en las 294, lo que indica que los puestos 2–25 del 0,531 están mal ordenados.
- Cómo: añadir los logits de FRNet (z-score dentro de la lista) como segunda columna, con el peso elegido en las 294 y comprobado en NP-250 y en el holdout de 63. Control: logits del espectro donante.
- Criterio: mejora sobre H-3b con IC > 0 en el holdout.

**P-6. Bloque VT de 3 con líder fijo (requiere volver a correr e160, en RunPod).**
- El censo de `research_wide/vt_post_e160` recupera angustone B y acevaltrato sin pérdidas de cobertura en Rypar y CIeaD.
- El merge VT resta −0,030 en 294 y lo arregla después e160.
- Hace falta la ejecución nativa para conocer el MRR. Va solo si la réplica de RunPod ya está en marcha.
