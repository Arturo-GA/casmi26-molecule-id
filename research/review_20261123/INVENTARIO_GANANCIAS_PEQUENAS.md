# Inventario de ganancias pequeñas no adoptadas (23-nov-2026)

Pedido de Arturo: buscar en los experimentos anteriores (de Claude y de Codex) los que tuvieron poca ganancia y
reevaluar si se pueden apilar. Lectura hecha por un subagente de solo lectura sobre `docs/HISTORIAL_EXPERIMENTOS.md`,
`experiments/STATUS.txt`, los `RESULTS` de cada carpeta y las revisiones de `research/`. Los números están
transcritos de esos archivos: **comprobar la cita antes de apoyar una decisión en uno de ellos**. Los rangos de
ganancia esperada son juicio, no medidas.

Alias: `ST` = experiments/STATUS.txt · `PM` = experiments/exactmass_prod_20261121/RESULTS.txt · `CS` =
experiments/col_signals_20261120/RESULTS.txt · `EP` = experiments/eprior_20261122/RESULTS.txt · `CX` =
research/codex_review_doclead_20261123/REVIEW.md · `R94` = experiments/r94_external_promotions/RESULTS.txt · `NB60`,
`NBAP`, `NBPG` = notebooks públicos guardados en research/review_20261120/public (60 brazos, APRIOR, sondas UNIQ).

## Lectura rápida

1. Casi todos los positivos pequeños se midieron contra bases propias débiles o dentro de enveda-180 (química
   sintética). Solo las filas 1–16 se midieron sobre listas reales de la tubería pública, casi siempre en R10.
2. R10 ya dio dos veces el signo contrario al leaderboard: la lista congelada 0.465 supera allí a la final 0.479, y
   el modelo HR sumaba +0,012 en R10 y restó 0,014 en el leaderboard. Un intervalo sobre cero en R10 no basta.
3. La base 0.501 ya trae: consenso que protege al líder, comprobación de fragmentos, documentación del pool en los
   puestos 2–25, prior de masa, red de vecinos, biblioteca externa (coseno 0,80), cola P5, FR 3–25, APRIOR, UNIQ,
   NPX y E180X. Varias señales nuestras ya están absorbidas ahí.
4. Calibración con el leaderboard público: cada capa de solo cola dio +0,001 a +0,003 (FR 3–25 +0,001, cola P5
   +0,002, APRIOR +0,003). Las reglas de líder validadas fuera de línea fallaron (APRIOR con líder libre 0,498 →
   0,459; reordenador de isómeros −0,021).
5. Un par del leaderboard no resuelve +0,002 (ruido de reejecución ±0,002): hay que medir el conjunto apilado.

## A. Medidos sobre listas reales de la tubería pública

| # | Ensayo | Señal | Efecto medido | Actúa en | Por qué no se adoptó |
|---|---|---|---|---|---|
| 1 | TIER-DOC (efecto lateral de P17) | Documentación de PubChem también para candidatas fuera de la tabla del pool, puestos 2–25 | R10: 0,4339 → 0,4414; con la función real, +0,0074 en 457, cambia 506/512 listas y 0 líderes (PM:272, CX:87-94). Sin intervalo | cola | Nunca fue brazo propio; va mezclado en la sonda DOCLEAD |
| 2 | DOCLEAD regla F (P16–P21) | Documentación a nivel de líder con protecciones | μ 0,5: +0,014 [−0,000; +0,028], 24/13. μ 0,25: +0,008 [+0,001; +0,015], 10/3. Suelo pop ≥ 4: +0,014, 18/8. Banco P21: productos naturales +0,021, cribado −0,035 | líder | Criterio de P17 no cumplido; Codex pide corregir compuerta y claves |
| 3 | R21-P1 | Calidad de la coincidencia pico–fragmento (≤ 2 cortes), fusión fija w = 0,20 | R10-384: 0,4215 → 0,4301, primer puesto 132 → 135, 3 corrige/0 daña; contra su control de máscaras +0,0015 n.s. | todo el orden a peso bajo | La confirmación R21-P2 nunca corrió (reserva sellada) |
| 4 | R37 | Distancia de masa del precursor como votante | +0,0062 [−0,0006; +0,0135] | todo | Ya absorbido: la base lleva el prior de masa y en el leaderboard dio +0,000 |
| 5 | R94 umbral de coseno 0,90 | Exigir más coseno a la biblioteca externa | +0,0147 local (4/0) | líder | Contradicho por el leaderboard público (0,85 → 0,80 dio +0,006). No enviar |
| 6 | R94 comparador candidata–líder | Veto de la promoción de biblioteca | +0,011 [−0,004; +0,026], 4/1; fuera de esqueleto +0,0035, 6/2 | líder | Exploratorio (29 consultas) |
| 7–9 | R10/R8, R30, R39, R63-D, R48 | Cabezas y contrastes propios sobre R10 | +0,0005 a +0,003, intervalos con cero; los controles sin señal ganan lo mismo | cola | Pesos retirados |
| 10–11 | R67B/R68, conjugados de aminoácidos | Reparaciones del generador de candidatas | 1 ganancia en 20; 0 en 40 frescas; 4/16 conjugados | recuperación | No replicado; el generador público bajó el leaderboard |
| 12–13 | P15, P7 | Familia del modelo HR | +0,008 y +0,001 en R10 | cola | Familia negativa en el leaderboard |
| 14 | R93 | Sustituir puestos 11–25 por candidatas ausentes según popularidad | +0,0013 en redes aisladas; 0 altas en la base real | cola | Cerrado |
| 15 | E9 parsimonia | Parsimonia de fragmentación en los 10 primeros | Leaderboard 0,393 frente a 0,390 (base antigua V29) | 10 primeros | +0,003 de un solo par cabe en el ruido |
| 16 | Revisión individual por LLM | Criterio químico caso a caso | Grandes en catálogo cerrado; sobre base fuerte 98 → 93 | líder | No corre sin conexión en Kaggle |

## A-II. En los 250 productos naturales, contra scorers sueltos

| # | Ensayo | Señal | Efecto medido | Nota |
|---|---|---|---|---|
| 17 | PATTERN multibiblioteca ("APRIOR+") | Patrón de aductos entrenado con pluskal_ms2 (MSnLib) | Sobre el kit: solo pluskal +0,024 [+0,008; +0,039], 83/28; solo enveda-180 +0,010 n.s. (CS:62-64). Sobre el FPNet fold-safe +0,001, mejor λ +0,013 | La APRIOR pública (solo enveda-180) dio +0,003 en el leaderboard. **En reevaluación: experiments/aprior_plus_20261123** |
| 18 | EPRIOR | Energía, forma, intensidad | +0,018 dentro de la campaña; conserva 14 % fuera de química vista | **Leaderboard 23-nov: −0,013. Fuera** |
| 19 | EPRIOR regla de desafío | Líder cambia si HR y EPRIOR coinciden | 1.744/15 dentro de enveda-180 | Depende de HR (negativo) |

## A-III. Sobre bases propias débiles o catálogos cerrados (no transfieren o no se midió)

R1/R1B orden de energías (+0,014; en la base real −0,013) · multivista R6, R44–R47 (+0,010 a +0,022; sobre scorers
públicos n.s. o negativo) · R8, R28, R36, R63-D, R65-C · R81–R84 (en la base real −0,003 a −0,054) · R85–R89
incorporación protegida (en la base real 0 altas) · R72 fragmentos teóricos entre isómeros (22 → 27 de 76 entre
los 3 primeros, catálogo cerrado) · R73 picos desplazados frente a análogos (se abstuvo en 40/40 sobre la base real)
· E16 sesgo de masa por polaridad (+1,9 ppm en positivo, +0,5 en negativo; **nunca medido en MRR**, es cambiar un
centro único de −1,5 ppm por uno por polaridad) · R19 ventana de precursor por vista (no ejecutado).

## B. Las que conviene reevaluar primero (sin mover el líder)

1. **TIER-DOC en la cola**: medir el brazo solo, con intervalo y suben/bajan; separar respuestas del pool de las
   solo-PubChem. Sesgo conocido: en R10 el 79 % de las respuestas son solo-PubChem. Esperado en el leaderboard:
   +0,000 a +0,004.
2. **APRIOR+**: reentrenar la celda APRIOR con pluskal_ms2. Esperado +0,000 a +0,003. (En curso.)
3. **Evidencia de fragmentos como votante de cola** (R21, E9, R72), midiendo lo que añade sobre la capa FM-TAIL.
   Esperado residual +0,000 a +0,004.
4. **DOCLEAD conservadora** (μ 0,25 o suelo pop ≥ 4), solo si su par del leaderboard no sale negativo.
5. **EPRIOR por grupos**: descartado tras el −0,013 del leaderboard, salvo los dos observables que transfieren a
   productos naturales (caída de TIC 40→60 eV y profundidad a 60 eV), y con poca expectativa.
6. **Comparador R94** en la banda de coseno 0,80–0,90 (nunca el umbral 0,90).
7. **Reparaciones del generador** insertando solo en puestos ≥ 20. Esperado ~0.
8. **El banco que falta**: la reserva sellada R21/R22 (480 moléculas externas nuevas, canales de la base 0.479 en
   caché, etiquetas nunca abiertas). Abrirla daría una confirmación fresca para las capas de cola; requiere una
   corrida de GPU en Kaggle y **pedido explícito de Arturo** (es una reserva sellada).

## C. Negativos claros (quedan fuera)

Modelo HR en el ensamble neuronal (−0,014 y −0,011) y cualquier variante con más voz neuronal en el líder (−0,053)
· EPRIOR (−0,013) · R80 polaridad (−0,046) · R81 aductos (−0,054), R82 energías (−0,013), R83 · R23 maestro, R19
recuperación ampliada · R25, R26, R33, R49, R51, R59B, R65-E · BPI como entrada del scorer (−0,16 a −0,18 en
productos naturales), estructura de energías y contexto como entradas · isótopos · prior taxonómico P20 · líder por
documentación sin protección (−0,009 a −0,032) · generadores del 17-nov · umbral de coseno 0,90.
Del leaderboard público: reordenador de isómeros −0,021; w_top 0,25 → 0,35 −0,020; FPNet reentrenados −0,007 a
−0,024; PubChem sin prior de documentación −0,035; APRIOR con líder libre −0,036.

## D. Sorpresas y avisos

- **"Líder fijo" solo vale dentro de cada etapa.** En la base 0.501, UNIQ, NPX y E180X actúan después y pueden
  subir el segundo puesto a líder: una capa de cola insertada antes puede cambiar líderes finales. Hay que mirar
  los líderes finales de cada sonda contra el control.
- En R10, quitar el prior de documentación del pool mejora (+0,006) y extenderlo a las candidatas de PubChem
  también (+0,007): la tabla pública deja en cero a las candidatas de PubChem y R10 está lleno de respuestas
  solo-PubChem. No prueba que la documentación en cola ayude en el test.
- La APRIOR pública con líder libre tenía fuera de línea 16 aciertos/6 fallos y perdió 0,036 en el leaderboard: es
  el precedente más directo contra reglas de líder con conteos favorables (DOCLEAD 24/13).
- El aporte aislado de la APRIOR pública sí está publicado (+0,003 en cola).
- Etiquetas desfasadas en el historial: las filas PM-HR y EPRIOR dicen "adoptado" y filas posteriores los retiran.
- **Comprobado el 23-nov:** la celda de biblioteca externa de la base calcula la masa neutra del formiato con el
  alias `[M+HCOO]-`, que no coincide con `[M+CH2O2-H]-` del test (17 moléculas del test visible tienen un espectro
  de formiato, 2 solo de formiato); también falta `[M+Cl]-`. El arreglo es de dos líneas, pero la biblioteca externa
  tiene solo 1.156 referencias en modo negativo de 198.581: efecto esperado ~0. El aviso del subagente sobre el
  scorer neuronal (formiato con código 0) probablemente es benigno si el entrenamiento usó la misma grafía.
- Ideas propuestas y nunca ejecutadas: confirmación R21-P2/R22; centro de masa por polaridad; presencia de masas con
  espectros predichos por los motores públicos; canal ISDB/CFM-ID; atlas ICEBERG sobre PubChem.
