# Ronda 137 — El vaivén de cabezas, rehecho contra el final verdadero

**13-dic-2026.** Repetición de la ronda 129, que usaba `submission_reference.csv`
como final y por tanto quedó invalidada en la ronda 133. Esta versión usa
`replay_ranked.csv`, el archivo cuyo sha256 coincide con el `final_sha` de
`replay_audit.json` en los tres paneles.

## 1. Qué se midió

Las 19 instantáneas por panel del linaje de A (294 consultas con verdad:
ciead 200, myco 51, rypar 43). Para cada consulta, la clave InChIKey14
tautómero-canónica de la **cabeza** (candidata del puesto 1) en cada etapa.

## 2. Cambios de cabeza por transición (ciead / myco / rypar)

| Transición | Cambios |
|---|---|
| before_mass_lead → pre_n1c | 5 / 3 / 3 |
| pre_n1c → pre_n1c_dl1 | 3 / 1 / 0 |
| pre_n1c_dl1 → pre_dualsync | 0 / 0 / 0 |
| pre_dualsync → pre_apex_extlib | 0 / 0 / 0 |
| pre_apex_extlib → pre_p5tail | 8 / 0 / 0 |
| pre_p5tail → pre_fr325 | 0 / 0 / 0 |
| pre_fr325 → pre_aprior | 0 / 0 / 0 |
| pre_aprior → pre_uniq (solo rypar) | – / – / 0 |
| pre_uniq → pre_npx (solo rypar) | – / – / 5 |
| pre_aprior → pre_npx | 0 / 0 / – |
| pre_npx → pre_npf | 0 / 0 / 0 |
| pre_npf → pre_e180x | 0 / 0 / 0 |
| pre_e180x → before_vt | 0 / 0 / 0 |
| before_vt → before_agree | 9 / 0 / 3 |
| before_agree → pre_overlay | 0 / 0 / 2 |
| pre_overlay → pre_e160 | 0 / 0 / 0 |
| **pre_e160 → pre_strat** | **21 / 5 / 6** |
| pre_strat → pre_c2probe | 6 / – / 0 |
| pre_c2probe → **replay_ranked** | **3 / – / 2** |
| pre_strat → replay_ranked (myco) | – / 5 / – |

El 21 de ciead en STRAT sigue cuadrando con `fc_r1_moved = 21` del recibo,
igual que en la versión errónea: esa parte nunca dependió del archivo final.

**Lo que cambia respecto de la ronda 129:** la última transición pasa de
**28** cambios de cabeza a **3 + 2 = 5**. Los 28 eran diferencias contra otra
submission, no contra el final. Esto concuerda de forma independiente con lo
que ustedes midieron: de `pre_c2probe` al final, 0 expulsadas y 3 ganadas.

## 3. Clasificación de las 294 consultas

| Clase | n |
|---|---|
| Cabeza nunca se movió, correcta | 75 |
| Cabeza nunca se movió, equivocada | 153 |
| Se movió y **GANÓ** (acaba correcta, no empezaba) | **8** |
| Se movió y **PERDIÓ** (empezaba correcta, acaba mal) | **6** |
| Salió y volvió (correcta en ambos extremos) | 0 |
| La verdad fue cabeza en una etapa intermedia y se cayó | 4 |
| Se movió, nunca fue correcta | 48 |
| **Total que se movió alguna vez** | **66** |
| De esas, acaban en la misma cabeza con que empezaron | 16 |

## 4. Control aritmético

Top1 de inicio a fin: ciead 62 → 64, myco 11 → 11, rypar 8 → 8.
Total **81 → 83 = +2**. La clasificación da 8 − 6 = **+2**. Cuadra exacto.
Esto es una comprobación independiente de que la cadena de etapas está
bien leída y de que `replay_ranked.csv` es efectivamente el final.

## 5. Lectura

- **Dato.** Todo el stack, 18 transiciones, mueve **66 cabezas** para obtener
  **+2 netas**. Razón de meneo a ganancia: 33 a 1.
- **Dato.** 16 de las 66 terminan donde empezaron: trabajo que se anula solo.
- **Dato.** 153 de 294 (52 %) tienen la cabeza equivocada y **nunca se tocó**.
  Ahí no hay nada que una capa de reordenamiento esté intentando.
- **Dato.** Solo 4 casos tuvieron la verdad como cabeza en una etapa intermedia
  y la perdieron. En la versión errónea eran 11; es menos daño del que creí.
- **Inferencia.** La ganancia de A en MRR (+0,0075 ponderado, ronda 130) **no
  viene de la cabeza**: viene de mover verdades dentro de los puestos 2 a 25.
  Con +2 cabezas sobre 294, la contribución del puesto 1 al delta total es
  ~0,0068 como máximo, y el resto del delta positivo está en la cola.
- **Inferencia.** Esto refuerza la conclusión de la ronda 136: el camino de
  reordenar está cerrado en la cabeza por mecánica (KEEP1 + rigidez del prior
  de rango), y lo poco que el stack gana lo gana donde el prior es blando.

## 6. Qué queda retractado de la ronda 129

- Los **28** cambios de cabeza de la última transición: falsos.
- "Movió y ganó 1, movió y perdió 1": los números verdaderos son **8 y 6**.
- "Reversiones ciead 35 de 40, myco 9 de 10, rypar 18 de 18": el conteo
  correcto global es **16 de 66**.
- "11 casos en que la verdad fue cabeza y se cayó": son **4**.

El sentido general de la ronda 129 —que hay mucho meneo de cabeza para muy
poca ganancia neta— **sobrevive y se refuerza**: la razón es peor de lo que
dije (33 a 1), no mejor.
