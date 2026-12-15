# CASMI 2026, ronda 26: con el código oficial del scorer a la vista (12-dic-2026, ~13:20 UTC / 08:20 Perú)

El hilo de Kaggle encontró el código oficial de la métrica (`kaggle.com/code/metric/casmi-mean-reciprocal-rank`, versión 14, enlazado desde Overview > Evaluation). Eso convierte en **dato** lo que en las rondas 22 a 24 era inferencia, y obliga a recolocar tres cosas. Esta ronda cierra el asunto.

**[dato]** = leído en el código del scorer (vía el hilo de Kaggle), o verificado por mí ejecutando RDKit 2026.03.3; **[inferencia]** = razonamiento propio.

---

## 1. Lo que hace el scorer, en orden

**[dato]** Función `canonicalize_smiles_to_ik14`:
1. `MolFromSmiles`. Si falla, devuelve `None` y no cuenta como acierto.
2. **`Chem.RemoveStereochemistry(mol)`**, y va **antes** de los tautómeros. El docstring dice que es exactamente por el caso de las enonas de esteroide, y el notebook trae un test de regresión con un par de SMILES que antes daban claves distintas y ahora casan.
3. `rdMolStandardize.TautomerEnumerator().Canonicalize(mol)` con parámetros por defecto.
4. `MolToInchiKey(...)[:14]`.

**[dato]** Además: RDKit fijado en 2026.03.3 (si difiere, solo avisa); **no hay desalado ni neutralización**; antes aplica un filtro por composición de átomos pesados que ignora el hidrógeno y la carga; y la solución puede traer **varias SMILES aceptadas por molécula**, separadas por coma, midiéndose el acierto contra ese conjunto.

### Las tres consecuencias

**[dato] 1. `tools/metric_key.py` es correcto.** Quitar la estereoquímica y después canonicalizar tautómeros es exactamente el orden del scorer. Mi sospecha de la ronda 22 de que ese paso sobraba era **equivocada**, y lo retiro.

**[dato] 2. El InChIKey14 plano no es la clave del scorer.** El snapshot de control (`casmi26-analog-retrieval-cpu.py`) compara con el `inchikey14` plano de `train.parquet`. Para las familias afectadas, ese no es el veredicto del scorer.

**[dato] 3. La ronda 23 queda confirmada por el propio código:** como no hay desalado y el filtro de composición cuenta átomos pesados, **un candidato con contraión falla siempre**, mientras que los protómeros y los zwitteriones sí pueden casar. Era justo lo que había medido.

---

## 2. Dato nuevo mío: los Δ⁴-3-cetoesteroides se mis-clavan

Ejecuté el orden exacto del scorer sobre ocho esteroides y análogos:

| Molécula | InChIKey14 plano | Clave del scorer | ¿Difiere? |
|---|---|---|---|
| **Testosterona** | AEMFNILZOJDQLW | SQGZFRITSMYKRH | **sí** |
| **Progesterona** | RJKFOVLPORLFTN | MNRHZPCIEGLWGK | **sí** |
| **Androstenodiona** | AEMFNILZOJDQLW | SQGZFRITSMYKRH | **sí** |
| Núcleo de witanólido con enona | IUJRXAVMWQSFKW | igual | no |
| Tipo withaferina A (dienona) | ANDVZSWFFFBLKD | igual | no |
| Diosgenina, estrona, un corticoide | — | iguales | no |

**[dato]** 3 de 8. La divergencia se concentra en la **enona Δ⁴-3 del anillo A**, que es el motivo que el propio docstring del scorer menciona.

**[inferencia]** Esto rectifica mi rectificación de la ronda 24: no es solo taxifolina y el ácido ascórbico. Hay al menos una familia de esqueletos esteroidales completa afectada. Eso importa en este test porque Enveda patenta series de witanólidos, que son esteroide-lactonas; mis dos witanólidos escritos a mano **no** divergieron, así que no puedo decir que la familia entera esté afectada, pero sí que el motivo que la causa es vecino de la química que el anfitrión trabaja.

---

## 3. La distinción que hay que tener clara, porque cambia qué urge

Hay dos problemas distintos y solo uno hace perder puntos directamente.

**a) Las sales hacen perder puntos de verdad.** El SMILES que enviamos **es** otra cosa: tiene un componente de más. Ninguna canonicalización lo arregla, y el filtro de composición de átomos pesados lo rechaza. **Fallo seguro.** Confirmado por el código.

**b) Mis-clavar con el InChIKey14 plano NO hace perder puntos directamente.** El scorer canonicaliza **nuestro** SMILES igual que el de la verdad, así que si enviamos la testosterona escrita de cualquier forma, las dos acaban en SQGZFRITSMYKRH y casan. Lo que se rompe es otra cosa, y son dos efectos reales pero indirectos:
- **La evaluación local miente** donde se use la clave plana: un candidato que es otro tautómero de la verdad se cuenta como fallo, cuando el scorer lo contaría como acierto. Afecta más al VT, que construye estructuras editando cadenas.
- **Se desperdician puestos**: dos candidatos que el scorer considera el mismo compuesto ocupan dos de los 25 si la deduplicación usa la clave plana.

**[inferencia]** Dicho de otra forma: lo de las sales hay que arreglarlo **en el envío**; lo de la clave hay que arreglarlo **en la evaluación y en la deduplicación**. No compiten entre sí y los dos son baratos.

---

## 4. Prioridades, actualizadas por última vez

| Id | Estado tras ver el código |
|---|---|
| **C-9 a C-11 (sales)** | **Sube a lo primero.** Confirmado por el código del scorer: fallo seguro. Hay que medir cuántas entradas del pool tienen más de un componente y cuántas identidades se recuperan al quedarse con el fragmento mayor, y aplicar el fragmento mayor antes de escribir el CSV |
| **C-5 (fijar la función)** | **Hecho.** El código es el de arriba. No hay nada más que decidir |
| **C-6 (tasa de desacuerdo en el pool)** | Se mantiene, minutos. Ahora se sabe contra qué comparar |
| **C-7 (re-evaluar paneles)** | **Vuelve a subir un poco** respecto de la ronda 24, pero acotado: **solo donde la evaluación use el `inchikey14` plano**. Primero hay que mirar qué clave usa cada panel; si ya usan `metric_key`, no hay nada que rehacer |
| **C-8 (deduplicar con la clave del scorer)** | Desbloqueado y sin riesgo, porque ya se conoce la clave exacta |
| Neutralizar cargas | **Confirmado innecesario** por el código: protómeros y zwitteriones casan |

**[inferencia] Y una nota sobre el envío que no habíamos visto:** la solución admite varias SMILES aceptadas por molécula. Eso es del lado del anfitrión, no nuestro, y nos favorece: amplía lo que cuenta como acierto. No hay nada que hacer con ello, pero conviene saber que el criterio es algo más laxo de lo que suponíamos.

## Límites

- El código del scorer no lo leí yo: viene del hilo de Kaggle, que lo cita con URL y versión. Lo que sí verifiqué yo son las claves de la tabla de la sección 2, ejecutando el orden que ese hilo describe con RDKit 2026.03.3.
- Mis ocho esteroides están escritos a mano y elegidos por familia. 3 de 8 no es una tasa poblacional.
