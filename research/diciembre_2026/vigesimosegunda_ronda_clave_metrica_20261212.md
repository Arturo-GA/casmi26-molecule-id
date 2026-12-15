# CASMI 2026, ronda 22: la clave con la que nos evaluamos puede no ser la del scorer (12-dic-2026, ~09:20 UTC / 04:20 Perú)

Esta ronda sale de la ronda 21(b) y es la más incómoda de la noche, porque si tengo razón, **algunos "fallos" de nuestros paneles son en realidad aciertos**, y entonces los ΔMRR medidos de varias capas están sesgados.

**[dato]** = verificado por mí ejecutando RDKit, o leído en la fuente; **[inferencia]** = razonamiento propio.

**Actualización (10:10 UTC): repetí todo con RDKit 2026.03.3, la versión exacta que fija el scorer, y los resultados son idénticos.** El aviso de versión que estaba en los límites queda resuelto.

---

## 1. Lo que dice la métrica

**[dato]** `research/nist_update/COMPETITION.md`, de la página de la competencia: un candidato es correcto si "coincide la conectividad atómica: **ambas estructuras pasan por la canonicalización de tautómeros de RDKit (fijada en 2026.03.3) y se reducen al primer bloque del InChIKey** (InChIKey14)". No dice nada de quitar la estereoquímica.

**[dato]** `tools/metric_key.py` del proyecto implementa: SMILES → **quitar estereoquímica** → tautómero canónico → InChIKey14. O sea añade un paso que la descripción de la métrica no menciona.

**[dato]** En los notebooks públicos (gengsr, b416, wangpenghua) aparece `TautomerEnumerator` y `MolToInchiKey`, pero **`RemoveStereochemistry` no aparece ni una vez**. El snapshot de control (`casmi26-analog-retrieval-cpu.py`) no usa ninguno de los dos: solo `inchikey14`, que es el InChIKey14 **plano** que viene en `train.parquet`.

---

## 2. Lo que comprobé ejecutando RDKit

**[dato]** Ejecuté las tres variantes de la clave sobre 12 productos naturales escritos a mano (`clave_metrica_prueba.py`, en esta carpeta). Lo ejecuté con **RDKit 2026.09.3 y con 2026.03.3**, la versión que fija el scorer: **las dos dan exactamente las mismas claves**.

| Compuesto | InChIKey14 plano | Con tautómero canónico | ¿Cambia? |
|---|---|---|---|
| Taxifolina (dihidroquercetina) | CXQWRCVTCMQVQX | **BYVWXQRJRYELNP** | **sí** |
| Ácido ascórbico | CIWBSHSKHKDKBQ | **LPYXWGMUVRGUOY** | **sí** |
| Testosterona | AEMFNILZOJDQLW | AEMFNILZOJDQLW | no |
| Glucosa, naringenina, catequina, salicina, mentol, quercetina, curcumina, 2-acetilciclohexanona, kaempferol | — | iguales | no |

Y el paso extra de quitar la estereoquímica:

| Compuesto | Tautómero canónico con estereo | Quitando estereo antes | ¿Cambia? |
|---|---|---|---|
| Testosterona | AEMFNILZOJDQLW | **SQGZFRITSMYKRH** | **sí** |
| Los otros 11 | — | iguales | no |

### Las dos conclusiones

**[dato] 1. La canonicalización de tautómeros cambia el InChIKey14 de productos naturales reales.** En taxifolina, un dihidroflavonol muy común en plantas, la clave de la métrica **no es** su InChIKey14 plano. Para el scorer, ese dihidroflavonol y su tautómero son **el mismo candidato**.

**[dato] 2. Quitar la estereoquímica antes de canonicalizar puede cambiar el resultado**, aunque el primer bloque del InChIKey sea de por sí independiente del estereo: lo que cambia es **qué tautómero elige RDKit**, y eso sí altera la conectividad. En testosterona, nuestra `metric_key()` da una clave distinta de la que da el mismo cálculo sin quitar estereo.

**[inferencia]** Mi muestra de 12 está sesgada a propósito hacia compuestos tautomerizables, así que **no se puede leer "2 de 12" como una tasa**. Lo que sí queda establecido es que los tres cálculos **no son equivalentes**, y que el desacuerdo cae justo en familias que abundan en el test (flavonoides, lactonas, esteroides con cetona conjugada).

---

## 3. Por qué esto puede estar sesgando todas nuestras mediciones

**[inferencia]** Hay tres sitios donde la clave se usa, y los tres pueden estar usando claves distintas:

1. **La evaluación local.** Si los paneles comparan con el `inchikey14` plano que viene en `train.parquet`, entonces una candidata que es **otro tautómero** de la verdad se cuenta como fallo, cuando el scorer la contaría como acierto. Es decir, **nuestro MRR local estaría subestimado** y los ΔMRR de cada capa medidos con signo incierto, porque el error no es uniforme entre capas: el VT genera por edición de cadenas y es de esperar que produzca tautómeros con más frecuencia que una búsqueda en catálogo.
2. **La deduplicación de la lista final.** Si se deduplica con una clave más laxa que la del scorer, **dos tautómeros de la misma molécula ocupan dos de los 25 puestos** y el segundo está muerto (ronda 21).
3. **La deduplicación del pool.** 725.059 "identidades métricas" puede ser un recuento inflado si se hizo con la clave plana.

**[inferencia]** El caso que más me preocupa es el 1, porque afecta a decisiones ya tomadas. La ronda 15 dice que 4 fallos de Rypar "tienen la conectividad dentro del pool y de la ventana" y que el canal los excluye; vale la pena comprobar si alguno de esos 4 es en realidad un tautómero que el scorer habría aceptado.

---

## 4. Lo que hay que hacer, en orden

**C-5, prerequisito, minutos.** Fijar cuál es **exactamente** la función del scorer. La descripción de la competencia dice tautómero canónico + InChIKey14 y **no menciona quitar estereoquímica**; nuestra implementación sí lo hace. Si el hilo de Kaggle puede encontrar el código del scorer o una respuesta del anfitrión sobre esto, es la vía rápida. Si no se puede confirmar, **la lectura literal de la página gana**: canonicalizar sin quitar estereoquímica.

**C-6, minutos, con RDKit 2026.03.3** (ya no hace falta repetir mis ejemplos; sí hace falta medir la tasa sobre el pool real)**.** Sobre las estructuras del pool y las de los paneles, calcular las tres claves y reportar:
- en qué fracción la canonicalización de tautómeros cambia el InChIKey14;
- en qué fracción quitar el estereo antes cambia el resultado;
- cuántas identidades del pool colapsan entre sí bajo la clave correcta.

**C-7, horas.** Re-evaluar los paneles con la clave correcta y comparar los MRR y los ΔMRR de las capas ya medidas. **Si cambia algo, cambian conclusiones**, y hay que revisarlo antes de elegir los finales.

**C-8, barato y sin riesgo.** Deduplicar la lista final con la clave del scorer y rellenar los puestos liberados según las rondas 20 y 21. **Importante:** esto solo se puede hacer **después** de C-5. Si deduplicamos con una clave más estricta que la del scorer, tiramos una candidata que podría haber sido un acierto distinto, y eso sí puede perder.

---

## 5. Límites de esta ronda

- ~~Versión de RDKit~~: resuelto. Verificado con 2026.03.3, la versión fijada, con resultados idénticos a 2026.09.3.
- Los 12 compuestos los escribí a mano y los elegí tautomerizables. No son una muestra representativa y no dan una tasa.
- No he visto el código del scorer. Todo el apartado 3 es **inferencia** sobre la base de la descripción pública de la métrica y de qué funciones aparecen y no aparecen en los notebooks.

Lo que **no** es inferencia: los tres cálculos dan claves distintas para productos naturales corrientes, y hoy en el proyecto hay al menos dos de ellos en uso a la vez.
