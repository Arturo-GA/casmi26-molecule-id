# CASMI 2026, ronda 19: ¿faltan reglas de edición, o faltan padres? (12-dic-2026, ~13:30 UTC)

La ronda 18 mostró que la mitad de los fallos del panel Rypar tiene un hermano correcto dentro del mismo test. Queda la pregunta complementaria: cuando ese hermano existe, ¿las reglas que el stack ya tiene alcanzan para llegar desde él hasta la verdad, o hacen falta reglas nuevas?

Esta ronda la contesta con una medición, no con lectura.

## 1. Qué reglas tiene hoy el stack (dato, leído en `analog_gen.py`)

Veinte ediciones de adición y dieciocho de remoción: OH, metilo en O, N, carbono aromático y alifático, OMe, hexosa, pentosa, desoxihexosa, ácido glucurónico, C-hexósido, acetilo, malonilo, cumaroilo, cafeoilo, feruloilo, galoilo, prenilo, O-prenilo y sulfato. Más cuatro ediciones de enlace, ±H2 y ±H2O, la inserción o quita de un CH2 en una cadena, y la reducción u oxidación de un carbonilo que ya existe (`±H2(CO)`, de C=O a CH–OH). Además un conjunto `MOVABLE` que **mueve** un grupo a otro sitio, generando isómeros de posición de la misma masa.

Es un conjunto más rico de lo que yo suponía en la ronda 13, cuando escribí que eran "unas 25 ediciones escritas a mano". Lo corrijo: son 38 ediciones más los movimientos de posición.

## 2. Medición: reglas actuales contra reglas ampliadas (dato)

Script `/tmp/r18/sib2.py`. Para cada uno de los 22 fallos finales de Rypar busco un hermano del mismo panel con MCS ≥ 0,85 y diferencia de masa que coincida, con 0,01 Da, con una combinación de hasta dos pasos, primero usando **solo las masas de edición del propio stack** y después añadiendo cuatro que no tiene: CO (27,9949), geranilo (136,1252), prenilo oxidado C5H8O (84,0575) y C5H6 (66,0470).

| Conjunto de reglas | Fallos con hermano | Fallos con hermano **en puesto 1** |
|---|---:|---:|
| las del stack | 21 / 22 | **8 / 22** |
| las del stack más CO, geranilo, C5H8O y C5H6 | 21 / 22 | **10 / 22** |

Los dos únicos casos que gana el conjunto ampliado:
- *tomentodiplacona P*, desde dihidrotricina, por −CH2 y geranilo.
- *paulownione H*, desde dihidrotricina, por dos preniloxidados C5H8O.

(En la ronda 18 reporté 11 con una lista de deltas más laxa que incluía una entrada espuria de 1,98 Da. La cifra buena, con el mismo código y el mismo criterio de MCS, es la de esta tabla.)

## 3. Conclusión, y va en contra de añadir química

**Las reglas no son el cuello de botella.** Con las que el stack ya tiene, ocho de los 22 fallos son alcanzables desde un ancla que el pipeline ya pone en el primer puesto. Añadir cuatro familias nuevas de reglas suma dos casos más, y cada regla nueva multiplica los productos generados, que es exactamente lo que satura el corte de 8 del bloque.

**El cuello de botella es de dónde salen los padres.** Ocho de 22 contra cero que se aprovechan hoy, porque los padres se buscan en la biblioteca de train y no en el propio test.

**Inferencia operativa:** U-1 de la ronda 18 vale ocho casos con cero química nueva. Ampliar el conjunto de reglas vale dos casos y encarece todo lo demás. Si hay que elegir una sola cosa a dos días del cierre, es U-1.

## 4. Un punto de cumplimiento que ahora se puede verificar

Con el código oficial del scorer ya identificado por el otro hilo (quita la estereoquímica, canonicaliza el tautómero con RDKit 2026.03.3, toma el InChIKey14 y **no desala**), dos consecuencias para cualquier generador de derivados:

- Un producto que solo difiere de otra candidata en el tautómero **es un duplicado** y gasta un puesto. La deduplicación tiene que hacerse después de canonicalizar el tautómero con la misma versión de RDKit, no sobre el SMILES canónico a secas.
- Como el scorer no desala, un producto con dos componentes nunca puede acertar. `analog_gen._finish` ya descarta los SMILES con punto, así que en ese punto el stack está bien. Vale dejarlo escrito para que nadie lo "arregle".

**Propuesta de verificación barata, V-1:** contar cuántos de los 25 puestos de un envío reciente colapsan al mismo InChIKey14 tras la canonicalización del tautómero oficial. Si colapsan varios, hay puestos regalados y recuperarlos no cuesta ningún modelo nuevo. Es una comprobación de minutos sobre un CSV ya descargado.

## 5. Lo que no recomiendo

- No añadir reglas de biotransformación nuevas antes del cierre: dos casos de 22 en el panel más favorable, a cambio de más productos y más dilución.
- No tocar el conjunto `MOVABLE`, que es el que fabrica los isómeros de posición. Según la ronda 14, no tenemos ninguna señal validada para ordenarlos, así que ampliarlo solo mete ruido.
