# CASMI 2026, ronda 23: una candidata con contraión nunca puede acertar (12-dic-2026, ~09:50 UTC / 04:50 Perú)

Continúa la ronda 22. Esta vez no hay ambigüedad de interpretación: lo comprobé ejecutando RDKit y el resultado es inequívoco.

**[dato]** = verificado por mí ejecutando RDKit **2026.09.3 y 2026.03.3** (la versión que fija el scorer); las dos dan claves idénticas. **[inferencia]** = razonamiento propio.

---

## 1. Lo comprobado

Clave de la métrica (tautómero canónico → primer bloque del InChIKey), tal cual y después de quedarse con el fragmento mayor:

| Estructura | Clave tal cual | Quedándose con el fragmento mayor |
|---|---|---|
| Ácido benzoico | WPYMKLBDIGXBTP | WPYMKLBDIGXBTP |
| **Benzoato de sodio** | **WXMKPNITSTVMEF** | WPYMKLBDIGXBTP |
| Quinina (base) | LOUPRKONTZGTKE | LOUPRKONTZGTKE |
| **Quinina clorhidrato** | **LBSFSRMTJJPTCW** | LOUPRKONTZGTKE |
| Berberina (catión) | YBHILYKTIRIUTE | YBHILYKTIRIUTE |
| **Berberina cloruro** | **VKJGBAJNNALVAV** | YBHILYKTIRIUTE |

**[dato] Conclusión 1: una candidata escrita como sal tiene una clave distinta de la del compuesto padre.** Si la verdad del test es la forma padre (lo esperable, porque la columna de la etiqueta se llama `normalized_smiles`), entonces **una candidata con contraión es un fallo garantizado**, aunque sea exactamente la molécula correcta. Quedarse con el fragmento mayor lo arregla en los tres casos.

**[dato] Conclusión 2, y es un alivio: la carga por sí sola no cambia la clave.**

| Estructura | Clave |
|---|---|
| Ácido benzoico | WPYMKLBDIGXBTP |
| Benzoato (anión, sin contraión) | WPYMKLBDIGXBTP |
| Glicina neutra | DHMQDGOQFOQNFH |
| Glicina zwitterión | DHMQDGOQFOQNFH |

**[inferencia]** O sea que **no hace falta neutralizar nada**: el primer bloque del InChIKey ya es independiente de la protonación. Lo único que importa es el número de componentes. Eso simplifica el arreglo a una sola operación y descarta de paso una idea que parecía necesaria (estandarizar cargas) y no lo es.

---

## 2. Dos consecuencias, y la segunda es más grave que la primera

### a) Puestos muertos (como las rondas 20 y 21)

**[inferencia]** Cada candidata con contraión que esté entre los 25 es un puesto que no puede acertar. Se arregla quedándose con el fragmento mayor antes de escribir el envío. Riesgo: cero, porque la alternativa es un fallo seguro.

### b) Identidades del pool que no pueden ganar aunque las ordenemos primeras

**[inferencia]** Esta es la que importa. Si en el pool una molécula está **solo** en forma de sal, entonces:
- su clave en nuestro índice es la de la sal;
- el canal de recuperación puede encontrarla, el ranker puede ponerla primera, y **el scorer la cuenta como fallo**;
- y si además la usamos para deduplicar o para evaluar, la forma padre, si aparece por otro canal, se considera una molécula distinta.

**[dato]** COCONUT 2.0 dice explícitamente que descarta las entradas de varios componentes, así que esa parte del pool está limpia. **[inferencia]** Pero PubChemLite y ChEBI/LMSD **no** aplican ese filtro: las bases de química general están llenas de clorhidratos, sodios y hidratos. Nuestro pool incluye las dos.

**[inferencia]** Y hay un caso peor, que es el que convierte esto de "desperdicio" en "cobertura perdida": si una molécula del test está en PubChemLite **únicamente** como sal, hoy es inalcanzable para nosotros aunque esté en el catálogo. Normalizando el pool, pasa a ser alcanzable. Eso es exactamente lo que la ronda 15 llamó el margen grande: candidatas correctas que hoy no pueden entrar.

---

## 3. Qué medir y arreglar

**C-9, minutos.** Contar en el pool (COCONUT ∪ PubChemLite ∪ ChEBI/LMSD ∪ train) cuántas entradas tienen más de un componente, es decir cuántos SMILES contienen un punto con un segundo fragmento real. Reportar el número.

**C-10, minutos.** Para esas entradas, calcular la clave del fragmento mayor y contar **cuántas producen una clave que no existe ya en el pool**. Esas son **identidades recuperadas**: moléculas que hoy no podemos acertar y que pasarían a poder acertarse. Es el número que decide si esto vale algo.

**C-11, barato y sin riesgo.** Antes de escribir `submission.csv`, pasar cada candidata por "quedarse con el fragmento mayor". Y añadir a la validación previa al envío una comprobación nueva: **ninguna candidata del CSV debe contener un punto con dos componentes**. Hoy la validación comprueba columnas, nulos, ids repetidos y el máximo de 25; esta comprobación no está y es del mismo tipo.

**Lo que NO hay que hacer:** neutralizar cargas ni quitar zwitteriones. Está comprobado que no cambia la clave, así que solo añade un paso que puede introducir errores.

---

## 4. Límites

- No he visto el pool, así que no sé si contiene entradas de varios componentes ni cuántas. Todo el apartado 2(b) es **inferencia** sobre la base de qué filtros aplica cada fuente. C-9 la confirma o la descarta en minutos.
- Supongo que la verdad del test está en forma padre, de una sola pieza. Es lo esperable y es consistente con que el anfitrión descartara precursores inconsistentes, pero **no lo he verificado**. Se puede comprobar en `train.parquet`: cuántos `normalized_smiles` tienen más de un componente. Si fueran muchos, mi conclusión se invierte y habría que mirarlo con cuidado.
- El fragmento mayor es la regla correcta para sales e hidratos; en una mezcla de dos compuestos orgánicos de tamaño parecido elegiría arbitrariamente, pero esas entradas son ambiguas de todos modos.
