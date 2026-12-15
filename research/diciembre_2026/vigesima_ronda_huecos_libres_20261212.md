# CASMI 2026, ronda 20: puede que tengamos huecos libres en la lista de 25, y eso es ganancia sin riesgo (12-dic-2026, ~08:00 UTC / 03:00 Perú)

La ronda 19 mostró que lo más rentable que queda es subir la probabilidad de que la diferencia en el privado sea positiva, y que la única forma es acumular fuentes independientes de rescate de cola **sin pérdidas**. Esta ronda encuentra el caso extremo de "sin pérdidas": insertar donde **no hay nada que desplazar**.

**[dato]** = leído en la fuente; **[inferencia]** = razonamiento propio.

---

## 1. El hallazgo

**[dato]** La competencia permite hasta 25 candidatos y **no penaliza un candidato equivocado más allá del lugar que ocupa**; `research/nist_update/COMPETITION.md` lo resume como "hay que usar siempre los 25".

**[dato]** En el notebook público de gengsr (`research/top_solutions/gengsr/source.txt`) hay una función `fill()` con este comentario literal: *"FILL_25: append engine-2, PubChem and deeper base candidates (metric-key dedup) until 25"*, y su configuración la trae **apagada**: `FILL_25=False, # top up lists shorter than 25 from the other channels`.

**[inferencia]** O sea que en esa familia de notebooks **existen listas con menos de 25 candidatos y se envían cortas**. Nuestra base de 0,532 viene de ese linaje. Si también envía listas cortas, cada hueco vacío es una inserción con **Δ ≥ 0 demostrable aritméticamente**: añadir un candidato al final de una lista de longitud L < 25 no mueve de posición a ninguno de los L anteriores, así que el rango de la respuesta correcta, si ya estaba, no cambia; y si la respuesta no estaba y el candidato nuevo acierta, el MRR sube. **No existe el caso en que baje.**

Esto es más fuerte que la "inserción en la cola" de la ronda 19, que sí desplaza lo que está en 23-25 y por eso arrastra el riesgo de 4 de 294 listas. Aquí el riesgo es exactamente cero.

---

## 2. Qué hay que medir, y es inmediato

Sobre los replays que ya existen del 0,532 (los 294, los 357 de EXP93, CIeaD, Rypar):

1. **¿Cuántas listas tienen menos de 25 candidatos, y cuántos huecos libres hay en total?** Si la respuesta es cero, esta ronda se cierra aquí y hay que volver a la inserción con desplazamiento de la ronda 19.
2. Si hay huecos: **¿se distribuyen al azar o se concentran?** Mi expectativa **[inferencia]** es que se concentren en las consultas con pocas candidatas en la ventana de masa, es decir masas altas, fórmulas raras y aductos poco comunes. Si es así, son justo las consultas difíciles, y los huecos valen más de lo que su número sugiere.
3. **Llenarlos con tantas fuentes independientes como haya**, en este orden de prioridad (de mayor a menor evidencia propia):
   1. el mejor candidato de Engine 2 que quedó fuera del ranking final (la "reserva de fusión" ya medida);
   2. el mejor del canal PubChem/PubChemLite que quedó fuera;
   3. el mejor del bloque VT que quedó fuera del corte de 8 (la ronda 15 midió que dos rescates de Rypar se pierden justo ahí);
   4. el primero de ISDB, FRNet y GLACIER que no esté ya en la lista;
   5. candidatas nuevas de HSQC-Atlas, si P-1 (ronda 16) encuentra alguna en ventana;
   6. como último recurso, las de la ventana de masa ordenadas por el prior de popularidad.
   Con deduplicación por clave métrica (InChIKey14), para no gastar un hueco en un duplicado. Un duplicado no hace daño, solo desperdicia el billete.
4. **Informar rescates y Δ por fuente**, no en bloque, para saber cuáles aportan y para poder apilarlas en el envío seguro.

---

## 3. Por qué puede valer la pena aunque parezca poca cosa

**[inferencia]** Con la aritmética de la ronda 19: si llenar los huecos produce **2 rescates por 294** consultas, la probabilidad de que la diferencia en el privado sea positiva pasa de 0,85 a 0,98 cuando se suma a lo que ya hay. Y la ganancia media es del orden de +0,0003, que es exactamente lo que necesitamos: no hace falta más para superar al bloque de 1.207 copias, porque las copias puntúan **idéntico** a la base.

**[inferencia]** Hay un argumento adicional de por qué esto puede estar sin explotar: el autor del notebook público escribió la función y la dejó apagada. Si la midió en el tablero público y no vio nada, eso no prueba que no sirva: con ~125 moléculas en el público, un efecto de +0,0003 es **indistinguible de cero por construcción**. Es decir, el tablero público **no puede** detectar esta mejora, y por eso es razonable que nadie la haya adoptado. Nosotros no la estamos eligiendo por el tablero sino por el argumento aritmético de que no puede perder.

**Objeción honesta y seria:** si el autor la apagó porque al activarla **también reordena** (el nombre dice "append", pero hay que leer el código antes de creerlo), entonces deja de ser una inserción pura y vuelve el riesgo. **Antes de usarla hay que verificar en el código que solo añade al final y no toca las posiciones anteriores.** Si toca, hay que reimplementarla como un apéndice puro.

Segunda objeción: puede que todas las listas estén llenas, y entonces esto no existe. Es la primera medición de la lista, y cuesta minutos.

---

## 4. Para el hilo de experimentos

| Id | Qué | Costo | Criterio |
|---|---|---|---|
| **C-1** | Contar listas con menos de 25 candidatos y huecos libres totales en los replays del 0,532. Si son cero, cerrar | minutos | — |
| **C-2** | Si hay huecos: apéndice puro, sin reordenar, con las seis fuentes de la sección 2 en ese orden y deduplicación por InChIKey14. Informar rescates y Δ **por fuente** | 1-2 h, CPU | ΔMRR ≥ 0 en todos los paneles por construcción; contar rescates. Verificar en el código que no reordena |

Esto no compite con R-1 (ronda 15), T-3 (ronda 18) ni T-1 (ronda 17): es la pieza que va directo al envío seguro, que según la ronda 19 es el que carga con casi toda la probabilidad de medalla.
