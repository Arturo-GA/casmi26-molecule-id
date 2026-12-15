# CASMI 2026, ronda 21: slots muertos en la lista de 25, y dos vías que cierro con evidencia (12-dic-2026, ~08:40 UTC / 03:40 Perú)

Continúa la ronda 20. Si la idea era "llenar huecos vacíos no puede perder", esta ronda pregunta cuántos de los 25 puestos están **ocupados por algo que no puede acertar nunca**, porque esos puestos son huecos disfrazados y liberarlos tiene el mismo riesgo cero.

**[dato]** = leído en la fuente; **[inferencia]** = razonamiento propio.

---

## 1. Tres formas de tener un puesto muerto

### a) El candidato de relleno de emergencia es etanol

**[dato]** En el notebook público de gengsr: `FALLBACK='CCO'`, y en el armado de la lista final, `if not final: final = [c['FALLBACK']]`.

**[inferencia]** Si una molécula llega al final sin ningún candidato, se envía **una sola candidata, etanol**, y 24 puestos quedan sin usar. Etanol no va a ser la respuesta de un producto natural de 348 Da. Cada molécula en esa situación es un cero garantizado con 24 billetes sin cobrar.

**Medición (minutos):** ¿cuántas moléculas caen en el `FALLBACK` en los replays y en la última corrida completa? Si son más de cero, llenar esas listas con cualquier cosa de la ventana de masa es ganancia esperada positiva y riesgo exactamente cero.

### b) Duplicados bajo la clave de la métrica

**[dato]** La métrica compara por **InChIKey14 después de quitar estereoquímica y canonicalizar el tautómero** con RDKit 2026.03.3; el proyecto ya tiene esa clave implementada en `tools/metric_key.py` (`metric_key()`), y distingue explícitamente `plain_key` (sin canonicalizar tautómeros) de `metric_key`.

**[inferencia]** Aquí hay un riesgo concreto: si la deduplicación de la lista final se hace con `plain_key` o con el InChIKey14 sin canonicalizar tautómeros, **dos candidatas distintas que el scorer considera la misma molécula ocupan dos puestos**. Para el puntaje son el mismo candidato, así que el segundo es un puesto muerto. Y los productos naturales están llenos de pares tautómeros (flavonoides ceto-enol, iminas y enaminas, lactonas y ácidos hidroxi): no es un caso raro.

**Medición (minutos):** para cada lista de 25, contar claves `metric_key` distintas. La diferencia entre 25 y ese número son los puestos muertos por duplicación. Cuidado: hay que calcularlo con la **misma** función que el scorer, que es la que ya está en `tools/metric_key.py`.

### c) SMILES que el scorer no puede leer

**[inferencia]** `metric_key()` devuelve `None` cuando RDKit no puede leer o canonicalizar el SMILES. Una candidata así no puede acertar jamás, haga lo que haga. Vienen sobre todo del generador VT, que construye SMILES por edición de cadenas y puede producir valencias imposibles o estereoquímica contradictoria.

**Medición (minutos):** pasar las 25 candidatas de cada lista por `metric_key()` y contar los `None`. Es el mismo recorrido de la medición (b), así que las tres se hacen en una sola pasada.

---

## 2. Qué hacer con los puestos liberados

Los tres casos dan puestos cuya liberación **no puede bajar el MRR**, porque lo que se quita no podía acertar. Se rellenan con la lista de prioridad de la ronda 20 (reserva de Engine 2, canal PubChem, bloque VT fuera del corte de 8, primeros de ISDB/FRNet/GLACIER, HSQC-Atlas si P-1 da algo, y la ventana de masa por popularidad como último recurso), deduplicando con `metric_key`.

**[inferencia]** Y una consecuencia de diseño que vale más que el relleno en sí: **la deduplicación de la lista final debería hacerse siempre con `metric_key`, no con una clave aproximada**. Si hoy se hace con otra clave, corregirlo es un cambio de una línea que libera puestos en todas las listas a la vez, sin tocar el orden de nada. Es la clase de corrección que no necesita ningún panel para justificarse: es alinear nuestra deduplicación con la del scorer.

---

## 3. Dos vías que cierro con evidencia propia del proyecto

Para que nadie las vuelva a abrir en los dos días que quedan.

### La ventana de masa de 10 ppm no es el cuello de botella

**[dato]** `experiments/b0_e16_mass_window/RESULTS.txt` (6-oct, 63 s de CPU) midió el recall de la ventana de candidatos con la consulta definida como la mediana de la masa neutra por estructura:
- enveda-180 (179.693 estructuras): 0,9997 a 5 ppm y **1,0000 a partir de 7 ppm**.
- enveda-np-examples (251, el instrumento y el pipeline del test): 0,976 a 5 ppm, 0,992 a 7-8,5 ppm y **1,0000 a 10 ppm**.
- Costo: mediana de 57 candidatas a 10 ppm, 77 a 20 ppm, 105 a 30 ppm.

**[inferencia]** La ventana de 10 ppm del notebook público (`PPM_WIN = 10.0`, con caída a 30 ppm solo si la ventana sale vacía) **ya es la mínima sin pérdida en el instrumento del test**. Ensancharla solo añade dilución. Único matiz honesto: con 251 consultas, un recall de 1,000 deja un techo de error de ~1,2 %, que sobre 400 moléculas serían hasta ~5; pero no hay evidencia de que falten, y las que faltan en las librerías públicas faltan por mala anotación del aducto, no por la ventana (riken falla el 26,3 % de sus precursores, y ensanchar no lo arregla).

### El sesgo de masa del instrumento está medido y sin usar, pero es un cambio de cabeza

**[dato]** El mismo experimento midió que el instrumento del test tiene un **sesgo sistemático: +1,90 ppm en positivo y +0,63 ppm en negativo** (enveda-180), confirmado en np-examples (+1,89 y +0,45), con IQR de 1,3-1,6 ppm. Las librerías públicas están centradas en 0. El informe lo dejó anotado como "idea barata para un ranker: el error de masa corregido como feature", y nunca se probó.

**[inferencia]** Es real y es gratis, pero **reordena**, así que por la tabla de la ronda 19 su signo en el privado es casi una moneda al aire y no tiene sitio en el envío seguro. Si alguien quiere usarlo, es material para el envío de techo, y solo si hay tiempo de medirlo con el líder protegido. **Mi recomendación es dejarlo.** Lo dejo escrito porque es el tipo de detalle que aparenta ser una mejora obvia y no lo es con dos días y un solo envío seguro en juego.

---

## 4. Para el hilo de experimentos

| Id | Qué | Costo | Criterio |
|---|---|---|---|
| **C-3** | Una sola pasada sobre las listas de 25 de los replays, contando por lista: moléculas en `FALLBACK` ('CCO'), claves `metric_key` distintas (duplicados) y `metric_key` nulas (SMILES ilegibles). Informar los tres números | minutos | — |
| **C-4** | Si C-3 encuentra puestos muertos: deduplicar la lista final con `metric_key` y rellenar los puestos liberados con la prioridad de la ronda 20 | 1 h, CPU | ΔMRR ≥ 0 por construcción; contar rescates |
| — | Ventana de masa: **cerrada**, 10 ppm ya es óptima (E16) | — | — |
| — | Corrección del sesgo de +1,9 / +0,5 ppm: existe y está sin usar, pero reordena. **No lo recomiendo** para el envío seguro | — | — |
