# Ronda 73 — Si el fallo es recuperación, el único camino es un catálogo mayor (y su aritmética)

Fecha: 2026-12-12. **Dato** = verificado; **inferencia** = mía.

## Lo que A64 cerró, y lo que deja en pie

**Dato (hilo de experimentos, hoy).** A64 queda **cerrada con control**: de las verdades
limpias medibles fuera del top-25, **42 de 42 cuadran en masa y aducto dentro de 20 ppm**, y los
desplazamientos falsos dieron **cero**. Mi hipótesis de fragmento en fuente era falsa.
**Conclusión suya, que acepto:** el fallo es de **recuperación de candidatas**, no de hipótesis
de aducto.

**Dato nuevo del mismo mensaje.** De las **82** verdades limpias fuera del top-25, **40 no están
en ninguna lista ni tienen SMILES en ninguna parte de la PC**. Son la clase 3 del panel: ~40 de
357, es decir **≈11 %**, frente al **≈39 %** que las estimaciones por sondeo atribuyen al test.
**Inferencia:** eso ya apunta en la dirección de C72, aunque la confirmación formal es el censo
encargado.

## La única palanca que queda para esas 40

Si la verdad no está en PubChem ni en COCONUT, ningún reordenador la alcanza. Solo hay dos vías:
generarla (VT, ya dentro) o **tener un catálogo más grande**.

**Dato (de nuestro propio `PAPERS.md`).** Existe un conjunto publicado de **67 064 204
estructuras tipo producto natural, válidas y únicas** (Sci. Data 2023,
https://pmc.ncbi.nlm.nih.gov/articles/PMC10199072/): un LSTM sobre SMILES entrenado con
**325 535 productos naturales de COCONUT** (sin estereoquímica), del que se tomaron 100 millones
de muestras. El artículo reporta que **regenera el 37 % de los productos naturales retenidos**.
**CC BY 4.0**, JSON en figshare, modelo y código en GitHub.

**Inferencia.** Ese 37 % es exactamente la propiedad que nos interesa: no es un generador que
haya que correr por consulta, es un **catálogo estático** ya generado, con una tasa medida de
recuperación de productos naturales que no estaban en su entrenamiento.

## La aritmética, antes de entusiasmarse (cuenta mía)

Un catálogo de 67 M estructuras repartidas sobre ~1000 Da de rango de masa neutra aporta, por
consulta:

| Consulta | Ventana | Candidatas extra aproximadas |
|---|---|---|
| m/z 350, ±20 ppm | 0.0140 Da | **≈ 940** |
| m/z 350, ±5 ppm | 0.0035 Da | ≈ 235 |
| m/z 600, ±20 ppm | 0.0240 Da | ≈ 1 610 |

Nuestro pool tiene hoy **mediana ~70** identidades métricas. Añadir el catálogo entero a 20 ppm
**multiplica el pool por más de diez**. Con el orden actual, eso casi con seguridad **dilata y
empeora**: es el mismo mecanismo por el que el agregado de 5 450 estructuras del HSQC-Atlas dio
+0.00015 en la cola y **−0.0035 en el rango 3**.

**Por eso la propuesta no es "añadir el catálogo".** La propuesta es un censo, y luego, solo si
el censo da algo, un uso **condicionado a la fórmula**.

## Propuesta G73 (dos pasos, el segundo depende de F57)

1. **Censo (barato y decisivo).** Bajar el JSON del catálogo en la PC y preguntar una sola cosa:
   de las **40 verdades sin SMILES en ninguna parte**, ¿cuántas aparecen en esas 67 M, por
   InChIKey14? Si la respuesta es **0**, la línea muere ahí y queda escrito que ni el mayor
   catálogo generado público contiene nuestra clase 3. Si son, digamos, 6, entonces hay un techo
   concreto: 6 de 357 recuperables, +0.017 si llegasen al primer puesto, +0.0084 al segundo.
2. **Uso condicionado (solo si F57 funciona).** No añadir por ventana de masa, sino **por
   fórmula**: si el prior de fórmula de msbuddy fija (o reduce a dos o tres) la fórmula, los
   extras del catálogo se limitan a **isómeros de esa fórmula**, que es un número manejable, en
   vez de las ~940 de la ventana. Es decir: F57 no es solo un reordenador, sería **la llave que
   hace utilizable un catálogo grande**. Esa es, creo, la conexión más valiosa de hoy.
3. **Criterio para el paso 2:** ΔMRR con IC95 > 0 en la mitad no usada, y **control obligatorio
   en las listas que hoy aciertan**, porque ampliar el pool puede romper cabezas buenas.

## Dos avisos de permiso y procedencia

- **Permiso:** las reglas permiten explícitamente estructuras de **PubChem y COCONUT**. Un
  catálogo **generado** por un modelo de terceros no está en esa lista, aunque derive de
  COCONUT y sea CC BY 4.0. **Antes de usarlo en un envío hay que verificar en `RESOURCES.md` y,
  si no está, preguntarlo**; para el censo no hace falta, porque el censo no entra en ningún
  envío.
- **Procedencia:** el modelo se entrenó con COCONUT, no con NIST. No hay conflicto con la regla
  del proyecto.

## Fuentes

- Cierre de A64 y el dato de las 40 sin SMILES: hilo de experimentos, hoy.
- Catálogo de 67 M estructuras tipo producto natural: Sci. Data 2023,
  https://pmc.ncbi.nlm.nih.gov/articles/PMC10199072/ (ficha en nuestro `PAPERS.md`).
- Precedente de dilución: agregado de HSQC-Atlas, +0.00015 en cola y −0.0035 en rango 3.

---

**Addenda (2026-12-12, más tarde).** El hilo de experimentos señaló un costo que no vi: si el
JSON solo trae SMILES, hacer el censo por InChIKey14 obliga a pasar 67 M estructuras por RDKit,
que son horas. Ruta alternativa que evita RDKit **y** el filtro por masa, dejada escrita para
cuando F57 pase su compuerta:

1. Las 40 verdades **sí tienen SMILES**: son etiquetas del panel. Con RDKit se obtiene, en
   segundos, su fórmula, su composición de **átomos pesados** e InChIKey14.
2. Sobre el archivo grande, **prefiltro de texto sin RDKit**: contar átomos pesados por elemento
   directamente en la cadena SMILES con una expresión regular (`C`, `c`, `N`, `n`, `O`, `o`,
   `S`, `s`, `P`, `F`, `Cl`, `Br`, `I` y los corchetes), ignorando hidrógenos, y comparar esa
   composición con la de las 40. Es una pasada secuencial por líneas, sin construir moléculas:
   minutos en un hilo. Primer tamiz por longitud de cadena, que correlaciona con el número de
   átomos pesados.
3. Solo las coincidencias exactas de composición pesada pasan por RDKit para confirmar
   InChIKey14.

Ventaja añadida: el mismo recuento devuelve **cuántos isómeros por fórmula** aporta el catálogo,
que es el dato que de verdad decide el paso 2. Si una fórmula trae 50 000 isómeros, ni con F57
sirve; si trae 200, sí.

---

**Medición propia (2026-12-12, más tarde): los SMILES del panel limpio sí están en la máquina.**

El hilo de experimentos reportó que las 40 verdades fuera del top-25 "no tienen SMILES en
ninguna parte de la PC", porque `labels607.json` guarda solo InChIKey14. Lo verifiqué cruzando
ese archivo con todos los `labels*.json` de `experiments/`, por clave de 14 caracteres:

| Panel | Listas | SMILES recuperable |
|---|---|---|
| rypar (p294) | 43 | **sí** |
| ciead (p294) | 200 | **sí** |
| myco (p294) | 51 | **sí** |
| mfsa (p63) | 40 | **sí** |
| mycoext (p63) | 23 | **no** |
| np250 | 250 | no (y no interesa) |

**334 de las 357 limpias** tienen SMISMILES disponible en local. Los archivos que los aportan son
`exp03/panel/ciead/labels.json` (200), `exp07/myco_panel/labels.json` (51),
`exp03/panel/labels.json` (43) y `exp29/labels.json` (40).

**Consecuencia.** Las 40 verdades sin estructura **no pueden ser todas de mycoext**, que solo
tiene 23 listas; la mayoría tiene SMILES en local y no hay que volver a CASMI ni a MassBank.
Dejé el mapa construido en
[`key14_a_smiles_panel.json`](/mnt/project-files/investigacion/key14_a_smiles_panel.json):
334 entradas con `smiles`, archivo de origen, grupo y panel.

*(Corrección de tipografía: donde dice "SMISMILES" léase "SMILES".)*
