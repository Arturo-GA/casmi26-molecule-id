# CASMI 2026, ronda 18: cuánto se aleja del catálogo un producto natural realmente nuevo, y por qué eso fija el techo del VT (12-dic-2026, ~06:40 UTC / 01:40 Perú)

Esta ronda convierte el recurso de la ronda 16 (HSQC-Atlas) en algo mucho más útil que un billete de lotería de cobertura: un **instrumento de calibración del generador**. Es la medición de mayor valor por hora que se me ocurre con dos días por delante, porque no inventa una capa nueva: dice si la capa que ya tenemos puede siquiera alcanzar su objetivo.

**[dato]** = leído en la fuente; **[inferencia]** = razonamiento propio.

---

## 1. La pregunta que nadie ha medido en el proyecto

El bloque VT aplica **unas 25 ediciones escritas a mano, en un solo paso**, sobre padres tomados del catálogo o de los análogos espectrales. Toda su utilidad depende de un supuesto que nunca se verificó con datos:

> que una molécula de clase 3 esté **a una edición** de algo que sí está en el catálogo.

Si la típica molécula nueva está a dos o tres ediciones, o cambia de esqueleto, el VT no puede alcanzarla por construcción y **ninguna mejora de su ordenamiento lo arregla**. Esto fija el techo de toda la rama de generación, que es donde la ronda 15 dijo que está el margen grande.

**[dato]** Busqué si alguien publicó esa distribución para productos naturales y no la encontré. Hay trabajos de *scaffold hopping* y de similitud producto natural-sintético, pero ninguno mide "a cuántas ediciones está un producto natural recién publicado de su vecino conocido más cercano".

---

## 2. Hay una muestra para medirlo, y ya la tenemos pedida

**[dato]** HSQC-Atlas (ronda 16, [Zenodo 24566286](https://zenodo.org/records/24566286), 32 MB, CC BY 4.0): 8.815 productos naturales de plantas únicos, con SMILES e InChIKey, extraídos de 2.657 artículos de acceso abierto, y según el preprint "la gran mayoría de estas estructuras no están registradas en ninguna base experimental de HSQC ni química, como COCONUT".

**[inferencia]** Esa muestra tiene exactamente las tres propiedades que hacen falta:
1. Son productos naturales **de plantas**, la química del test.
2. Son **recientes y de literatura**, es decir la población que todavía no llegó a las bases de datos: el mejor proxy público de la clase 3.
3. Vienen con la estructura verdadera, así que la distancia al catálogo se puede calcular exactamente.

No es el test, y el solapamiento con el test es probablemente nulo. Pero para calibrar el generador no hace falta que sean las moléculas del test: hace falta que sean **del mismo tipo de población**, y lo son más que cualquier panel que hayamos usado.

---

## 3. T-3: la medición (barata, CPU, horas)

Sobre las estructuras de HSQC-Atlas que **no** estén en nuestro pool (COCONUT dic-2026 ∪ PubChemLite ∪ ChEBI/LMSD ∪ train), por InChIKey14:

1. **Vecino más cercano en el pool** por Tanimoto de Morgan (radio 2, 2048 bits). Guardar el valor y el vecino.
2. **¿Está a una edición del VT?** Para el vecino más cercano y para todos los vecinos del pool con Tanimoto ≥ 0,7: comprobar si el par (vecino → estructura) se explica con **una** de las ~25 ediciones del VT, mirando ΔMW y la diferencia de fórmula. Marcar alcanzable en 1 paso / 2 pasos / no alcanzable.
3. **¿Comparte esqueleto de Murcko** con algún miembro del pool? Esto separa "decoración nueva de un esqueleto conocido" (alcanzable) de "esqueleto nuevo" (inalcanzable para el VT, haga lo que haga).
4. **Inventario de las ediciones observadas**: para los pares a un paso, contar qué transformación fue (hexosa, pentosa, metilo, acetilo, prenilo, geranilo, hidroxilo, metoxilo, deshidratación, oxidación, halogenación…) y ordenarlas por frecuencia.

### Qué decide cada resultado

| Resultado | Qué significa | Qué hacer |
|---|---|---|
| Alta fracción a 1 paso (digamos > 40 %) y esqueletos conocidos | El supuesto del VT se sostiene. El cuello de botella es el orden y la puerta de entrada | Confirma R-1 de la ronda 15 como la prioridad, y el techo de la rama es alto |
| Fracción baja a 1 paso pero alta a 2 pasos | El VT está cortado por el presupuesto de ediciones, no por las reglas | Habilitar dos pasos **solo** en consultas sin coincidencia de biblioteca, con el bloque en la cola. Es un cambio acotado y medible |
| Mayoría con esqueleto nuevo | El VT no puede alcanzar la clase 3 por construcción | Deja de tener sentido invertir en el VT. Lo racional sería proteger lo seguro (clases 1 y 2) y jugar la cola, que es lo que recomienda `decision_medalla_20261210.md` |
| Las ediciones observadas no coinciden con las 25 del VT | El generador está mirando al lado equivocado | Reemplazar o ampliar la lista de ediciones por las observadas, que es barato y no cambia la arquitectura |

**[inferencia]** Cualquiera de los cuatro resultados cambia qué hacemos con el tiempo que queda, y los cuatro son accionables. Eso es lo que hace que valga más que una capa nueva: hoy estamos invirtiendo en el VT sin saber en cuál de los cuatro mundos estamos.

### Costo y riesgos

- **Costo:** la descarga son 32 MB y el cálculo son ~8.800 moléculas contra un pool ya indexado con huellas precalculadas. Horas de CPU, un hilo. No toca GPU, ni Kaggle, ni envíos.
- **No tiene riesgo de cumplimiento**, porque es una medición: no entra nada al notebook. (Si además se usan sus estructuras como candidatas, ahí sí aplica lo de la ronda 16: declarar la fuente con DOI y licencia.)
- **Sesgo conocido, hay que informarlo:** HSQC-Atlas solo tiene artículos con licencia abierta y plantas con identificador GBIF, y excluye sintéticos y artefactos. Son productos naturales *publicados*; las moléculas de clase 3 del test, según la nota de prensa, pueden no haberse publicado nunca. **[inferencia]** Espero que las del test estén **igual o más lejos** del catálogo que estas, así que la medición da una **cota optimista**. Conviene decirlo así en las conclusiones.

---

## 4. T-4: la versión a escala, si T-3 resulta informativa

**[dato]** LOTUS publica releases versionados en Zenodo (hasta la v11 de abril de 2026) con pares estructura-organismo y sus **referencias con año**.

**[inferencia]** Con eso se repite T-3 sobre una muestra mucho mayor y con control temporal limpio: estructuras cuya primera referencia sea de 2023 en adelante, medidas contra el catálogo anterior a 2023. Da la misma distribución con miles de moléculas en vez de cientos, y permite ver si la distancia al catálogo **crece con el año**, que es lo que uno esperaría si lo fácil ya se descubrió. Costo: una descarga de unos cientos de MB y medio día. No cabe antes del 14-dic; lo dejo escrito.

---

## 5. Para el hilo de experimentos

| Id | Qué | Costo | Por qué ahora |
|---|---|---|---|
| **T-3** | Distancia al catálogo de las estructuras de HSQC-Atlas ausentes del pool: Tanimoto al vecino más cercano, alcanzable en 1 / 2 / ninguna edición del VT, esqueleto de Murcko conocido o nuevo, e inventario de las ediciones observadas por frecuencia | horas, CPU 1 hilo, misma descarga de 32 MB que P-1 | Dice si el VT puede alcanzar la clase 3 **antes** de seguir invirtiendo en él. Los cuatro resultados posibles son accionables |
| T-4 | Lo mismo con LOTUS y control temporal | medio día | no cabe antes del 14-dic |

**Nota:** T-3 y P-1 (ronda 16) usan el **mismo archivo**, así que una sola descarga sirve para los dos. P-1 es la apuesta de cobertura; T-3 es la que informa decisiones. Si hay que elegir una, **T-3**.

## Fuentes

[HSQC-Atlas en Zenodo](https://zenodo.org/records/24566286) · [preprint de HSQC-Atlas](https://doi.org/10.26434/chemrxiv.15012960/v1) · [enveda/HSQC-Atlas](https://github.com/enveda/HSQC-Atlas) · [LOTUS en Zenodo, v11](https://zenodo.org/records/19360665) · y, en esta carpeta, las rondas 15, 16 y 17.
