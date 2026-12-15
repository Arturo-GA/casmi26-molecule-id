# CASMI 2026, ronda 17: el catálogo que usamos no es el del anfitrión, y por qué el panel enmascarado sigue mintiendo (12-dic-2026, ~06:00 UTC / 01:00 Perú)

Esta ronda sale de verificar dos supuestos que estaban dándose por ciertos en el proyecto. Uno era falso y cierra una vía tentadora; el otro es cierto y explica por qué las mediciones locales no sirven para decidir los dos envíos finales.

**[dato]** = leído en la fuente; **[inferencia]** = razonamiento propio.

---

## 1. Corrección: el `test.parquet` visible no es el test. No se pueden precomputar candidatas para sus masas

**[dato]** `research/nist_update/COMPETITION.md`, tomado de la página de datos: "`test.parquet`: espectros a identificar, sin estructura. **El visible son ejemplos de train; se reemplaza por el test oculto en el re-run**".

**[inferencia]** Esto mata una idea que parece muy buena y que probablemente a alguien se le va a ocurrir en estos dos días: como el test son solo ~400 moléculas, se podría consultar PubChem completo en casa para las ~400 masas de precursor y empaquetar solo esos candidatos en un dataset, pasando de 120 millones de estructuras a unos miles. **No se puede**: las masas del test oculto no se conocen al construir el notebook. Cualquier catálogo que embarquemos tiene que ser genérico.

Corolario del que sí hay que acordarse al leer informes viejos: cuando una medición dice "los top-25 del test visible", está midiendo sobre ejemplos de train, no sobre el test. No es evidencia de cobertura del test.

---

## 2. Nuestra clase 2 es más estrecha que la del anfitrión: usamos PubChemLite, no PubChem

**[dato]** La definición de clase 2 del anfitrión es "estructura conocida (**PubChem**/COCONUT) pero sin espectros públicos", y la clase 3 es "la estructura no está en PubChem".

**[dato]** Nuestro pool no contiene PubChem. Según las auditorías del propio repositorio (`research/claude_parallel_r35_catalogue_audit/INFORME.txt` y `RESUMEN_CODEX.md`), el canal "PubChem" son **385.760 estructuras de PubChemLite** (`pubchemlite_mass.npy`, 385.760 masas, 100,0-1.299,3 Da), más COCONUT (738.827 filas), ChEBI/LMSD y las estructuras de train. PubChem real tiene del orden de 120 millones de compuestos.

**[inferencia]** Entonces existe una franja de moléculas que para el anfitrión son clase 2 (están en PubChem) y para nosotros son inalcanzables como si fueran clase 3. PubChemLite se selecciona por cantidad de anotaciones, referencias y patentes, así que lo que descarta es justamente el producto natural oscuro de un solo artículo: la población del test.

**[dato] Evidencia en contra de explotarlo, y es la que manda:**
- welshonionman midió que insertar candidatas que solo están en PubChem **bajó** el tablero público (0,295 → 0,288), y concluyó que "casi no hay" moléculas del test que estén solo en PubChem (hilo 748524).
- La auditoría propia midió que añadir las 385.760 masas de PubChemLite a cada ventana suma **+39 filas por consulta a 20 ppm, con cero ganancia de cobertura**.

**[inferencia] Decisión: prioridad baja.** El hueco es real conceptualmente, pero las dos únicas mediciones que existen dicen que no paga, y ampliar a PubChem completo multiplicaría la dilución (a 350 Da, una ventana de 20 ppm son ~0,007 Da; en PubChem completo eso son cientos de candidatas por consulta, no 39). Solo tendría sentido una variante acotada: traer de PubChem **solo isómeros de la fórmula que el pipeline ya da por buena** e insertarlos **solo en la cola**. Eso es acotado y no toca la cabeza, pero requiere PubChem completo offline, que no cabe en dos días. **No lo recomiendo ahora**; lo dejo escrito porque es la explicación de por qué nuestra cobertura de clase 2 no es la del anfitrión.

---

## 3. La vía "más bases de datos de productos naturales" está cerrada, con una excepción de política

**[dato]** El artículo de COCONUT 2.0 ([PMC11701633](https://pmc.ncbi.nlm.nih.gov/articles/PMC11701633/)) dice que agrega 63 colecciones, y nombra entre ellas **KNApSAcK, NPASS, NPAtlas, SuperNatural 3, Spektraris NMR, TIPdb, NANPDB, StreptomeDB, CMNPD, FooDB, SANCDB, BIOFACQUIM** y las nuevas (base africana, latinoamericana, australiana, Phyto4Health, EMNPD, CyanoMetNP). Total: 695.133 estructuras únicas en la versión de septiembre de 2024.

**[inferencia]** Confirma con fuente lo que la ronda 13 suponía: buscar más bases regionales o temáticas de productos naturales no aporta, porque COCONUT ya las tiene. Esta vía se puede cerrar.

**[dato] La excepción, y es interesante:** los filtros de COCONUT 2.0 son **de contenido**. Descartan compuestos sintéticos, **compuestos fluorados, sulfonamidas, derivados de fármacos** y entradas de varios componentes. Pasaron de 1.022.536 moléculas a 695.133 únicas.

**[inferencia]** La nota de prensa dice que el test son productos naturales "reales o potenciales **y sus análogos**". Si parte de esos análogos son semisintéticos o tienen aspecto de derivado de fármaco, **COCONUT los excluye por política, no por desconocimiento**, y entonces solo PubChem los tendría. Es una hipótesis, no un dato: no sé qué fracción del test es así. Lo menciono porque, si alguien mide alguna vez el hueco de PubChem (sección 2), este es el subconjunto donde esperaría encontrarlo, y porque sugiere que el generador VT no debería limitarse a ediciones biosintéticas (glicosilación, metilación, prenilación) sino incluir también las de tipo derivatización (acetilación, esterificación, reducción, halogenación).

---

## 4. T-1: el panel enmascarado miente porque borra la respuesta pero deja a su familia — **la propuesta de esta ronda**

**[dato]** El panel aproximado de clase 3 se construyó "borrando la respuesta de los catálogos" (`decimoquinta_ronda_entrada_candidatas_20261212.md` y el informe del 9-dic).

**[inferencia], y creo que es la conclusión importante de esta ronda:** eso **no simula la clase 3**. Lo que hace difícil a una molécula de clase 3 no es que ella falte del catálogo, es que **tampoco están sus congéneres**: no hay un hermano glicosilado, ni el aglicón, ni el mismo esqueleto decorado de otra forma. Si se borra solo la verdad T y se dejan en el catálogo sus diez congéneres del mismo artículo y del mismo extracto, entonces:
- el canal de análogos espectrales encuentra un vecino casi idéntico;
- el VT recibe un padre a un paso de distancia y **regenera T con una sola edición trivial**;
- el panel reporta que la generación funciona de maravilla.

Eso explica de forma económica las dos anomalías que el proyecto arrastra: que las ganancias locales sobrestimen el tablero, y que el bloque VT rescate dos verdades en Rypar (*Paulownia*, donde la familia entera falta de los catálogos) y **cero** en CIeaD (donde 193 de 200 verdades están en el catálogo con toda su parentela).

**Propuesta concreta, barata:** cambiar la regla de enmascarado. Al construir el panel, para cada consulta no borrar solo T, sino **T y toda su vecindad de congéneres**:
- todas las estructuras del pool con el mismo esqueleto de Murcko que T, y
- todas las que estén a una edición de T (|ΔMW| en la lista de ediciones del VT y Tanimoto de Morgan ≥ 0,7), y
- si se tiene la procedencia, las estructuras reportadas en el mismo artículo u organismo que T.

**Qué cambia:** las mediciones de R-1 (inserción condicional del bloque VT) y de cualquier capa de clase 3 pasan a hacerse contra el problema real. Sospecho que varias conclusiones "sin mejora" se dieron contra un panel que ya tenía la respuesta a un paso.

**Costo:** horas, no días. El pool, los esqueletos de Murcko y las huellas ya están calculados en el pipeline; es una regla de exclusión más en el armado del panel y un replay.

**Criterio de utilidad del propio panel (control de cordura, antes de usarlo para decidir nada):** en el panel nuevo, el bloque VT nativo debe rescatar **más** que en el panel viejo, y el canal de biblioteca debe caer. Si el panel nuevo da los mismos números que el viejo, está mal construido.

**Objeción más fuerte:** se hace más difícil que el test real. En el test, Enveda midió extractos completos, así que los congéneres de una molécula de clase 3 **sí están presentes como otras consultas del test** (de ahí EXP86 y las hermanas). El panel nuevo mide el caso sin ninguna ayuda. Lo correcto es informar **las dos variantes**: congéneres fuera del catálogo pero **presentes como consultas del panel** (esto es el test), y congéneres ausentes del todo (cota inferior). La primera es la que debe decidir.

---

## 5. T-2: panel temporal, mejor pero probablemente no cabe

**[inferencia]** La forma limpia de obtener clase 3 real, sin fabricar nada, es retroceder el reloj: usar como catálogo **COCONUT 1.0 de agosto de 2021** ([Zenodo 5336447](https://zenodo.org/records/5336447)) y una versión antigua de PubChemLite, y como consultas espectros de biblioteca de estructuras publicadas después. Toda molécula cuya primera referencia en **LOTUS** (releases versionados en Zenodo, hasta v11 de abril de 2026, con DOI y año por par estructura-organismo) sea posterior al corte es genuinamente fuera de catálogo, con espectro real y respuesta conocida.

**[inferencia] Por qué no lo recomiendo para el 14-dic:** para que el retroceso sea honesto hay que retroceder **todo** lo derivado del catálogo (ISDB, bancos de huellas, ventanas de ICEBERG), no solo la lista de estructuras, o hay fuga. Eso es reconstruir el pipeline. T-1 captura la mayor parte del beneficio con una fracción del costo. Dejo T-2 escrito como la forma correcta de validar si hay otra competencia o más tiempo.

---

## 6. Para el hilo de experimentos

| Id | Qué | Costo | Criterio |
|---|---|---|---|
| **T-1** | Reconstruir el panel enmascarado borrando T **y su vecindad de congéneres** (mismo Murcko, a una edición con Tanimoto ≥ 0,7, mismo artículo/organismo si hay procedencia). Informar dos variantes: congéneres presentes como otras consultas del panel, y congéneres ausentes del todo. Re-medir R-1 y las capas de clase 3 en el nuevo panel | horas, CPU | Control de cordura: el bloque VT nativo rescata más que en el panel viejo y el canal de biblioteca cae. Si no, el panel está mal |
| — | **R-1** de la ronda 15 y **P-1** de la ronda 16 siguen por delante en valor esperado | | |
| T-2 | Panel temporal con COCONUT 1.0 (2021) y fechas de LOTUS | días | no cabe antes del 14-dic |
| — | Ampliar a PubChem completo: **no recomendado** (secciones 2 y 3) | | |

## Fuentes

[COCONUT 2.0](https://pmc.ncbi.nlm.nih.gov/articles/PMC11701633/) · [COCONUT 1.0 v6, ago-2021](https://zenodo.org/records/5336447) · [COCONUT 2.0 base completa](https://zenodo.org/records/13897048) · [LOTUS en Zenodo, v11](https://zenodo.org/records/19360665) · [LOTUS, eLife 2022](https://elifesciences.org/articles/70780) · y, dentro del repositorio, `research/nist_update/COMPETITION.md` y `research/claude_parallel_r35_catalogue_audit/{INFORME.txt,RESUMEN_CODEX.md}`.
