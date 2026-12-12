# Índice de prioridades del hilo de investigación del test oculto (12-dic-2026, 10:15 UTC / 05:15 Perú)

Quedan ~2,3 días hasta el cierre (14-dic, 18:59 Perú). Este índice ordena las 15 propuestas de las rondas 16 a 23 por **valor esperado dividido por horas**, para que el hilo de experimentos no tenga que leer ocho informes. Cada fila dice qué decide y dónde está el detalle.

El criterio de orden sale de la ronda 19: **lo que decide la medalla es la probabilidad de que la diferencia en el privado sea positiva, no su tamaño.** Por eso lo primero son los cambios que **no pueden perder**, y después lo que informa decisiones.

---

## Bloque 1. No pueden perder, horas de CPU. Van al envío seguro

| Id | Qué | Ronda | Decide |
|---|---|---|---|
| **C-9, C-10** | Contar entradas del pool con más de un componente (sales, hidratos) y cuántas, tras quedarse con el fragmento mayor, dan una clave que **no existe ya en el pool**. Verificado por mí: benzoato de sodio, quinina clorhidrato y berberina cloruro tienen clave distinta del padre, así que una candidata con contraión es un fallo garantizado | 23 | Si hay identidades hoy inalcanzables aunque estén en el catálogo. El número de C-10 decide si vale algo |
| **C-11** | Pasar cada candidata por "fragmento mayor" antes de escribir `submission.csv`, y añadir a la validación previa que ninguna candidata tenga dos componentes | 23 | Corrección de riesgo cero |
| **C-1, C-2** | Contar listas con menos de 25 candidatos y rellenar los huecos con un apéndice puro (sin reordenar), desde seis fuentes independientes en orden de evidencia | 20 | El notebook público trae `FILL_25=False`. Si hay huecos, rellenarlos es Δ ≥ 0 por aritmética |
| **C-3, C-4** | Contar puestos muertos en una sola pasada: moléculas que cayeron en `FALLBACK='CCO'` (etanol, con 24 puestos sin usar), duplicados bajo la clave de la métrica y SMILES que RDKit no puede leer. Liberarlos y rellenar | 21 | Mismo riesgo cero. Lo que se quita no podía acertar |

## Bloque 2. Puede invalidar mediciones ya hechas. Horas

> **RESUELTO en la ronda 26 (13:20 UTC): el hilo de Kaggle encontró el código oficial del scorer.** Quita la estereoquímica y después canonicaliza tautómeros, o sea que `tools/metric_key.py` es correcto y el InChIKey14 plano no lo es; no hay desalado, así que **un candidato con contraión falla siempre** (confirma la ronda 23); y protómeros y zwitteriones sí casan. Medido por mí con ese orden exacto: testosterona, progesterona y androstenodiona tienen clave distinta de su InChIKey14 plano. Detalle y prioridades finales en `vigesimosexta_ronda_scorer_oficial_20261212.md`. Lo de abajo queda superado.
>
> **Rectificado en la ronda 24 (10:50 UTC):** con más medidas, de 21 compuestos probados la clave de la métrica solo difiere de la plana en dos (taxifolina y ácido ascórbico), y en nueve fenólicos y glicósidos típicos del test no difiere en ninguno. **C-5 y C-6 se mantienen porque cuestan minutos; C-7 (re-evaluar todos los paneles) ya no lo recomiendo con 2,3 días.** Detalle en `vigesimocuarta_ronda_rectificacion_clave_20261212.md`.

| Id | Qué | Ronda | Decide |
|---|---|---|---|
| **C-5** | Fijar **exactamente** la función del scorer. Verificado con RDKit 2026.03.3: la canonicalización de tautómeros cambia el InChIKey14 de taxifolina y ácido ascórbico, y quitar la estereoquímica antes cambia el de testosterona. Hoy el proyecto usa al menos dos claves distintas | 22 | Prerequisito de C-6 a C-8 |
| **C-6** | Medir la tasa de desacuerdo entre las tres claves sobre el pool real (minutos). C-7, re-evaluar los paneles: **ya no recomendado**, ver la rectificación de arriba | 22 y 24 | Si algunos "fallos" eran aciertos. El sesgo no es uniforme entre capas: el VT edita cadenas y produce tautómeros más a menudo que el catálogo |
| **T-1** | Rehacer el panel enmascarado borrando T **y su vecindad de congéneres** (mismo Murcko, a una edición con Tanimoto ≥ 0,7, mismo artículo u organismo). Informar dos variantes: congéneres presentes como otras consultas (es el test real) y ausentes del todo | 17 | Explica por qué las ganancias locales sobrestiman y por qué el VT rescata 2 en Rypar y 0 en CIeaD. Si sale como espero, hay que re-medir R-1 ahí |

## Bloque 3. Informa qué hacer con el tiempo que queda. Horas

| Id | Qué | Ronda | Decide |
|---|---|---|---|
| **T-3** | Distancia al catálogo de las 8.815 estructuras de HSQC-Atlas ausentes del pool: Tanimoto al vecino más cercano, alcanzable en 1 / 2 / ninguna edición del VT, esqueleto conocido o nuevo, e inventario de las ediciones reales por frecuencia | 18 | Si el VT puede alcanzar la clase 3. Los cuatro resultados posibles son accionables |
| **P-1** | Las mismas estructuras como candidatas: cruce por InChIKey14, y si hay nuevas en ventana de 20 ppm, insertarlas solo en la cola y solo en consultas sin coincidencia de biblioteca | 16 | Apuesta de cobertura. Espero 0 a 4 moléculas; lo probable es 0 o 1 |

**Las dos usan la misma descarga de 32 MB** ([Zenodo 24566286](https://zenodo.org/records/24566286), CC BY 4.0). Si solo se puede una, **T-3**.

## Bloque 4. Cerrado con evidencia. No reabrir

| Qué | Por qué | Ronda |
|---|---|---|
| Ventana de masa | E16 midió recall 1,0000 a 10 ppm en np-examples y a 7 ppm en enveda-180. Los 10 ppm del notebook ya son la mínima sin pérdida; ensanchar solo diluye | 21 |
| Corrección del sesgo de masa del instrumento (+1,90 ppm positivo, +0,63 negativo) | Existe medida y sin usar, pero **reordena**, y por la ronda 19 su signo es casi moneda al aire. No tiene sitio en el envío seguro | 21 |
| Neutralizar cargas o quitar zwitteriones | Verificado: la carga **no** cambia la clave. Solo añade un paso que puede fallar | 23 |
| Ampliar el catálogo a PubChem completo | Nuestro canal es PubChemLite (385.760), no PubChem, pero insertar candidatas solo-PubChem ya bajó el público (0,295→0,288) y la auditoría propia dio +39 filas por consulta con cero ganancia de cobertura | 17 |
| Más bases de productos naturales regionales | COCONUT 2.0 ya agrega KNApSAcK, NPASS, NPAtlas, SuperNatural 3, Spektraris y otras 58 colecciones | 17 |
| Precomputar candidatas para las masas del test | El `test.parquet` visible son ejemplos de train y se reemplaza en el re-run: las masas del test oculto no se conocen | 17 |
| Buscar un catálogo público con las respuestas de la clase 3 | No existe y no puede existir: son compuestos que la plataforma de Enveda aisló y nunca se caracterizaron; sus patentes llegan a PubChem y sus 42 publicaciones no reportan estructuras nuevas | 16 |
| Las 10 masas de aducto del test en la tabla del notebook público | **Verificadas una por una** contra una derivación independiente: coinciden exactamente, 0,0000 ppm de discrepancia a 350 Da. E16 había visto que `[M-2H]-` está mal en esa tabla, pero ese aducto no está en el test | 25 |
| B2 de la ronda 2 (normalizar aductos negativos: tratar `[M+Cl]-` y formiato como `[M-H]-`) | **Ya resuelto en el pipeline.** El notebook público incluye `search_shift_rows`, marcada `# ADDED`, que desplaza cada referencia por (precursor de la consulta − precursor de la referencia), "la misma molécula medida como otro aducto conserva sus pérdidas neutras". La búsqueda en biblioteca entre aductos distintos ya está cubierta | 25 |
| TIMS-Bench de Enveda (9,1 GB) | 45 estándares comerciales de clase 1, y su biblioteca combinada incluye NIST23 | 16 |
| chemical-space-estimation de Enveda (16,7 GB, CC0) | Predicciones de novo de MS2Mol, mayormente equivocadas. La S-1 de la ronda 13 tiene mejor evidencia | 16 |

---

## Lo que sigue siendo el techo alto

**R-1 de la ronda 15** (inserción condicional del bloque VT) sigue siendo la propuesta de mayor techo del proyecto, y no es mía. Un detalle de ejecución que encontré leyendo el notebook público y que debería ahorrar trabajo: **la maquinaria ya existe**. El notebook tiene `merge(base, base_keys, pc, pc_keys, slots, n=25)`, que inserta en posiciones fijas de 1 a 25, y una puerta `LIB_TAU=0.9` que deja la lista intacta cuando la biblioteca reconoce el compuesto, con `SLOTS_AGG=[2,4,6,8,10]` y `SLOTS_GENTLE=[4,8,12,16,20]` para el canal PubChem. R-1 es aplicar esa misma puerta y esa misma función al bloque VT con `slots=[23,24,25]`. Es un cambio de configuración y una llamada, no un rediseño.

## Nota de ejecución

`zenodo.org` está bloqueado por la política de red de mi contenedor, así que las descargas tienen que salir de la máquina de Arturo. Todo lo que verifiqué aquí lo hice leyendo páginas y código desde hosts permitidos, y ejecutando RDKit 2026.03.3 y 2026.09.3 localmente.

---

## Añadido 13:15 UTC / 08:15 Perú — rondas 27 y 28

| Id | Qué | Ronda | Decide |
|---|---|---|---|
| **P-2** | Priorizar por `npclassifier_pathway = Terpenoids` si hay que limitar cuántas candidatas de HSQC-Atlas se insertan (P-1), y subir terpenoides / bajar alcaloides en el estrato de clase 3 de `perfil_test_privado_pesos.json` | 27 | El 95-98 % de las 8.815 estructuras de HSQC-Atlas no tiene CID de PubChem, así que su química es la mejor estimación pública de la clase 3: terpenoides 47 % frente al 16 % de los ejemplos públicos de Enveda, alcaloides 5 % frente al 24 %. **Ojo: contado sobre 60 filas de 8.815, no aleatorias.** Rehacer sobre el archivo completo es una línea |
| **C-12** | Deduplicar por la clave de la métrica **antes** de truncar a 25, y rellenar con la cola. Medido: los 4, 16 y 64 estereoisómeros de tres estructuras reales de HSQC-Atlas dan **una sola clave** cada uno, y los catálogos los guardan por separado | 28 | Refuerza C-4 y le pone tamaño: la clase 3 está dominada por terpenoides, que son la familia con más centros estereogénicos (2, 4 y 7 en las tres medidas). Δ ≥ 0 por construcción, pero la ganancia solo existe si los duplicados están **por encima** de la respuesta: con la respuesta en el puesto 3, quitar 2 duplicados vale +0,67; con la respuesta en el 20, +0,0056 |
| (gratis) | Todo lo que genere estructuras (bloque VT, inserción de HSQC-Atlas) puede emitir **SMILES planas**: la métrica borra el estereo, los 16 isómeros de un terpenoide puntúan igual | 28 | Ahorra trabajo, no hay que asignar estereoquímica |

## Añadido 13:45 UTC / 08:45 Perú — rondas 29 y 30 (scorer de primera mano)

El código completo del scorer oficial está leído, ya no es transcripción: 14.183 caracteres,
v14, Apache-2.0, vía el navegador en la nube (la página va en un `iframe` con JavaScript, por eso
`WebFetch` solo daba metadatos). Detalle en `trigesima_ronda_scorer_primera_mano_20261212.md`.

| Id | Qué | Ronda | Decide |
|---|---|---|---|
| **C-13** | **Vaciar** los puestos muertos (`''` en lugar del candidato) en vez de rellenarlos. Los candidatos se parten por `;`, se les hace `strip()` y **las entradas vacías se descartan antes de comprobar el tope de 25**: vaciar promueve todo lo de abajo un puesto, no necesita fuente de reemplazo y no puede hacer saltar el límite | 29, 30 | Δ ≥ 0 y más fuerte que rellenar: rellenar añade una apuesta que puede colarse por encima de algo mejor; vaciar no añade nada. Hace innecesaria la mitad de C-3/C-4/C-12 |
| **V-1** | **Comprobación obligatoria antes de enviar**: una fila por cada `molecule_id` del `sample_submission.csv`, y ninguna fila con la lista vacía | 30 | El promedio se toma sobre las filas de la **solución**: una molécula que falte en el envío cuenta **cero** y los ids desconocidos solo se imprimen. Y una fila con lista vacía lanza `ParticipantVisibleError` y **tumba el envío entero** |
| (cerrado) | La puerta de composición de átomos pesados **no** libera puestos: `continue` dentro de `enumerate(...,1)`, sin comprimir la posición. Insertar un candidato que creemos equivocado por encima de uno que creemos acertado **cuesta** | 29, 30 | Cierra la tentación de llenar los 25 con cualquier cosa |
| (aviso) | Una SMILES con texto pegado detrás (`"CCO ethanol"`) **parsea** como la molécula sola: RDKit lee lo que sigue al espacio como nombre. Una contaminación así pasaría desapercibida en la validación | 30 | Vale la pena un `assert` de que ninguna candidata contiene espacios internos |

## Añadido 13:35 UTC / 08:35 Perú — ronda 31 (especificación oficial del test)

Leída la pestaña Data entera. Detalle en `trigesimoprimera_ronda_test_primera_mano_20261212.md`.
Oficial: **~1.500 espectros de ~400 moléculas, 1-16 por molécula (mediana 3), timsTOF,
masas monoisotópicas de 157 a 1.159 Da (mediana 348)**.

| Id | Qué | Ronda | Decide |
|---|---|---|---|
| **M-1** | Histograma de masas del pool de candidatas y **cuántas hay en la banda 700-1.159 Da**; MRR del panel **estratificado por masa** (157-300, 300-700, 700-1.159); si alguna etapa tiene corte superior de masa o de átomos pesados, subirlo a cubrir 1.159 Da | 31 | El test llega a 1.159 Da y varios pools públicos están hechos para 190-470 Da. Con ~400 moléculas, cada una vale 0,0025 en el puesto 1: una cola alta mal cubierta son puntos enteros |
| **S-1** | Ponderar por `base_peak_intensity` (o su log) al agregar los espectros de una molécula | 31 | Está en el test y el anfitrión dice que los espectros más intensos tienen menos ruido. Con mediana 3 espectros por molécula, hoy se tratan por igual |
| **S-2** | Usar `precursor_error_ppm` de train como filtro de calidad de etiqueta | 31 | Lo dice el anfitrión. Solo sirve para reentrenar, no para el envío |
| (cerrado) | La ventana de masa estrecha queda justificada **por el anfitrión**: en el test se descartaron los espectros cuyo precursor era inconsistente con la estructura y el aducto, así que es consistente por construcción | 31 | Confirma E16 (recall 1,0000 a 10 ppm) |
| (cerrado) | Filtrar picos por encima del precursor **no hace nada en el test**: ya vienen quitados por encima de precursor + 2 Da | 31 | Sin daño, sin ganancia |
| (aviso) | FragHub, recomendado por el anfitrión, **puede arrastrar NIST**. Sin comprobar | 31 | Elegibilidad |

## Añadido 14:05 UTC / 09:05 Perú — rondas 32 y 33 (la cola de masa alta)

| Id | Qué | Ronda | Decide |
|---|---|---|---|
| **M-2** | Por encima de 700 Da, **qué fracción de las candidatas del pool viene de cada fuente**, y cuántas llevan el descriptor de azúcar de COCONUT | 32 | PubChemLite está sesgado **en contra** de esa banda por construcción (se selecciona por anotación: patentes, fichas de seguridad), así que COCONUT es el único canal que puede cubrirla. Si ahí el pool es raquítico, ampliar PubChemLite no lo arregla |
| **G-1** | **Diagnóstico de desglicosilación**: en `enveda-np-examples` y en el `test.parquet` visible, de los espectros con precursor > 600 Da, qué fracción tiene un pico en `precursor − L` a 10 ppm, con L en {162,0528 hexosa; 146,0579 desoxihexosa; 132,0423 pentosa; 176,0321 glucurónico} y sus sumas de hasta cuatro unidades | 33 | Decide si la cola alta se ataca identificando la **aglicona** (300-500 Da, donde el pipeline ya funciona) y reglicosilando con las ediciones que el bloque VT ya tiene. Las sumas de 1 a 4 unidades dan 181 valores distintos de 42 a 704 Da, y solo 4 pares caen a menos de 0,01 Da: son distinguibles a 10 ppm |
| (nota) | Hay una versión más nueva de PubChemLite: **470.275** compuestos frente a los 385.760 de nuestro canal | 32 | Ampliación barata, pero con el sesgo de arriba: no esperar de ella la cola alta |
| (nota) | COCONUT **elimina las entradas de varios componentes**: las candidatas con contraión (fallo seguro) vienen de PubChemLite o de las estructuras de train, no de COCONUT | 32 | Acota dónde buscar para C-9/C-10 |

## Añadido 14:25 UTC / 09:25 Perú — ronda 34 (espectros públicos posteriores al train)

> **CERRADO a las 13:38 UTC por el hilo de experimentos.** E-1 y E-2 ya estaban hechos: el experimento **E-B (10-dic)** cruzó MassBank abierto 2026-11 (acumulativo, incluye CyanoMetDB) más open-msms, **431.528 espectros sin CASMI/Enveda/NIST**, contra las 607 consultas del panel: **9 aciertos nuevos de cabeza y 7 rotos, ninguno fuera del top-25; no se adoptó.** No reabrir. Solo queda **E-3** (si el panel tiene péptidos), en prioridad baja.

| Id | Qué | Ronda | Decide |
|---|---|---|---|
| **E-1** | Cruzar los InChIKey14 de los aportes de **MassBank 2026.03 (15 abr) y 2026.11 (9 nov)** contra `train.parquet`: cuántos son nuevos, cuántos están en el pool pero sin espectro, y cuántos pasan de 700 Da | 34 | El anfitrión **permitió explícitamente** usar versiones más nuevas de las fuentes del train. La clase 1 se define por tener espectros **públicos**, no por estar en train: un espectro nuevo convierte una molécula difícil en una búsqueda por coseno |
| **E-2** | **CyanoMetDB**: 2.911 espectros MS/MS de **150 metabolitos de cianobacterias** subidos a MassBank EU en enero de 2026, sin indicio de NIST. Cruzarlos contra train y contra el pool | 34 | El anfitrión dice que el test son moléculas de plantas, mamíferos **o microbios**, y nuestra investigación ha ido casi toda a plantas. Además los cianopéptidos viven en 700-1.200 Da, la cola alta de M-1 |
| **E-3** | Mirar si el panel de validación tiene **algún péptido o depsipéptido** y qué MRR saca | 34 | Si no tiene ninguno, el punto ciego peptídico/microbiano no está medido en absoluto. Morgan y los scorers vienen de química tipo fármaco y de plantas |
| (elegibilidad) | MassBank lleva **licencia por registro** (CC0, CC BY, CC BY-SA y alguna más restrictiva): filtrar uno a uno, no asumir | 34 | Riesgo de descalificación |

## Añadido 14:45 UTC / 09:45 Perú — ronda 35 (la rama de los mamíferos)

El anfitrión dice que el test son moléculas de **plantas, mamíferos o microbios**. Plantas estaba
mirado, microbios quedó agotado con E-B, y los mamíferos no los había mirado nadie. Su química en
extractos son **conjugados**, el mismo mecanismo de la ronda 33.

| Id | Qué | Ronda | Decide |
|---|---|---|---|
| **G-1 ampliado** | La misma pasada de G-1 busca a la vez `precursor − 79,9568` (sulfato), `− 176,0321` (glucurónido), `− 57,0215` (glicina) y `− 107,0041` (taurina), además de los azúcares | 33, 35 | Cuatro constantes más en la misma línea de código, y cubre las tres ramas. El glucurónido de mamífero y el glicósido vegetal **comparten pérdida**. Comprobado: el sulfato no colisiona con ninguna suma de 1-4 azúcares ni a 0,5 Da |
| **C-11 (sube de prioridad)** | Pasar cada candidata por "fragmento mayor" antes de escribir el CSV | 23, 30, 35 | Los sulfatos y glucurónidos son **ácidos fuertes** y los catálogos los guardan muy a menudo como **sal sódica o potásica**, que bajo la métrica es fallo garantizado. Pega justo en la rama de mamífero |
| **C-10 (refinado)** | Al contar identidades hoy inalcanzables por llevar contraión, **contar aparte las que llevan sulfato o glucurónido** | 35 | Dice si la fuga está concentrada en los conjugados |
| **A-1** | Enriquecimiento de grupos ácidos (sulfato, glucurónido, carboxilo) entre las moléculas que **solo** tienen espectros en modo negativo, en `np-examples` y en train | 35 | Si existe, el modo de ionización es una pista gratis sobre el grupo funcional, utilizable para reordenar |

## Añadido 15:00 UTC / 10:00 Perú — rondas 36 y 37

| Id | Qué | Ronda | Decide |
|---|---|---|---|
| **V-2** | Correr **`herramientas/validar_envio.py`** antes de cualquier envío. Implementa todas las validaciones del scorer oficial y audita los puestos muertos con su posición. Sale con código 1 si hay FATAL | 36 | Red de seguridad: impide perder la medalla por un error de formato, y mide dónde se desperdician puestos. Probado contra un caso sintético con los seis fallos |
| **F-1** | **Medir en cuántas moléculas difieren dos `submission.csv`** (diff de la primera candidata por fila) y usar eso para elegir los dos finales | 37 | Kaggle se queda con el mejor de los dos en el privado, así que lo que cuenta es E[max]. Dos finales idénticos valen **+0,0000**; dos igual de buenos y completamente distintos valen **+0,0160**, el número más alto de todas estas rondas. Un segundo final **peor** lo destruye: con 5 puntos menos de acierto en cabeza, el +0,0160 cae a +0,0021 |
| **F-2** | Pareja recomendada: **A** = el mejor actual más los arreglos que no pueden perder (C-13, C-11, C-1/C-2, V-1); **B** = el más **divergente** con puntaje público parecido, no el segundo mejor del público | 37 | Entre un B que cambia 200 moléculas y saca 0,003 menos, y uno que cambia 20 y saca lo mismo, gana el primero: 0,003 está dentro del ruido y la divergencia es real |
