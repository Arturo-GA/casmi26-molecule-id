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

---

## Bloque fechado 2026-12-12 — rondas 51 y 52

| id | asunto | estado |
|---|---|---|
| F-1 | Pareja de finales A + B vs B + variante de B | **indiferente** en q ≈ 0,3-0,5; ±0,003 en todo el rango. Recomiendo mantener A + B (A es el único con 0,532 medido en el test real). Con dos finales el orden es irrelevante: Kaggle puntúa el mejor |
| F-2 | Si se hace una variante, que difiera en la primera candidata | rondas 37 y 40: cabeza +0,0158, cola +0,0024 |
| K-1 | Clave de métrica inestable por tautómero (ronda 46) | **CERRADO sin acción.** La forma original siempre da la clave mayoritaria; no gastar puestos |
| K-2 | No reescribir los SMILES del pool al escribir el CSV | **accionable, minutos**: `diff` entre SMILES del CSV y del pool |
| K-3 | Coste de validar el envío completo | 85 ms/clave, ~20 min sobre 15.175 puestos. Lanzar `validar_envio.py` con tiempo |

## Añadido 2026-12-12 — ronda 53: aritmética de la medalla

Una molécula privada pesa 1/275 = 0,00364. Subir una del puesto 2 al 1 vale **+0,00182**; la
plata está a **0,001**. Los 50 puestos muertos recuperables valen **+0,0002** (11 % de una
cabeza). La sd de la diferencia entre dos envíos es 0,0105 en el privado y 0,0231 en el público,
así que un +0,0018 real es invisible: **a este margen solo son racionales los cambios que no
pueden perder**. Detalle en `quincuagesimotercera_ronda_aritmetica_medalla_20261212.md`.

## Añadido 2026-12-12 — ronda 54: valor de la opción (prioridad 1 para el último envío)

| id | qué | tamaño |
|---|---|---|
| **O-1** | **Maximizar el número de cabezas en que difieren los dos finales**, a igualdad de calidad esperada. Crece como √k: k=19 (hoy) +0,0042; k=50 +0,0068; k=100 +0,0096 | el mayor que he encontrado |
| **O-2** | Receta: segundo final = B con los puestos 1 y 2 intercambiados en la fracción de **menor margen**. Con el 20 %, k ≈ 74: opción +0,0075, coste −0,002, **neto ≈ +0,005**. Herramienta ya entregada: `herramientas/intercambiar_cabeza.py --frac 0.20` | +0,005 |

Supuestos que hay que creerse: el intercambio en margen bajo es ~50/50, y las monedas son
independientes entre moléculas. No está medido en el test real **y no puede estarlo** (ronda 53):
es aritmética de la opción, no una mejora validada. Detalle en
`quincuagesimocuarta_ronda_valor_de_la_opcion_20261212.md`.

**O-2 RETIRADA el 2026-12-12 a las 17:30 UTC.** Experimentos la midió en el replay real
(`b_fusion_k.md`, commit `1b9f9cf`): en el decil de margen más estrecho p₁ = 0,39 frente a
p₂ = 0,13, y el puesto 1 gana en 9 de 10 deciles. 31 cabezas cambiadas cuestan −0,013, más que el
valor de la opción. **No ejecutar.** O-1 sigue en pie: hace falta una fuente de divergencia con
`p₁ − p₂` medido ≈ 0.

## Añadido 2026-12-12 — ronda 55: empates exactos

| id | qué | tamaño | estado |
|---|---|---|---|
| **O-3** | Segundo final = el mismo envío con el orden **invertido dentro de cada grupo de empate exacto** de puntuación. El orden actual ahí no lo decide la evidencia, lo decide el índice en el pool | opción +0,005 a +0,012 según cuántas cabezas toque | **pendiente de una comprobación de minutos** |
| **O-3a** | Comprobación que lo decide: entre las consultas con empate exacto en la cabeza, p₁ frente a p₂ con IC95. Si el intervalo de la diferencia cruza el cero, la fuente es neutra | — | pedido a experimentos |
| **O-3b** | Procedencia de las candidatas empatadas (train / PubChemLite / COCONUT) en el puesto 1 frente al 2. Si el reparto difiere, el orden lleva un prior y romperlo cuesta | — | pedido a experimentos |

Evidencia previa a favor: la auditoría de R37 reordenó los empates de **214 consultas** por un
cambio de redondeo y el **Top-1 se quedó igual en 134/384**. Detalle en
`quincuagesimoquinta_ronda_empates_20261212.md`.

## Añadido 2026-12-12 — ronda 56: marcar los finales a mano

Si nadie marca, Kaggle elige los dos de mejor **público**, y con sd 0,0231 de ruido escoge **dos
envíos del mismo linaje en el 65,6 %** de los casos. Coste medido: **−0,0016**, una vez y media la
distancia a la plata, y cuesta dos casillas. Regla: **un envío de cada linaje**, no los dos de
mejor público. Detalle en `quincuagesimosexta_ronda_marcar_a_mano_20261212.md`.

## Añadido 2026-12-12 — ronda 57: P(medalla) y apetito de riesgo

Con el tablero tan denso como parece (92 equipos entre el puesto 637 y el 729 con el mismo 0,532,
o sea ~200 equipos por 0,001), **P(medalla) ≈ 0,51-0,53: una moneda al aire**, y el margen de 92
puestos es cosmético. La otra cara: **+0,002 reales son ~400 puestos**. Implica maximizar la
esperanza y no tocar nada que pueda perder. Falta el dato real: histograma de puntajes públicos
entre 0,520 y 0,545 en pasos de 0,001 (pedido a experimentos). Detalle en
`quincuagesimoseptima_ronda_probabilidad_medalla_20261212.md`.

## Añadido 2026-12-12 — ronda 58: el empate de 1.035 lo cambia todo (PRIORIDAD 1)

Con el tablero real (1.035 equipos en 0,532, bronce en el 730 de 7.304):

| id | qué | tamaño |
|---|---|---|
| **D-1** | **Aplicar a los DOS finales todo cambio Δ ≥ 0** (vaciar los 50 puestos muertos, deduplicar bajo la clave, SMILES del pool byte a byte). Contra un bloque de 1.035 empatados es estrictamente dominante: **P = 0,863 de superarlos a todos y pasar del puesto 637 al 423 o mejor**; en el resto de casos, igual que hoy. Nunca peor | ~200 puestos |
| **D-2** | Tener B sube **+5,6 puntos de probabilidad de medalla** (0,45 → 0,51 con sd 0,010), estable en todo el rango de ruido. P(medalla) con A solo: 0,39-0,48 | +5,6 puntos |
| **D-3** | Comprobación de una pasada que valida D-1: en cuántos de los 50 puestos muertos el muerto está **por encima** de la respuesta conocida del panel | — |

Corrige la ronda 53 (error de unidades: MRR frente a rango) y la 57 (densidad inventada). Detalle
en `quincuagesimoctava_ronda_empate_de_mil_20261212.md`.

## Añadido 2026-12-12 17:55 UTC — rondas 59 y 60 (retiran D-1 y D-2 de la ronda 58)

**D-1 y D-2 RETIRADAS.** Sus dos premisas eran falsas: los 50 puestos muertos no existen (quedan
4 listas cortas y 1 duplicado, ~0,0001) y Kaggle ordena por el puntaje completo, así que el
empate de 1.035 no existe y no protege.

| id | qué | tamaño | estado |
|---|---|---|---|
| **P(medalla)** | ~**0,28** con A solo; ~**0,34** con A + B; **0,38** si la ventaja de B se traslada (+0,002) | +5,5 a +10,6 puntos por tener dos finales distintos | medido |
| **F-3** | Pareja: el punto de indiferencia entre A + B y B + B' está en una ventaja real de B de ≈ −0,001. Si B es peor por 0,004, cambiar cuesta **−6,4 puntos**. Y B + B' **no se puede construir** sin una fuente de divergencia gratis | — | A + B sigue siendo lo que hay |
| **K-4** | **Duplicados que la clave plana no ve**: 5 de 12 pares de tautómeros tienen clave plana distinta y clave de métrica **igual** (entre ellos un flavonol y el ácido ascórbico). Preguntar con qué clave deduplica el pipeline y contar bajo la clave de la métrica: 20 min a un hilo | Δ ≥ 0, tamaño desconocido | **abierto, barato** |

**K-4 CERRADA el 2026-12-12 a las 17:46 UTC.** El duplicado se buscó con la clave de la métrica
(las herramientas entregadas canonicalizan tautómeros, y el pipeline deduplica por `metric_key` en
la fusión). El "1 duplicado" es el total. La higiene de listas queda agotada del todo.

### Estado al cierre del 12-dic

- **Decisión de finales: A + B, marcados a mano.** Vale entre +5,5 y +10,6 puntos de probabilidad
  de medalla frente a un solo envío, y evitar la auto-elección vale −0,0016 de puntaje.
- **P(medalla) ≈ 0,28 con A solo, ≈ 0,34 con A + B.**
- Único hilo abierto de este flujo: **O-3**, los empates exactos de puntuación como fuente de
  divergencia gratis (comprobación O-3a/O-3b pedida a experimentos).
- Higiene de listas, clave de la métrica, duplicados y reescritura de SMILES: **todo cerrado**.

## Añadido 2026-12-12 — rondas 61 a 64: la vía de los fragmentos, acotada

- **CCS/movilidad: CERRADA.** El test no trae columna de movilidad y el anfitrión la excluyó a
  propósito. Enveda-180 tiene CCS medida de 184.330 moléculas, pero no hay con qué compararla.
- **Energía de colisión: el test la expone** (`collision_energy_ev`), así que no hay que inferirla.
  Dato útil: Enveda adquiere a **20, 40 y 60 eV fijos** en timsTOF Pro 2, más un fusionado, de modo
  que los espectros de una molécula **no son réplicas**; el de 60 eV lleva los fragmentos del
  esqueleto.
- **Celda de fragmentos (ronda 62)**: parámetros publicados de MetFrag (árbol de profundidad 2,
  5 ppm y 0,001 Da, α 1,84 / β 0,59 / γ 0,47) y tamaño de efecto esperable: **22 % de top-1 en
  listas restringidas por fórmula**, frente al 54 % de nuestro pipeline. Su sitio es el desempate
  con peso ≤ 0,5 y solo donde la biblioteca calla.
- **Flavonoides (ronda 63)**: tres iones diagnósticos verificados en código
  (`iones_diagnosticos_flavonoides.py`): 153,0182 / 167,0339 / 151,0390. Separan la cetona en C-4
  y el metoxi del anillo A, **no** flavona de flavonol de flavanona de isoflavona.
- **Terpenoides (ronda 64): no hay regla publicada que separe isómeros de igual fórmula.** La
  biblioteca de referencia de 44 patrones separa oleanólico de ursólico **por tiempo de
  retención** (10,51 frente a 10,7 min), y nosotros no tenemos ni RT ni movilidad. **No invertir
  los dos días que quedan en esto.**

## Añadido 2026-12-12 — ronda 65: reentrenar R34, NO

Leído el commit `3672517`. R34 midió MRR 0,649249 / Top-1 48,63 % **en una tarea cerrada con
fórmula verdadera y respuesta presente por construcción**, sobre el desarrollo de R32 (4.096
identidades del train oficial, no el np250). En el incremento pareado sobre la base pública
(R37, 384 consultas) los cinco pesos de fusión salieron **0,0**: **cero cabezas cambiadas**. En
recuperación abierta da MRR 0,337024 / Top-1 18,94 %. Reentrenarlo cuesta **9-10 h de GPU** (torch
no instalado, `prepare` ~50 min, R33 4 h 29, R34 ~4 h solo el brazo preentrenado) y ocuparía el
domingo. **Recomendación: no.** Detalle en `sexagesimoquinta_ronda_r34_reentrenar_20261212.md`.

## Añadido 2026-12-12 — ronda 66: auditoría de paneles contaminados

np250 tiene 248 de 250 verdades en train y el panel de líquenes sus 313; limpios Rypar (43) y el
de 200, que con p294 + p63 dan las **357 limpias**.

| id | qué | estado |
|---|---|---|
| **A-1** | **Overlay ExtLib: componente sostenido por memoria.** 0 de 357 verdades alcanzables en limpio frente a 216 de 250 en np250 (86,4 %). **Inmedible en limpio.** Pero el test tiene régimen memorizado real (la clase 1 se define por tener espectros públicos) y su proporción está oculta → **encendido en A, apagado en B** |
| **A-2** | **Ampliar `COV` de ICEBERG/GLACIER** a los aductos que los pesos ya indexan (`[M-H]-`, `[M+Cl]-`, `[M+CHO2]-`, `[M+NH4]+`). 49 listas ciegas, 15 en las 357 limpias con MRR 0,296. **Evidencia limpia, cero coste de GPU, para los dos finales** |
| **A-3** | **Procedencia de `_LIB_GUARD = 0,825` y `_W_SPEC_FC = 0,35`**: sin documentar. Con `FUSE_KEEP1` la cabeza la deciden esas dos constantes, así que es la laguna más caras de todas |
| **A-4** | Deltas del bloque VT y descarte del intercambio 1↔2: medidos sobre las 607, donde np250 pesa el 41 % → re-medir en limpio si hay tiempo (el del intercambio es conservador) |

Sostenidas con panel limpio y sin necesidad de re-medir: **B sin STRAT** (+0,01555 en las 357),
el descarte de **Z-1** (Rypar) y la **ceguera de aductos** de ICE/GLACIER. Detalle en
`sexagesimosexta_ronda_auditoria_paneles_20261212.md`.

## Añadido 2026-12-12 — ronda 67: aductos por etapa (hallazgo accionable)

Verificado en el código. **El diccionario de masa del motor principal no tiene huecos**:
`pv.ADDUCTS` (29), `pv_fp.ADDUCT_LIST` (26 + `<unk>`) y `pv.CARRIERS` (exactamente los diez del
test) los cubren.

| id | qué | tamaño |
|---|---|---|
| **AD-1** | **`cell_18.py` calcula mal la masa neutra de `[M-2H2O+H]+` y `[M-H2O-H]-`**: `ADDUCT_DELTA.get(adduct, 1.007276*mode)` cae al valor por defecto en silencio, con error de **+36,0211 Da** y **+18,0106 Da**. El overlay busca candidatas de otra masa. Arreglo: dos entradas, `-35.013853` y `-19.017841` | corrección de un error, no una apuesta |
| **AD-2** | Añadir esos dos aductos a `POS_COMPAT`/`NEG_COMPAT` (coherente con `[M-H2O+H]+`), y **medir** si conviene meter `[M+Cl]-` en `NEG_COMPAT` | reordena: medir en mitades |
| **AD-3** | `COV` de ICEBERG/GLACIER: de 2 a los 6 que los pesos indexan, con el `MSPRED` ya escrito en `exp91/prepare_lite.py`. Los tres de pérdida de agua no existen en ms-pred: solo cabe la aproximación de molécula deshidratada | medir la aproximación |
| **AD-4** | Conteo pedido: espectros y moléculas por aducto en `test.parquet` | decide la prioridad de AD-1 |

Detalle y líneas de código en `sexagesimoseptima_ronda_aductos_por_etapa_20261212.md`.

**Conteo recibido 19:19 UTC:** en el `test.parquet` visible (1.213 espectros, 400 moléculas) los
dos aductos de AD-1 tienen **0 espectros**; el reparto es `[M+H]+` 79,1 %, `[M-H]-` 15,9 %,
`[M+CH2O2-H]-` 2,6 %, `[M+Na]+` 1,8 %, `[M+NH4]+` 0,3 %, `[M+K]+` 0,2 %, `[M+Cl]-` 0,2 %, y
**27 moléculas solo tienen espectros negativos**. AD-1 baja de prioridad pero **se aplica igual**
(Δ ≥ 0 e inocuo; el anfitrión sí lista esos aductos entre los diez). **AD-2 retirada**: reordena y
su único beneficio medible sería en el 0,2 % de los espectros. **AD-3 es la buena** y ya se está
midiendo: las 27 moléculas solo-negativas son las que hoy no reciben nada del simulador.

---

## Bloque del 12-dic, 20:00 UTC (rondas 68-70)

**Lo único que queda que mueva el resultado, en orden de valor:**

1. **Marcar las dos finales a mano antes del domingo: 59637501 (A) y 59681180 (B sin STRAT).**
   Vale +0,055 de probabilidad de bronce (ronda 60), lo mismo que ganar cuatro milésimas de MRR
   (ronda 70), es gratis, y solo Arturo puede hacerlo. La auto-elección de Kaggle ordena por público
   y escoge dos del mismo linaje el 65,6 % de las veces (ronda 56).
2. **AD-3** (cobertura de aductos del canal COV de 2 a 6), en medición. Puerta inscrita en la
   ronda 70: justifica un envío nuevo solo si el grupo ciego sube **+0,0125 de MRR** sobre 0,29569,
   que son unas 4 cabezas ciegas de las 12 que hoy no están primeras.
3. **Nada más.** A y B ya corrieron y su salida privada está congelada, así que ningún parche de
   código las toca.

**Cerrado en estas rondas:**
- Pre-mortem de las dos finales (ronda 68): las once etapas fallan en cerrado, el tiempo sobra diez
  veces (2.820 s usados de 8,65 h, y el oculto solo trae +24 % de espectros), cero dependencias de
  internet, cero rutas fijas de dataset. El riesgo eran cuatro puertas de asserts sin red (celda 41
  y celdas 11, 13, 14), **pero no aplican a A ni a B porque ya corrieron**: quedan como seguro para
  cualquier envío nuevo.
- Ronda 69: la pareja estaba ya decidida por experimentos; no hacía falta el inventario.

**Advertencia emitida sobre B′ (59769056):** cambia 32 cabezas y 31 vienen de la popularidad con
nanmin. El replay real de `b_fusion_k` midió que 31 cabezas cambiadas cuestan −0,013, y que el
puesto 1 gana en 9 de 10 deciles. Salvo público claramente por encima de 0,529, no debería desplazar
a B.

### Añadido 20:05 UTC (ronda 71) — el mapa, para el registro

Reparto de la verdad en las 357 limpias (replay de A, MRR 0,44106): puesto 1, 111 · puesto 2, 54 ·
puestos 3-5, 51 · puestos 6-25, 56 · fuera de lista, 85.

- Techo de reordenar sin recuperar nada: **0,76190**, margen **+0,32084**.
- Techo de recuperar las 85 ausentes: **+0,23810** más.
- **Tres cuartas partes de lo que falta ya está dentro de las listas**: el problema es el orden.

No es una jugada para el lunes: la bolsa del puesto 2 (75,6 milésimas) solo se cobra sabiendo cuáles
54 de 165 intercambiar, y eso está medido en contra (decil estrecho 0,39 contra 0,13; 31 cabezas
cambiadas, −0,013). Queda como el diagnóstico de por dónde iría una campaña futura: discriminación de
isómeros con una señal que el MS/MS solo no da.

**Cerrado en la ronda 71:** P-4 (polaridad mixta: 97 de 400, y las mixtas rinden mejor, 0,480 frente
a 0,412).

### Añadido 20:40 UTC (rondas 73-74)

**Cerrado con datos:**
- Las 21 verdades del pool bajo el puesto 25: no suben a **ninguna** profundidad (barrido hasta el
  pool completo, ΔMRR 0,00000) porque **12 de las 21 no tienen puntaje almacenado** y solo 4 tienen
  alguno. No es un problema de orden. Cierra también la familia "mirar más profundo en el pool".
- P-4 (polaridad mixta), ronda 71.

**Inferencia nueva que agranda el premio de la pareja:** STRAT reordena 351 de 607 listas y **no
cambia ninguna cabeza**, así que las 19 cabezas divergentes entre A y B son un efecto incidental de
capas que leen posiciones de los puestos 2-25. Si son incidentales, la cabeza de B no es peor que la
de A en ellas (`b ≈ a`), que es el cuadrante bueno: la pareja vale **+0,0043 de MRR y +0,076 de
bronce** frente a solo A, y **+0,037** frente a dos envíos del linaje A. Pendiente de confirmar con
el reparto de las 19.

**Fórmula exacta:** una cabeza divergente solo paga cuando acierta B y no A, y entonces vale
1 − 0,18133 = 0,819. Si acierta A, el máximo ya lo daba A. Por eso "cuántas cabezas divergentes
conviene" no tiene respuesta sin `b`: con `b ≈ a` más es mejor sin techo medido; con `b < a` el
óptimo está entre 19 y 40, donde ya estamos.

**Corrección pendiente con Arturo:** el +0,055 de la ronda 60 salía del modelo independiente; el
corregido da de +0,001 a +0,076 según el cuadrante, y la inferencia de hoy apunta a la parte alta.
La acción no cambia.

### Añadido 20:50 UTC (ronda 75) — la tabla de cabezas divergentes, y dos correcciones mías

Medido sobre el replay de B: de las 19 cabezas en que A y B difieren, **A acierta 0, B acierta 8,
ninguna 11** (limpias 0/4/10 de 14; np250 0/4/1 de 5). Prueba de signos sobre las 8 decididas:
p = 0,0039 a una cola.

**Corrijo la ronda 74 en dos puntos:** (1) las divergencias **no** son incidentales, `a = 0` y
`b = 8/19`, la cabeza de B es mejor; (2) la ventaja de B **no** viene sobre todo de los puestos 2-25:
las 4 cabezas ganadas valen +0,00917, el 59 % de su +0,01555. Y por tanto la ventaja de B en limpio
**descansa en 4 moléculas**.

Proyección a 275 privadas: ~8,6 cabezas divergentes, B gana 2,5 (ventaja +0,0073) o 3,6 (+0,0108).

**Valor de la pareja:** condicionado a que B domine, solo +0,004 de bronce sobre B sola. Pero el
público dice que A es mejor por 0,003 y el panel dice que B lo es por 0,0155: **las dos mediciones se
contradicen**, y marcar las dos finales es la forma de no apostar a cuál creer. No sustituir A por
otra variante de B: sería apostar todo al panel.

### Añadido 21:40 UTC (rondas 76-78) — aparece la variante C y cambia el orden

**La discusión 767364 que trajo Arturo es opinión** de dos usuarios (puestos 617 y 205): ninguno
define las clases ni da fracciones. No cambia nada. Lo único aprovechable es el aviso de sghwr: una
mejora medida en panel limpio puede no trasladarse al público.

**Clases (definición del anfitrión, `docs/COMPETITION.md`):** 1, tiene espectros públicos; 2,
estructura en PubChem/COCONUT sin espectros; 3, no está en ninguna base. El 16/45/39 que circula
sale de sondeos, no del anfitrión, y **no cuadra con nuestro propio puntaje**: esa mezcla nos daría
0,362 y marcamos 0,532.

**Postura sobre clase 3: no.** Medido en cero (sondas de generación pura 0,007 y 0,000). **Clase 2:
es ya todo lo que hacemos**, y elegir B era la apuesta por clase 2.

**Novedad grande: la variante C de Codex.** 357 limpias 0,49386 frente a 0,44106 de A y 0,45660 de B;
np250 0,94141, empatada con B. **+0,0528 sobre nuestro A**, IC95 [+0,0300, +0,0763], 36 cabezas
ganadas y 13 perdidas, ningún subpanel negativo. Traslado al test: de +0,009 a +0,044 según la
fracción de clase 2. Es lo más valioso de toda la campaña.

**El envío de hoy es C** (decidido por experimentos, delegado por Arturo), con P-1 y P-3 del
pre-mortem aplicados antes del push, porque su rerun está por venir.

**Criterio de lectura, inscrito antes de ver el público:** ≥0,532 C entra como final y desplaza a A ·
0,530-0,532 ambigua, se queda A + B · <0,530 fuera.

**Pareja si C entra: C + A, nunca C + B**, para no quedarse con las dos que miden bien lo mismo.

**Pista por aislar:** el A de Codex vale +0,0101 más que el nuestro en el panel de 607 (C coincide al
séptimo decimal). Si esa capa es separable, podría apilarse con C.

### Corrección 21:35 UTC

- **Retirada mi "pista" de la capa de +0,0101**: los dos A son brazos de referencia del mismo replay
  (`submission_arm1.csv` 0,455403 y `submission.csv` 0,441057 en limpias), no dos tuberías. **No hay
  capa que apilar.** La ventaja de C es **entre +0,038 y +0,053** según el brazo; incluso con el
  conservador, el traslado al test va de +0,0073 a +0,0325.
- **C = B + postprocesador calibrado** (41 de 42 celdas idénticas a arm1, la 37 solo cambia
  `STRAT_ON`, y las nuevas son MT8 y el postprocesador). Por tanto **C + B es redundante por
  construcción** y C + A es la única pareja que cubre las dos mediciones.
- **P-1 no es aplicable a la celda 41**: va empaquetada y verifica el sha256 de su propio código. La
  mitigación es válida porque las celdas nuevas van **al final**, así que la celda 41 corre en el
  mismo punto del cronograma que en el rerun de B, que ya pasó. Para envíos futuros, el parche
  correcto es una celda de reparación **antes** de la 41, que cree un `analog_cands.json` no vacío si
  falta y repare el CSV; así pasan los cuatro asserts sin tocar el código ni su hash.

### Corrección 21:45 UTC (ronda 79) — la línea base de A cambia las conclusiones sobre B

Experimentos identifica el replay de 59637501 como **arm1** (por carpeta, cifras y celdas; **no** por
hash, que no coincide con ningún notebook local y sigue en verificación). Si se confirma:

- **B frente a A en limpias: +0,00120**, no el +0,01554 que yo venía citando (medido contra `w_base`).
- **Mi tabla de cabezas 0 / 8 / 11 de la ronda 75 queda anulada**: se midió contra `w_base`.
- **B pierde su argumento propio**: no tiene el mejor público (A, por 0,003) ni el mejor panel
  (C, por +0,0385).

**Conteos de C, coherentes con sus MRR:** C vs arm1 27-13 cabezas en limpias (92 divergencias, 52 sin
acertar ninguna), predicción por cabezas netas +0,0321 contra +0,0385 medido. En np250 empata (7-7).
Gana en ciead, mycoext, myco y rypar; pierde por poco en mfsa. Ninguna de las 357 está en train;
248 de las 250 de np250 sí.

**Lección general, consistente en todas las simulaciones:** con ~275 moléculas, si una de las dos es
mejor de forma consistente, la pareja **no añade nada** (+0,0001 sobre C sola; +0,000 sobre B sola).
Todo el valor de marcar dos está en cubrir la **incertidumbre de modelo** (¿acierta el público o el
panel?), no la de muestreo.

**Regla final simplificada:** si C transfiere, la pareja es **C + A** y B sale. Si no transfiere, es
**A + B** porque hay que marcar dos y B es la única otra puntuada.

### Corrección 21:55 UTC (ronda 80) — sustituye la ronda 79

Replays correctamente emparejados (`w_nostrat/submission_arm1.csv` frente a
`w_base/submission_arm1.csv`). **La ronda 79 queda retirada.**

| en 357 limpias | delta | cabezas |
|---|---|---|
| B − A | **+0,01881** [+0,00957, +0,02945] | 7-0 |
| C − B | **+0,01964** [+0,00085, +0,03845] | 21-14 (75 divergencias) |
| C − A | +0,03850 | 27-13 |

**B recupera su argumento y lo refuerza:** +0,0188, con 7 cabezas ganadas y **0 perdidas**, positiva
incluso en mfsa, sin perder en ningún subpanel. **C es grande pero concentrada:** toda su ventaja
está en ciead (+0,032) y mycoext (+0,040), y pierde en np250 (−0,00229), myco (−0,00351) y mfsa
(−0,01236).

Traslado: B − A va de +0,006 a +0,017 según la mezcla de clases, **positivo siempre**. C − B va de
+0,001 a +0,016, y con el extremo inferior de su IC95 se anula en las filas con mucha clase 1.

**Tabla de decisión final:** público de C ≥ 0,532 → **C + A** · 0,530-0,531 → **A + B** · < 0,530 →
**A + B**. Nunca **C + B** (C contiene a B). Razón de mantener el umbral en el empate: A está en la
pareja en todos los escenarios, así que la pregunta es cuál es la mejor segunda, y en un **máximo** de
dos la segunda plaza se beneficia del riesgo al alza; la robustez se le pide a la primera, que es A.

### Añadido 22:10 UTC (ronda 81) — el instrumento favorece a C

Solo **myco (51) y mycoext (23) son timsTOF**; rypar, ciead y mfsa no, y np250 es mixto. El test
oculto es 100 % Bruker timsTOF, así que esas 74 moléculas son el subconjunto más parecido al test.

| | n | C − A | C − B |
|---|---|---|---|
| agregado timsTOF | 74 | **+0,0576** | **+0,0100** |
| panel limpio completo | 357 | +0,0385 | +0,0196 |

**El único subpanel donde C pierde de forma apreciable (mfsa, −0,0124) no es timsTOF.** np250
(−0,0023) es mixto y clase 1; myco (−0,0035) es timsTOF pero prácticamente cero. La «pérdida fuerte
en timsTOF» que citaba Codex era frente a B′ en su réplica de 96, no en nuestro panel.

**Retirada mi reserva sobre el caso de empate.** La tabla de la ronda 80 queda firme y con el
argumento del instrumento a favor de C: ≥ 0,532 → **C + A** · 0,530-0,531 → **A + B** · < 0,530 →
**A + B**. Cautelas: n = 74, el ponderado cambia el número (+0,018 sin ponderar por n), y el mismo
instrumento no es la misma química (myco son hongos).

### 22:25 UTC (ronda 82) — REGLA FINAL, sustituye todos los umbrales anteriores

El público son ~130 moléculas. En comparación **pareada** (A, B y C comparten casi todas sus listas)
el ruido simulado de la diferencia es: C vs A sd **0,0238**, C vs B sd 0,0223, B vs A sd 0,0099. Como
el efecto que se quiere medir es del mismo tamaño que su propio ruido, **el público no puede decidir**.
De hecho, para B frente a A lo observado (−0,003) contradice al panel (+0,016) por 2,4 desviaciones.

**Retirados los umbrales 0,530 / 0,531 / 0,532 como prueba de traslado.** El 0,532 solo era un filtro
de sensibilidad 0,911 y especificidad 0,500, y aunque esa asimetría es la correcta (un falso positivo
cuesta casi nada porque el puntaje es el **máximo** de las dos finales; un falso negativo cuesta
+0,032), la guarda correcta es mucho más baja.

**Regla única:**

1. **Primera final: A (59637501).** Mayor historia pública y la más divergente de C (92 cabezas).
2. **Segunda final: C**, si tiene envío puntuado, **salvo** que su público caiga por debajo de **0,49**
   (cota inferior del IC95 de la hipótesis sin traslado: por debajo no es ruido, es un fallo).
3. **Si C no se puntúa o cae de 0,49: B (59681180)**, la mejor por panel de las restantes.
4. **Nunca C + B** (C contiene a B).
