# Plata en CASMI 2026: dónde falla la base, qué es la clase 3 y qué hacer (6-nov-2026)

**Procedencia.** Todo lo de este informe lo hizo **Claude Opus 5.5** el 6-nov: los 4 lectores (historia, criterios de R16–R20, foro, estado del arte), el curador, los 26 analistas ciegos (uno por caso), las dos pruebas en CPU, la auditoría de ceguera y la síntesis.

**Materiales:**
- Prueba a ciegas: `experiments/claude_ciego_clase3_20261106/` (PROTOCOL, RESULTS, predicciones congeladas, auditoría).
- Prueba de la regla de aminoácidos: `experiments/claude_conjugados_aa_20261106/`.
- Lectores: `lectura/*.md`. Hilos del foro descargados en solo lectura: `foro/`.

**Etiquetas:** HECHO = medido o leído en la fuente citada. INFERENCIA = deducción.

---

## 0. Para Arturo, en un minuto

1. **El mayor riesgo para la medalla es de reglas, no de modelo.**
   - El anfitrión puede retirar del LB, «sin importar el puesto», los envíos con pesos o intermedios no reproducibles.
   - El 5-nov señaló como violación el dataset de Gluzdov que **monta nuestro 0.480**.
   - Si lo aplica al cierre, el montón de copias de 0.477–0.482 puede caer, y una entrega fuerte y **reproducible** valdría más que cualquier +0.01.
   - Acción 1: auditar y reconstruir lo que haga falta.
2. **La base falla donde todos fallan** (R10, 512 externas):
   - productos naturales conocidos: 65 % en primer puesto;
   - moléculas solo en PubChem: 31 %;
   - tipo clase 3 (ni PubChem ni COCONUT): **11 % en primer puesto, 22 % en el top 25**.
3. **La clase 3 se puede reconocer, y alcanzarla es posible.**
   - Prueba a ciegas: el analista marcó «probable clase 3» en los 14 casos que lo eran, y solo en 3 de los 12 que no.
   - Eligió la fórmula correcta en 21 de 26 casos.
   - En la clase 3 que la base no alcanza, generó la estructura exacta en 3 de 12 (puestos 4–8). Junto con una regla automática nueva, se alcanzan **9 de 12**. La base: 0.
4. **Por qué la base no llega.** En R10, la mayoría de la clase 3 son conjugados: un núcleo conocido más bloques (aminoácidos) unidos por amida. El generador de la base solo conoce ediciones de química de plantas y **no tiene reglas de aminoácidos**. Una sola regla añadida alcanza 11 de 16 de esos conjugados.
5. **Dónde no hay atajo.** En las moléculas que están en PubChem pero son poco populares, ni el analista acertó (0 de 4). Ampliar PubChem a ciegas no es la vía.
6. **Plan:**
   - (A) entrega reproducible y finales seguras;
   - (B) generador de clase 3 por bloques, con compuerta de novedad y padres del propio test;
   - (C) final B diferenciada, sondas baratas de LB y copiar una base mejor solo si es reproducible.
7. **Te toca decidir o hacer:**
   - autorizar la auditoría con descarga de documentación de datasets y la reconstrucción con GPU;
   - descargar a mano el PDF del preprint MS2Mol (EnvedaDark);
   - definir la política de las dos finales.

---

## 1. Reproducibilidad: el riesgo que puede decidir la medalla

**HECHO, palabras del anfitrión** (copias en `foro/`):
- 748882 c.3545819, 27-oct: «We reserve the right to remove submissions that are not reproducible from the leaderboard, regardless of ranking, which would affect the final leaderboard and medal eligibility».
- 753662 c.3547273, 30-oct, aclarado el 4-nov: los datasets ya construidos se aceptan si son libres y abiertos, «Intermediates also need to be reproducible. All solutions need to be fully provenanced to their data».
- 754610 c.3550242, 5-nov: el envío final debe ser reproducible de punta a punta: «Yes».
- 748882 c.3538755: los pesos de terceros que no se puedan reproducir con su código y datos permitidos «are not allowed».
- 754292 c.3550245, 5-nov:
  - Contexto: el 0.477 monta `dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets`, con copias de `prvsiyan/casmi26-ranker-features` y `megayak/casmi26-simulated-ranker-rows`, ambos sin código de generación.
  - Respuesta del anfitrión: usar un intermedio no reproducible «would be in violation».
- 3542226: se acepta si el código original y los datos se publican antes del final. Envíos no seleccionados con datos no elegibles usados «a sabiendas» pueden afectar la elegibilidad.
- Sin respuesta (753502): si solo una de las dos finales es reproducible, ¿cuenta esa?

**HECHO, nuestro 0.480:** `kernel-metadata.json` monta ese dataset de Gluzdov. La lista de archivos, leída en solo lectura, incluye:
- `casmi26-fp-models-v2/*.pt` y `casmi26-fpnet-full1/fpnet_full1.pt`;
- GLACIER y estructuras ChEBI/LMSD.

Además usa la salida del kernel de bgunshui, cuyo código es público. ahmedberatozer publicó el 19-oct `casmi26-training-code` (MIT) para varios pesos del motor 1, pero según el hilo hay scripts editados después del entrenamiento y logs que faltan.

**INFERENCIA:**
- El riesgo es real para todo el linaje público de 0.465 a 0.482, cientos de equipos.
- Si el anfitrión depura, la línea de plata del privado se reordena y premia a quien tenga una entrega fuerte que pase la auditoría.
- Si no depura, ser reproducibles no cuesta puntos.
- Es la asimetría más favorable que tenemos.

## 2. Dónde falla la base (R10: 512 moléculas externas, corrida 0.479)

| Grupo | n | 1.º | en el top 25 | fuera del catálogo de la base |
|---|---|---|---|---|
| Todas | 512 | 35.7 % | 66.4 % | 26.0 % |
| En PubChem y COCONUT | 78 | **65.4 %** | **98.7 %** | 0 % |
| Solo en PubChem | 403 | 31.3 % | 62.8 % | 27.8 % |
| Ni PubChem ni COCONUT (tipo clase 3) | 27 | **11.1 %** | **22.2 %** | 77.8 % |
| Conjugados esteroide–aminoácido | 20 | **0 %** | 20 % | 80 % |
| Esteroides | 38 | 13.2 % | 50 % | 44.7 % |
| Alcaloides | 65 | 55.4 % | 86.2 % | 12.3 % |
| Solo [M+NH4]+ / solo [M+Na]+ | 34 / 24 | 8.8 / 12.5 % | 26.5 / 29.2 % | 67.6 / 58.3 % |
| Solo [M+H]+ | 312 | 35.9 % | 65.4 % | 26.6 % |

**Lectura:**
- La base es fuerte en lo conocido y débil en lo nuevo o poco popular.
- En [M+NH4]+ y [M+Na]+ casi siempre tiene la fórmula correcta (falta en 1 de 34 casos) y la respuesta está en PubChem dentro de la ventana (27 de 34). Pero su motor de PubChem solo la recupera en 5 de 34 casos.
- Es un problema de profundidad entre isómeros, no de aductos.
- Bull (foro 748524): insertar candidatas de PubChem bajó su LB de 0.295 a 0.288; en el test hay pocas moléculas «solo en PubChem».
- **INFERENCIA:** el margen diferencial está en la clase 3 y en el orden entre isómeros, no en ampliar PubChem.

## 3. Clase 3: qué es y cómo reconocerla

**Oficial:**
- Ausente de PubChem y de COCONUT (742274, 748552).
- Dominio: productos naturales de plantas, mamíferos y microbios, confirmados o hipotéticos, análogos y sintéticos plausibles.
- Presente en el público y en el privado (748882).
- El reparto no es oficial: 16/45/39 % sale de sondear el LB.
- El anfitrión permite procesar en conjunto los espectros del test (752297, 751373).

**Probable origen:** el preprint MS2Mol de Enveda describe «EnvedaDark», 226 productos naturales ausentes de las bases, medidos en timsTOF Pro 2. No está publicado (754732). ChemRxiv bloquea la descarga automática y no la voy a saltar. **Arturo:** descarga el PDF a mano; su composición por familias dice qué reglas necesita el generador.

**R10 (HECHO):**
- De las 27 respuestas tipo clase 3, **16 son conjugados de ácido biliar con 1–2 aminoácidos**, de bibliotecas de «metabolómica inversa» (Nature 2024: sintetizar conjugados y buscarlos en datos públicos).
- 3 o 4 son amidas de indol o triptófano; el resto son complejos metálicos, B, Si o sales.
- Train contiene **384** conjugados esteroide–aminoácido. El vecino más parecido suele estar en train (Tanimoto 0.82–0.94) y difiere en **un residuo**: Pro, Ser, Glu, Gln o Leu/Ile.

**Por qué la base no llega (HECHO):**
- El generador de clase 3 (`fe_v4/derive6.py`) tiene ~70 ediciones de química de plantas: hidroxilo, metilo, acetilo, azúcares, fenólicos, prenilo, sulfato, halógenos.
- No tiene aminoácidos por amida, ni N-acilos, ni ésteres de ácidos grasos.
- R67B ya lo insinuaba: 59 de 120 padres sin ninguna edición compatible y 6 de 20 consultas sin propuestas.

**Regla nueva (CLAUDE-CONJ-AA, CPU 10 min, productos congelados antes de evaluar).** «Añadir o cambiar un aminoácido por amida» sobre ácidos de train:
- alcanza la respuesta en **11 de 16** conjugados tipo clase 3 con padres compatibles por masa;
- con la compuerta espectral simple, en 4 de 16 (2 en primer puesto);
- dispara en el 13 % de las moléculas no conjugadas (candidatas falsas), así que sin compuerta dañaría.

**Foro y literatura:**
- Nadie muestra una ganancia de clase 3 en el LB: derivados ±O/±CH2/±hexosa 0.337 → 0.335; generación sin compuerta −0.010; inserción sin reordenar 0.464 → 0.465.
- Kino Lutor (750241): 100 de 130 moléculas alcanzables con buenos padres, pero 7 de 130 en primer puesto.
- El de novo genérico no sirve: el mejor top-1 en MassSpecGym es 9 % con la fórmula dada.
- Lo que funciona en la literatura son las bibliotecas combinatorias por familia: MFSA, 76 % en primer puesto en 58 estándares con 1.21 M aglicona × acilo; PlantMAT; MetDNA3; NAP.
- En enveda-np-examples, el 34 % de las moléculas tiene un «hermano» en el mismo conjunto. Una red molecular dentro del test daría padres del propio test.
- **Aritmética:** para +0.010 en el privado hay que acertar exacto en ~11–14 % de la clase 3 si se inserta en los puestos 3–5. Hoy el foro estima un 2–5 %.

## 4. La prueba a ciegas (la idea central trabajada con Codex)

**Diseño:**
- Panel de 26 moléculas de R10, fijado por hash antes de predecir:
  - 14 tipo clase 3, verificadas contra PubChem por conectividad y por fórmula;
  - 9 fallos de la base de otros tipos;
  - 3 controles.
- Un analista ciego por caso: solo espectro, precursor, aducto e instrumento, más herramientas (fórmulas, subfórmulas, pérdidas, catálogo train+COCONUT, PubChem con popularidad, análogos en los 2.54 M espectros de train, fragmentación) y su criterio químico.
- Nadie sabía el estrato. Las respuestas estuvieron fuera del proyecto hasta congelar.
- Auditoría de 63 transcripciones: 0 accesos indebidos.

| Estrato | n | Analista MRR / 1.º / top 25 | Base 0.479 MRR / 1.º / top 25 |
|---|---|---|---|
| Clase 3 que la base ya tenía en el top 25 | 2 | 1.00 / 2 / 2 | 0.57 / 1 / 2 |
| Clase 3 que la base no alcanza | 12 | 0.04 / 0 / **3** | 0 / 0 / 0 |
| En el top 25 de la base pero mal ordenada | 3 | **1.00 / 3 / 3** | 0.18 / 0 / 3 |
| En el contexto ampliado, fuera del top 25 | 2 | 0.02 / 0 / 1 | 0 / 0 / 0 |
| En PubChem, fuera del catálogo de la base | 4 | 0 / 0 / 0 | 0 / 0 / 0 |
| Controles (la base acierta) | 3 | 1.00 / 3 / 3 | 1.00 / 3 / 3 |
| **Total** | 26 | **0.33 / 8 / 12** | 0.18 / 4 / 8 |

**Qué aprendimos:**
- **La novedad se detecta a ciegas.** El analista marcó «probable clase 3» en 14 de 14 casos que lo eran y en 3 de 12 que no. Habilita una compuerta: generar solo donde haga falta.
- **La fórmula casi siempre sale.**
  - Correcta en 21 de 26 casos; la verdadera estuvo entre las hipótesis en 26 de 26.
  - Fallos típicos: azufre sin patrón isotópico (2 casos).
- **Alcance en la clase 3:**
  - El analista generó la estructura exacta en 3 de 12; la regla automática en 7 de 12. Juntos, **9 de 12**.
  - Fallan por cosas distintas: el analista acertó conjugados en C3 (amina) y la regla, dipéptidos.
  - **El cuello es elegir el padre y el sitio, y ordenar**, no alcanzar.
- **Orden de isómeros:** 3 de 3 en primer puesto donde la base los tenía en los puestos 5–7, con 0 daños en los controles. Con n = 3 no es concluyente; en R23 el mismo tipo de criterio dañó a una base fuerte.
- **Información usada:** reglas de fórmula, subfórmulas, pérdidas, iones diagnósticos, análogos de train, generación y química. La popularidad ayudó en los aciertos de clase 2.
- **Información que faltó:** MS1 isotópico, MS3, otra energía o modo negativo, tiempo de retención y espectros de referencia de los isómeros candidatos.
  - Nada de eso viene en el test.
  - Sustitutos disponibles: espectros simulados (ICEBERG/GLACIER/CFM-ID, permitidos), coherencia entre vistas (el test trae varios aductos y energías) y priors de bloques de construcción.
- **Límites:**
  - El panel está enriquecido y es Orbitrap.
  - Un analista LLM no corre offline en Kaggle; lo que se traslada son los criterios y el alcance medidos.
  - En 3 conjugados el analista concluyó que el espectro es de un subproducto de síntesis (acilurea EDC): posible ruido de etiqueta en R10.

## 5. Qué hemos hecho (resumen del lector de historia; detalle en `lectura/historia.md`)

- **Balance:**
  - Más de 70 experimentos (E1–E11, B0, R1–R68) y ningún componente propio movió la base fuerte.
  - Nulos con IC que cruza 0: R10 +0.0028, R37 +0.0062, R39 +0.0005.
  - Negativos: R49 −0.0068, R59B −0.0073.
  - Nuestros 0.479 y 0.480 son copias exactas.
- **Familias y lecciones:**
  - Recuperación: la respuesta suele estar en PubChem, pero ampliar sin discriminador daña (R19, R59B).
  - Masa: la base ya la usa.
  - Fragmentación física y energía: ayudan a bases débiles, redundantes frente a la fuerte.
  - Representación propia: aprende, pero es más débil que los scorers públicos (.494 frente a .634 en timsTOF).
  - Isómeros: el mayor margen teórico y el peor historial.
  - Analista ciego R16–R20: corrigió sobre todo casos de fórmula única, en un catálogo cerrado.
- **Errores repetidos:** aprobar sobre desarrollo ya observado; paneles que no representan la clase 3; listas cerradas; ampliar sin discriminador; copiar tarde.
- **Codex, línea vigente (R66→R68):** reparar el generador de clase 3 de la base. R67B: +1 en primer puesto en 12 casos retirados, sin daños. R68 está bloqueado por una guarda propia.

## 6. Plan para plata (ordenado)

**A. Asegurar (empezar ya)**
1. **Auditoría de reproducibilidad activo por activo** del 0.480 y de cualquier base candidata.
   - Tabla: activo → código que lo genera → datos → licencia → veredicto.
   - Responsable: Codex. Descargar documentación de datasets requiere el OK de Arturo. Plazo: 1 día.
2. **Versión reproducible de la base.**
   - Regenerar con código propio lo que no tenga código público (tablas del ranker, filas simuladas, pesos sin entrenador) solo desde `train.parquet` y fuentes permitidas.
   - Si no se puede, quitar el componente y medir el coste con 1 envío.
   - Plazo: 3–6 días, con GPU local o T4.
3. **Política de finales:** las dos reproducibles. Vigilar 753502 y nuevas aclaraciones.

**B. Apostar: clase 3 por bloques (diferencial)**
4. **Ampliar el generador de la base** (motor 1):
   - aminoácidos por amida: añadir, intercambiar, alargar;
   - N-acilos (ácido graso + amina o aminoácido), ésteres, azúcares en N y C;
   - más las correcciones de R67 (delta de carboxyl_CH3 y ambos órdenes).
   - Evidencia: 9 de 12 alcanzables en R10; la regla sola, 7 de 12.
5. **Padres:** factibles por masa (R67C), más análogos espectrales, más **padres del propio test** (red molecular permitida por el anfitrión).
6. **Compuerta de novedad:** sin gemelo en biblioteca; ninguna estructura conocida de la fórmula explica el espectro; análogo con Δ igual a un bloque. El analista la acertó 14 de 14, con 3 falsas alarmas en 12.
7. **Ordenar las generadas:** iones de cada bloque (núcleo y aminoácido), espectro simulado (ICEBERG/GLACIER) y sitio de unión. Inserción en los puestos 3–5 sin reordenar la base, salvo evidencia fuerte.
8. **Panel de validación con ausencias reales**: los 27 tipo clase 3 de R10 más productos naturales de train ausentes de PubChem∪COCONUT. No simular por borrado, que sobreestima ~3×.
9. **Composición de EnvedaDark** (preprint) para elegir las familias de reglas.

**C. Complementos baratos**
10. Final B: la base del cierre sin las capas ajustadas al LB, si es reproducible.
11. Sondas de LB por canal (por ejemplo, sin generación) para estimar el peso de la clase 3 en el test. Sobra cupo de envíos.
12. Copiar pronto una base pública mejor **solo si pasa la auditoría de reproducibilidad**.

**No hacer:** ampliar PubChem a ciegas para la clase 2 poco popular (0 de 4 incluso para el analista; R59B negativo); más preentrenamiento propio sin un gate en dominio.

## 7. Límites de este informe

- R10 es Orbitrap sin energía, con muchas bibliotecas sintéticas de GNPS; no representa la clase 3 del test.
- n pequeño y enriquecido.
- Las reglas del anfitrión pueden cambiar o no aplicarse.
- La composición de EnvedaDark es desconocida.
- Ninguna cifra es un puntaje de LB.
