# CASMI 2026: señales nuevas y perfil del test privado (9-dic-2026)

Solo investigación. No se lanzó ningún notebook ni envío. Se leyó el historial de la rama `exp/sesion-8-dic` (exp01–exp84, R1–R78, informe de papers del 9-dic) para no repetir líneas cerradas.

**Hallazgo de método:** el foro de Kaggle **sí** se puede leer desde el navegador de la PC de Arturo (API interna `GetForumTopicById`). Las notas del equipo terminaban el 4-oct. Se leyeron 277 temas y unos 35 hilos completos de oct–dic. Lo que sigue usa esa lectura como fuente principal.

---

## 1. Lo que cambia del foro posterior al 4-oct

| Dato | Fuente | Tipo |
|---|---|---|
| El anfitrión **permite procesar en conjunto los espectros de test** (agrupar moléculas de test, usar una identificada con confianza para ordenar otra parecida). | [752297](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/752297), respuesta del 26-oct | dato (anfitrión) |
| Para la clase 3, construir un catálogo propio por enumeración (offline o en el notebook) está permitido. Las clases solo sirven para análisis y no afectan la nota. | [761952](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/761952) | dato (anfitrión) |
| División público:privado **31:69**, y ambas partes contienen las tres clases. Un participante sospecha que la clase 3 se concentra en el privado. | [755039](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/755039) | 31:69 dato del hilo; la concentración es especulación |
| Proporciones ajustadas con varios envíos al LB: **clase 1 ≈ 28 %, clase 2 ≈ 20 %, clase 3 ≈ 52 %**. Insertar candidatas solo de PubChem bajó el LB (0,295 → 0,288): "casi no hay" moléculas de test que estén solo en PubChem. | [748524](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/748524), welshonionman | inferencia de un participante (la estimación anterior era 16/45/39) |
| El generador Engine 1 del pipeline público **produce la estructura correcta en 100 de 130** moléculas ausentes del catálogo si recibe padres adecuados. Por defecto solo usa los 6 análogos más cercanos y acierta el primer puesto en 7. | [750241](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/750241) | dato de un participante, sin seguimiento |
| La generación MC de isómeros no falla por inestabilidad (xTB): el isómero correcto no es el más estable. El autor pasó a "X + modificación → Y" juzgado con el espectro de X y dice que rinde mejor. | [755089](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/755089) | dato de un participante, sin números de LB |
| Biotransformación por reglas desde 15 vecinos espectrales: genera la verdad en 46 % (16,5 % si se prohíben análogos con Tanimoto > 0,55). Ganancia esperada +0,004 a +0,010. | [753400](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/753400) | dato de un participante |
| El prior de popularidad de PubChem dio +0,50 MRR en moléculas con espectros públicos y ~0 en enveda-180 sin espectros. En el LB, +0,075. | comentario en 748524 | dato de un participante |
| Ruido: un cambio 2→1 ≈ 0,004–0,008 en el público. Un "+0,005" aparece por puro ruido el 45 % de las veces. | [762779](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/762779), [761171](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/761171) | dato de participantes |
| Ya hay un notebook público con red transductiva de congéneres entre espectros de test, pero **solo propaga puntajes** (coseno ≥ 0,60, kernel w⁴, λ = 0,35). No genera estructuras. El código decodificado de 0,531 no tiene nada equivalente. | [760347](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/760347) | dato |

Lectura: si el privado tiene ~50 % de clase 3 o más, el margen está en **cubrir la clase 3 sin desplazar aciertos**, no en reordenar isómeros conocidos. Eso coincide con el diagnóstico propio de Rypar: 17 de 21 fallos no están en PubChem ni en COCONUT, y el nivel virtual ya tenía 2 de ellos y la fusión los tiró.

---

## 2. Ideas ordenadas (críticas)

### 1. Padres tomados del propio test: generación de congéneres dentro del test (recomendada)
- **Fuentes:** permiso del anfitrión en 752297; cobertura potencial de Engine 1 con buenos padres, 100/130 (750241); NAP, propagación en red molecular ([da Silva et al. 2018, PNAS](https://pmc.ncbi.nlm.nih.gov/articles/PMC5927460/): en modo consenso, sin biblioteca, el rango medio pasa de 14,7 a 10,2 y la mediana de 5 a 2); "X + M → Y" (755089).
- **Mecanismo:** Enveda aísla compuestos de los mismos extractos. Lo esperable son series biosintéticas: Rypar (*Paulownia*) es exactamente eso. Primero se identifican con confianza las moléculas de clase 1 y 2 del test. Para cada molécula de test sin acierto confiable se buscan "hermanas" en el test: coseno modificado alto con desplazamiento del precursor y Δm explicable (+O, +CH₂, ±H₂O, +hexosa, +acetilo, +prenilo…). Se toma el líder confiable de la hermana como **padre** del generador y la modificación se aplica sobre él (ModiFinder o desplazamiento de picos para localizar el sitio). Hoy los padres vienen de la biblioteca (R77/R78, Engine 1), y por eso no producen la estructura: en R78, 17 de 19.
- **Por qué puede mover el MRR:** apunta a la clase 3, que probablemente pesa más en el privado. Un padre del mismo extracto está a una modificación de la respuesta. Uno de biblioteca está a menudo a varias.
- **Recursos:** Engine 1 / `analog_gen.py` del notebook 0,531 (ya decodificado), matchms (coseno modificado), ModiFinder (PyPI), reglas de biotransformación de 753400 y de exp16/exp38.
- **Costo:** 2–3 días. Medición barata primero en Rypar (43 de una planta, 17 de clase 3), en CPU y sin etiquetas para construir: (a) cuántas moléculas tienen una hermana confiable; (b) cuántas de las 17 genera; (c) rescates y pérdidas en la cola. Control: hermana elegida al azar con la misma masa.
- **Objeción más fuerte:** depende de que el test oculto tenga series. Si las ~400 moléculas vienen de cientos de extractos, habrá pocas hermanas. CIeaD (estándares) no lo probará. No se puede contar en el test oculto sin gastar un envío. Además, el líder de la hermana debe ser correcto: un padre equivocado propaga el error.

### 2. Restricción suave de unicidad entre moléculas de test
- **Fuentes:** idea propia del informe del 9-dic. Análogo de la unicidad de NetID ([Chen et al. 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8733904), un orden de magnitud menos anotaciones erróneas, pero a nivel de fórmula).
- **Mecanismo:** si dos moléculas de test con la misma fórmula reciben el mismo primer puesto, una de ellas es casi seguro otro isómero (o de clase 3). Se baja el líder en la que tenga menos evidencia y se deja hueco para su segunda opción o para un congénere generado (encaja con la idea 1).
- **Costo:** medio día. Contar primero en los replays cuántas colisiones de primer puesto hay.
- **Objeción:** dos moléculas de test pueden compartir InChIKey14 legítimamente (epímeros aislados por separado, frecuentes en extractos), porque la métrica quita la estereoquímica. Por eso solo debe aplicarse cuando los espectros difieren claramente. Si los espectros son casi idénticos, puede ser un par de estereoisómeros y la restricción haría daño. La ganancia probable es pequeña (pocas colisiones). Se justifica porque cuesta casi nada.

### 3. Elegir los envíos finales con un panel ponderado hacia la clase 3 (decisión, no señal)
- **Fuentes:** 755039, 748524 y la sección 3.
- **Mecanismo:** puntuar cada candidato final por clase (máscara de 748524: clase 3 = quitar análogos con Tanimoto ≥ 0,7 de bibliotecas y candidatos) y recombinar con pesos 28/20/52 y con una versión aún más cargada a la clase 3. Elegir el envío que no pierde en ninguna de las dos ponderaciones.
- **Objeción:** no sube el puntaje esperado. Solo reduce el riesgo de elegir por ruido del público. Los pesos son estimaciones ajenas.

### 4. NP-MRD menos (PubChem ∪ COCONUT), como comprobación de catálogo de una hora
- **Fuente:** [comparación COCONUT / NP-MRD / GSRS](https://pmc.ncbi.nlm.nih.gov/articles/PMC12919503): NP-MRD tiene 288.789 SMILES únicos y un solapamiento "relativamente pequeño" (sin cifra).
- **Por qué:** NP-MRD recibe depósitos de RMN de compuestos recién aislados. Es la única base revisada que podría tener estructuras nuevas antes que PubChem.
- **Objeción:** gran parte de NP-MRD viene de COCONUT o son predicciones. Lo más probable es un excedente pequeño, y el equipo ya vio que añadir catálogos sin un ranker que separe isómeros resta. Solo vale si hay un excedente en las masas de los fallos de Rypar y CIeaD.

### Descartadas tras revisión
- **Recalibración transductiva estilo Percolator** con señuelos del propio test ([METASPACE-ML](https://pmc.ncbi.nlm.nih.gov/articles/PMC11496635), [Passatutto](https://pmc.ncbi.nlm.nih.gov/articles/PMC5684233)). Sin etiquetas, separar el top-1 de señuelos aprende la forma del puntaje y no la verdad. Los rankers ya perdieron en el LB.
- **Huella de aductos** (qué aductos forma la molécula). Es química razonable, pero el APRIOR de 0,531 ya modela el patrón de aductos y HR/EPRIOR restaron.
- **Prior de popularidad / número de referencias** ([CASMI 2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC5368104): 143 primeros puestos por recuento de referencias). Ya lo usan las bases públicas y vale ~0 en estructuras sin espectros públicos (comentario en 748524). Para la clase 3 es nulo o dañino.
- **Patentes de Enveda como fuente de estructuras** (análogos de withaferina A, isoandrografólido y nootkatona; [lista GreyB](https://insights.greyb.com/enveda-therapeutics-patents/)). Los compuestos de patentes llegan a PubChem vía SureChEMBL. Si están ahí, son clase 2 y ya están cubiertos. Solo sirven como pista de las series que trabaja Enveda (sección 3).
- **Reglas diagnósticas de glicósidos y flavonoides.** Lo publicado es cualitativo o exige complejos metálicos o movilidad iónica ([PMC5067219](https://pmc.ncbi.nlm.nih.gov/articles/PMC5067219)). Sin tasa de acierto aplicable.
- **Algunos IDs de arXiv del informe del 9-dic** (p. ej. 2611.40614 MS-AGG) no se pudieron verificar en esta pasada. Tratarlos con cautela hasta abrirlos.

---

## 3. Perfil del test privado (pedido de Arturo)

**Datos (fuente verificable):**
- Unas 400 moléculas y ~1.500–2.500 espectros, todos de Bruker timsTOF. Masa monoisotópica 157–1.159 Da (mediana 348). 10 aductos. 1–16 espectros por molécula (mediana 3). Fuentes: `docs/COMPETITION.md` y la [nota de prensa](https://www.businesswire.com/news/home/20260915334355/en/Enveda-Is-Launching-the-Next-AlphaFold-Contest.-This-Time-to-Solve-the-Structures-of-90-of-Biological-Molecules-That-No-One-Can-Identify.).
- La nota de prensa dice que el test se generó en las **plataformas de aislamiento y perfilado** que Enveda usa para descubrir fármacos, con moléculas "reales o potenciales naturales y sus análogos". Incluye compuestos difíciles de obtener o **nunca aislados ni caracterizados**.
- La clase 3 no está ni en PubChem ni en COCONUT. El anfitrión no dará proporciones y espera que haya "suficientes estructuras nuevas" ([745758](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745758)).
- Enveda trabaja sobre todo con fitoquímicos de plantas (caso Bruker y artículo de LCGC). Usa TIMS, pero el test no trae CCS.
- `enveda-np-examples` (250, mismo instrumento y pipeline): 63 shikimatos/fenilpropanoides, 59 alcaloides, 41 terpenoides, 17 policétidos y 45 sin vía. El 39 % tiene ambas polaridades, 339 de 1.184 espectros usan aductos distintos de H⁺/H⁻, mediana de 151 picos, error mediano del precursor 2,07 ppm. Fuente: `research_wide/PUENTE_ENVEDA.md`.
- Series que Enveda patenta: withanólidos (withaferina A), labdanos (isoandrografólido) y sesquiterpenos (nootkatona).

**Inferencias (sin confirmar):**
- El privado probablemente tiene más clase 3 que el público (la división 31:69 no es redonda; el autor de 755039 lo marca como especulación). La estimación ajustada al LB es 52 % de clase 3.
- La clase 3 serían congéneres o análogos de productos naturales conocidos de las mismas plantas, porque provienen del aislamiento. Por eso el test probablemente tiene **familias** de moléculas relacionadas, lo que sostiene la idea 1. "Potenciales naturales y análogos" también admite análogos semisintéticos de sus series.
- Casi no hay moléculas que estén solo en PubChem (evidencia indirecta de 748524).

**Receta de panel parecido al privado:**
1. Base química: muestrear con la mezcla de vías de `enveda-np-examples`, la distribución de aductos y espectros por molécula del test, y masas de 157 a 1.159 Da.
2. Simular las tres clases con la máscara de 748524 (clase 3 = quitar análogos con Tanimoto ≥ 0,7 de bibliotecas y candidatos) y ponderar 28/20/52, con 16/45/39 como sensibilidad.
3. Dar peso propio a un bloque "un solo extracto" (Rypar, y si se puede Myco por instrumento), porque es el único que imita series de congéneres de clase 3.
4. Comparar siempre pareado sobre las mismas moléculas, con bootstrap por esqueleto, y descartar diferencias menores a ~0,01.

---

## Uso de recursos
Tres subagentes baratos para el barrido amplio (foro, campos vecinos, literatura poco visible) y lectura directa del foro desde el navegador de la PC.
