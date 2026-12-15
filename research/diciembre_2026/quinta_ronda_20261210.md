# CASMI 2026, quinta ronda: más lejos de lo ya probado (10-dic-2026, ~05:30 UTC)

Pedido de Arturo: seguir en paralelo y ampliar. Contexto:
- El experimento del 0,532 de cosmorin sobre FRNet + cola ya se subió.
- Ya se cerraron sin ganancia el generador con más padres, la reserva de fusión y la revisión de la métrica.
- Sigue pendiente E-B (bibliotecas refrescadas).

## Qué revisé en esta ronda

1. **Datasets públicos de Kaggle con "casmi26", ordenados por actualización.** Veinte entradas de los últimos días. Casi todas son reempaquetados del stack 0,531.
   - **Pista nueva:** `heliosli/casmi26-regio-xl-ckpt`, un checkpoint "regio XL" de 246 MB, versión 10, actualizado hace 13 h. Tiene 104 descargas y 15 vistas, lo que apunta a descargas desde notebooks de su propio autor. Trae un `train_history.json` de 10 épocas de ~74 min.
   - No tiene descripción ni código. Por el nombre parece un discriminador de regioisómeros, que es justo nuestro hueco de "hermanas". Sin la arquitectura no se puede cargar, así que **no es utilizable**. Queda anotado como señal de que un equipo de arriba trabaja ese hueco con un modelo propio grande.
2. **Notebooks públicos más recientes de la competencia.** Los títulos prometen 0,541 y 0,550, pero puntúan 0,456 y 0,496.
   - El "log de lo que movió el LB" (mohammedhasanabdulla) confirma lo que ya sabíamos: las ganancias venían de cambiar a una base pública más fuerte, y el ajuste de pesos es ruido. Su conclusión: lo que falta para llegar a 0,53–0,57 es una capa de evidencia nueva o modelos propios, no un ajuste.
3. **Las 42 publicaciones de PubMed con afiliación Enveda.** Busqué métodos que la propia empresa usa con sus datos timsTOF. Encontré dos ideas que no aparecen en el repo (grep sin resultados) y una que confirma el perfil del test.

## Propuestas nuevas

### F-1. Ponderación de Enveda para la búsqueda en biblioteca y análogos (recomendada, barata)

- **Fuente:** Engler Hart, Kind, Dorrestein, Healey, Domingo-Fernández. *Weighting Low-Intensity MS/MS Ions and m/z Frequency for Spectral Library Annotation*. JASMS 35:266 (2024). [PMC10854760](https://pmc.ncbi.nlm.nih.gov/articles/PMC10854760/) · doi 10.1021/jasms.3c00353
- **Mecanismo** (dato del resumen): antes de la similitud (coseno modificado, entropía o fidelidad), se repondera cada pico por dos cosas:
  - (i) la frecuencia de su m/z dentro de la biblioteca;
  - (ii) un aumento de los picos de baja intensidad.
  - Los autores reportan mejoras en anotación por biblioteca y en la búsqueda de compuestos estructuralmente parecidos. También describen escenarios donde los pesos empeoran el resultado.
- **Por qué podría mover el MRR** (inferencia): es el método que Enveda diseñó y probó para anotar sus propios espectros. Nuestro canal de biblioteca y análogos usa coseno sin esa ponderación.
  - Si mejora la separación entre el verdadero de biblioteca y los vecinos, hay dos ganancias posibles:
    - más consultas de clase 1 cruzarían correctamente el umbral protegido de 0,8, lo que da primeros puestos;
    - el canal de análogos (`TOP_NEIGHBOURS`) traería vecinos más parecidos, lo que ayuda en la clase 2.
- **Recursos:** el artículo es de acceso abierto. Los pesos son una fórmula: se calcula la tabla de frecuencias de m/z sobre nuestra propia biblioteca (train más extlib). No hay pesos de modelo ni nada de NIST.
- **Coste:** 3–5 h en CPU.
- **Prueba:**
  1. En los 294 replays, recalcular la similitud de biblioteca con y sin ponderación, con todo lo demás congelado.
  2. Medir (a) el rango del registro de biblioteca con la identidad verdadera cuando existe, y (b) cuántas consultas cruzan 0,8 con la identidad correcta y cuántas con una incorrecta.
  3. Después, el mismo cambio dentro del canal de análogos.
- **Criterio de éxito:** cruces correctos menos incorrectos ≥ +2 y ningún primer puesto protegido perdido. Si solo mejora el rango del verdadero sin cruces, probarlo en el canal de análogos antes de descartarlo.
- **Objeción más fuerte:**
  - El umbral de 0,8 y los pesos del stack están calibrados con coseno sin ponderar. Cambiar la escala obliga a recalibrar el umbral, y recalibrar con 294 casos es ruidoso.
  - Además, la clase 1 ya es la parte más resuelta. La ganancia puede quedar en cero.

### F-2. Prior quimiotaxonómico aprendido del subconjunto Enveda de train (especulativa, prior bajo)

- **Fuente del razonamiento:**
  - Domingo-Fernández et al. (Enveda). *Chemotaxonomic Map of Labdane Diterpenoids in Acanthaceae*, J Nat Prod 89:2436 (sep-2026), PMID 42913394. Es un estudio metabolómico de 31 géneros de Acanthaceae, Lamiaceae y Poaceae.
  - J Cheminform 15:107 (2023), sobre el espacio químico vegetal por taxonomía.
  - Esto coincide con las series que Enveda patenta (análogos de isoandrografólido, withaferina A y nootkatona; ronda 1).
- **Mecanismo:** con LOTUS o COCONUT se obtienen los organismos de cada estructura del subconjunto Enveda de train (Enveda-180). Se calcula el enriquecimiento por familia botánica frente a todo LOTUS (log-odds suavizado). Cada candidata recibe el máximo de enriquecimiento entre sus familias. Las candidatas sin organismo reciben 0, no una penalización.
- **Por qué podría mover el MRR:** el test privado sale de los extractos que Enveda perfila. Si sus clados preferidos se ven en sus estructuras de train, el prior empuja a la candidata de la familia correcta frente a un isómero de PubChem reportado en otro clado o sin origen natural.
- **Coste:** medio día de CPU.
- **Prueba:** separar identidades Enveda de train por scaffold, en dos mitades: una para aprender el enriquecimiento y otra para evaluar. Se evalúa dentro de conjuntos de rivales con la misma fórmula.
  - **Control obligatorio:** una bandera plana de "está en LOTUS". Así se separa la taxonomía de la simple pertenencia, que ya dio fuga y daño en el LB.
- **Criterio de éxito:** el prior debe superar a la bandera plana con IC95 % > 0 en la mitad de evaluación, y no perder primeros puestos en ciead y myco.
- **Objeción más fuerte:**
  - Es pariente cercano de las banderas de pertenencia ya descartadas. exp05 (PF1600, género inferido desde espectros) solo dio 4/200.
  - Lo más probable es que el enriquecimiento termine codificando "compuesto natural conocido".

### F-3. Modelo propio diverso en RunPod para la fusión de los puestos 2–25 (solo si E-A o el 0,532 suben en Kaggle)

- **Dato:** la única subida pública verificada de los últimos días vino de añadir puntuadores propios entrenados con train.parquet, fusionados en los puestos 2–25: cosmorin, con 8 arquitecturas y +0,001. Pink Matter declara un ranker "Engine 2" propio con seis semillas.
- **Propuesta:** entrenar en RunPod un puntuador con una arquitectura distinta de las que ya están en la fusión. Por ejemplo, el FRNet de exp53 con pool de negativos PubChem duros y otra semilla de split. Se añade como columna 13 del Z-RRF de cosmorin.
- **Coste:** 6–10 h de GPU A100.
- **Criterio de éxito:** en los 294 replays, MRR de los puestos 2–25 mayor que con la fusión de 12 columnas.
- **Objeción:**
  - El ensamble de tres semillas de FRNet empató con el donante.
  - El techo de los puestos 2–25 es pequeño: subir del 3 al 2 vale 0,17 por molécula.
  - Es la misma familia de siempre. Lo incluyo porque es lo único que hoy se ve funcionar en el tablero.

## Descartada por reglas (no proponer)

**Buscar los espectros del test visible contra todo el repositorio público** (FASST/MASST de GNPS, plantMASST) **y embeber el resultado en el notebook.**
- Técnicamente es la idea con más potencial que encontré: diría en qué extractos públicos aparece cada molécula y con qué vecinos anotados.
- Exige procesar los espectros del test fuera del notebook y con internet. Eso es preparar respuestas a mano y choca con las reglas de *code competition*. La lista de descartes del repo ya registra un caso parecido ("fijar estructuras por molecule_id del archivo visible").
- Dentro del notebook no hay internet, así que no se puede hacer de forma legítima.

## Orden recomendado

1. **E-B** (ya pendiente) y **F-1** en paralelo: CPU, horas, y son los dos únicos que pueden dar primeros puestos.
2. **F-2** solo si sobra CPU.
3. **F-3** solo si la fusión de cosmorin muestra ganancia real en Kaggle.
