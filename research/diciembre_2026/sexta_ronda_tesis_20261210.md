# CASMI 2026, sexta ronda: tesis de India, Pakistán e Irán, patentes y literatura no inglesa (10-dic-2026, ~07:45 UTC)

Pedido de Arturo: buscar señal en fuentes menos obvias, como tesis de Irán, India o Pakistán. Contexto: los experimentos ya descartaron las bibliotecas refrescadas (9 aciertos nuevos, 7 rotos) y la ponderación de Enveda.

## Qué se pudo leer y qué no (dato)

- **Shodhganga (India):** solo registros de metadatos, sin capítulos.
  - Una tesis interesante de 2022, JNU/CDRI: Yatendra Singh (guía Sanjeev Kanojiya), "Identification and structural characterization of bioactive compounds from natural resources utilizing LC-MS/MS" ([registro](https://shodhganga.inflibnet.ac.in:8443/jspui/handle/10603/558063)). No pude ver su contenido.
- **HEC PRR (Pakistán), IranDoc/Ganj y SID (Irán):** la búsqueda no devolvió nada de esos repositorios. No son indexables desde aquí.
- **CNKI/Wanfang (China):** no son accesibles. Lo poco que salió era irrelevante (GC-EI).
- **Patentes de Enveda** (EP4483394 / WO2023164518, "Predicting chemical structure and properties based on mass spectra"): solo los datos bibliográficos. Por los códigos CPC es un codificador-decodificador del tipo MS2Mol. No espero nada que no esté en el artículo.

## Lo que sí apareció

| # | Fuente | Regla o mecanismo | Cobertura | Veredicto |
|---|---|---|---|---|
| 1 | Tabla de 2016, [PMC5101363](https://pmc.ncbi.nlm.nih.gov/articles/PMC5101363/table/tab1), y Colombo et al., J Braz Chem Soc 2008 ([SciELO](https://scielo.br/j/jbchs/a/xzXrfFPxrm97MZMZXrZBbqw/?lang=en)) | **Flavonas C-glicosiladas, 6-C frente a 8-C.** La razón de los iones −90/−120 es mayor en 6-C; en [M−H]⁻, 473/443 da ~1,1 frente a ~0,84. Solo 6-C muestra −18 (isoorientina e isovitexina) | 3 a 7 compuestos | Es la regla más concreta. Cubre una sola clase, con pocos casos en el test. |
| 2 | Yan et al. (China), JASMS 18:2127 (2007) | **Diglicósidos de flavonoides, enlace 1→2 frente a 1→6** (neohesperidósido frente a rutinósido). En [M−H]⁻, el ion −90 (⁰˒²X₀⁻) indica 1→2, y la RDA ¹˒³A⁻ solo aparece en flavanonas 1→2 | 4 pares | Estrecha. FTICR, no timsTOF. |
| 3 | Jiang y Gates, Molecules 2024 ([PMC11596855](https://pmc.ncbi.nlm.nih.gov/articles/PMC11596855/)) | **Agliconas de flavonoides, [M+H]⁺.** m/z 153 = anillo A con dos OH y cetona en C4; 167 = OH + OMe; 151 = flavanol | 30 agliconas | Automatizable con SMARTS, pero solo agliconas. |
| 4 | Girme et al. (India, CSIR-IIIM), ACS Omega 2020 ([PMC7643146](https://pmc.ncbi.nlm.nih.gov/articles/PMC7643146)) | **Withanólidos.** Listas de iones por compuesto (withanólido A 451/433/283; B 437/327/291) | 11 compuestos | No es una regla general. |
| 5 | Akhtar, Musharraf et al. (HEJ Karachi), Anal Sci Adv 2025 | Desreplicación en Bruker, datos crudos en MetaboLights MTBLS9587 | 31 estándares | Sin reglas nuevas. Los datos son 31 estándares conocidos. |
| 6 | Póster de Thermo mzLogic, ASMS 2018 ([PDF](https://documents.thermofisher.com/TFS-Assets/CMD/posters/po-65317-lc-ms-ranking-putative-candidates-asms2018-po65317-en.pdf)) | **MCS con el análogo de biblioteca, validado por los fragmentos anotados del análogo.** La subestructura común solo cuenta si explica los picos compartidos | 2 ejemplos, sin benchmark | Mecanismo nuevo respecto de nuestro canal de análogos. Ver G-1. |
| 7 | MESSAR, [PMC6964822](https://pmc.ncbi.nlm.nih.gov/articles/PMC6964822) | **Reglas de asociación "pico o pérdida → subestructura"**, minadas de una biblioteca. Candidatas puntuadas por el soporte de las reglas | 42 % con acierto en top 3 en CASMI, frente a 52 % de CSI:FingerID | Familia distinta de la huella neuronal. Ver G-2. |
| 8 | Patente Bruker US 12,293,907 | Puntuación por movilidad (CCS) | — | Muerta: el test no trae CCS. |

**Conclusión honesta.** Las tesis y la literatura local aportan reglas por clase con muestras de 3 a 30 compuestos, medidas en otros instrumentos. Codificadas a mano, cada una tocaría un puñado de moléculas del test. No encontré ahí la señal grande que explique 0,578.

Lo único trasladable de forma general es la *idea* detrás de esas reglas: razones de iones diagnósticos que separan isómeros. En vez de copiarlas, conviene minarlas de nuestro train.

## Experimentos propuestos

### G-1. Puntaje mzLogic: subestructura común con el análogo, validada por fragmentos

- **Mecanismo:**
  1. Para cada candidata y cada análogo de biblioteca que ya trae el canal (`TOP_NEIGHBOURS`), calcular la MCS con RDKit `rdFMCS` (timeout corto).
  2. Contar qué fracción de los picos compartidos entre la consulta y el análogo puede generar un fragmento contenido en esa MCS (fórmulas de subgrafos de la MCS dentro de ±10 ppm).
  3. Rasgo = fracción de picos compartidos explicada × fracción de la candidata cubierta.
- **Por qué podría mover el MRR:** nuestro canal de análogos premia que la candidata se parezca al análogo (huella o Tanimoto). Este rasgo premia que se parezca **en la parte que explica los picos compartidos**. Entre isómeros de la misma masa, eso separa al que conserva la parte correcta.
- **Coste:** 1 día de CPU. La MCS es cara, pero con 25 candidatas × 5 análogos y timeout de 1 s cabe en los paneles.
- **Prueba:** en los 294 replays, usarlo como desempate solo entre candidatas con huella casi empatada (diferencia < 0,05 en la puntuación de cabeza), con todo lo demás congelado.
- **Criterio de éxito:** primeros puestos ganados menos perdidos ≥ +3 y MRR pareado con IC95 % > 0.
- **Objeción más fuerte:** los isómeros de la misma masa comparten casi toda la MCS, así que el rasgo puede no variar entre candidatas. FRNet ya anota fragmentos sobre el grafo de cada candidata.

### G-2. Reglas de isómeros minadas de train (versión automática de las tesis)

- **Mecanismo:**
  1. En train.parquet, tomar pares de estructuras con la misma fórmula y ambos con espectro en el mismo aducto y la misma energía (por ejemplo vitexina e isovitexina, rutinósido y neohesperidósido).
  2. Para cada subestructura SMARTS que distingue al par (de un diccionario de ~300: posiciones de glicosilación, tipo de enlace, metoxilos por anillo), minar qué iones o pérdidas neutras y qué **razones entre ellos** cambian de forma consistente. Es la regla 6-C/8-C de las tesis, pero hallada sistemáticamente con soporte y confianza (estilo MESSAR) y validada por pares retenidos.
  3. Puntaje de una candidata = suma de log-odds de las reglas cuya subestructura tiene y cuyos iones se observan.
- **Por qué podría mover el MRR:** apunta a los errores entre isómeros cercanos, que son la mayor parte de los primeros puestos fallados de clase 2. Las razones de intensidad entre dos iones son un tipo de evidencia que la huella neuronal promedia y FRNet no modela de forma explícita.
- **Coste:** 1,5 días de CPU, o medio día en RunPod con muchos núcleos.
- **Prueba:** reglas minadas sin las identidades de los paneles. Se aplica como desempate entre las 3 primeras de FRNet cuando su margen es pequeño.
- **Criterio de éxito:** en los pares retenidos de train, precisión de la regla ≥ 70 % con soporte ≥ 10. En los 294 replays, ≥ +3 primeros puestos netos.
- **Objeción más fuerte:** FRNet y la huella neuronal pueden haber aprendido ya estas diferencias. Además, los pares exactos con espectro en el mismo aducto y energía pueden ser pocos por clase, y entonces las reglas quedarían con poco soporte.

## Recomendación

- Si queda CPU, **G-2** es la apuesta más alineada con lo que pide Arturo: convierte las reglas de tesis en algo general y medible. **G-1** es más barata de implementar.
- Ninguna de las dos tiene evidencia previa fuerte. Las presento como las últimas familias no probadas que encontré, no como una solución a la brecha.
