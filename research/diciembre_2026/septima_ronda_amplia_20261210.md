# CASMI 2026, séptima ronda: búsqueda sin límite de país ni tipo de fuente (10-dic-2026, ~08:10 UTC)

Arturo aclaró que los países eran solo un ejemplo. Esta ronda cubrió tres frentes en paralelo:

- tesis doctorales de cualquier país (2022-2026);
- ganadores de CASMI 2012-2022 y código público reciente;
- campos vecinos: proteómica, glicómica, lipidómica, GC-EI y LLMs.

## Lo que se leyó de verdad (dato) y lo que no

| Fuente | Qué aporta | ¿Nuevo para nosotros? |
|---|---|---|
| Tesis de **M. R. Zare Shahneh** (UC Riverside, dir. Mingxun Wang, sep-2025), [PDF](https://escholarship.org/content/qt57j8j38k/qt57j8j38k.pdf) | Ablaciones de ModiFinder. Fragmentación a profundidad 2 mejor que más profunda. Unir energías ayuda solo con agregación por máximo. [M+H]⁺ mejor que [M−H]⁻, y **ensamblar ambas polaridades ayuda**. CFM-ID cae **por debajo del azar** entre regioisómeros porque sus espectros simulados son casi idénticos | Confirma que los simuladores fallaron por una razón estructural, no de implementación. La puntuación anclada al análogo es la idea A1 de la ronda 2. |
| Tesis de **S. Goldman** (MIT, Coley, 2024), solo el resumen | Incertidumbre evidencial por bit de huella | No pude leer el cuerpo de la tesis. Es un ajuste menor a los rankers de huella. |
| Tesis de **N. de Jonge** (Wageningen, nov-2025), solo el resumen | MS2DeepScore 2.0 entre polaridades, limpieza de bibliotecas | Búsqueda de análogos, ya cubierta (B1 de la ronda 2). |
| **CASMI 2016** ([PMC5368104](https://pmc.ncbi.nlm.nih.gov/articles/PMC5368104)) | La señal más fuerte fue el **recuento de referencias** de PubChem/ChemSpider: 143 primeros puestos por sí solo, más que todos los fragmentadores juntos. El RT solo dio 1 | Ya lo tenemos como prior de popularidad. En los NP oscuros del test casi no hay referencias. |
| **CASMI 2022** (productos naturales, [resultados](https://fiehnlab.ucdavis.edu/casmi/casmi-2022-results)) | El mejor fue SIRIUS (Dührkop), con un 26-29 % de top-1 2D | La página no publica los métodos. |
| **SNAP-MS** ([PMC9852437](https://pmc.ncbi.nlm.nih.gov/articles/PMC9852437), MIT, [código](https://github.com/liningtonlab/snapms)) | Anota **familias** de compuestos en subredes de espectros por agrupación estructural (Morgan, Dice ≥ 0,71) de candidatas de NPAtlas/COCONUT. Precisión de 89 % en subredes, frente a 63 % de NAP | Mecanismo a nivel de estructura, distinto de la propagación por espectro. Ver H-1. |
| **NetID, MetDNA3, ZODIAC** | Optimización global de anotaciones en red | Propagan fórmula o dependen de reacciones de mamíferos y de RT. No aplican. |
| **Audit de MassSpecGym** ([2611.28096](https://arxiv.org/abs/2611.28096)) | Controles: un modelo que solo ve la candidata ya da 7,9 % de R@1; con el espectro de otra molécula se pierden 9 puntos | Sirve como diagnóstico para saber cuánto de nuestro MRR es prior. No da ganancia por sí mismo. |
| **LLMs leyendo espectros** ([2601.06289](https://arxiv.org/html/2601.06289)) | Claude-3.5, GPT-4o-mini y Llama-3 dan 0 % de top-1 en MassSpecGym, y el 73-92 % de los razonamientos contradice su propia respuesta | Evidencia negativa firme. Confirma el descarte. |
| **CandyCrunch** (glicanos), **LipidOz** (lípidos), **Prosit/MS2Rescore** (proteómica) | Aumentación + TTA + Platt. Validación de cada pico con una segunda dimensión. Re-puntuación con predictor afinado al instrumento | Los isómeros de glicanos se separan por RT, que no tenemos. La TTA ya restó aquí. La versión con predictor afinado es la línea GLACIER que dio 0,231. |
| MVP, TTT-MSMS, GLMR | Retrieval multivista y test-time tuning generativo | Familia contrastiva ya cubierta. El GLMR de 64-68 % es sospechoso de fuga. |

Sin leer, porque los repositorios lo bloquearon:

- tesis de Ruttkies (MetFrag, Halle 2022);
- tesis de Bushuiev (DreaMS, ČVUT);
- tesis de Jena 2022-2026 (Hoffmann/COSMIC, Kretschmer);
- tesis de Toronto, RIKEN, KAIST y China.

## Conclusión honesta

Tres búsquedas independientes llegan a lo mismo: la literatura pública, tesis incluidas, no tiene una señal grande que no hayamos probado ya. Las dos lecciones más sólidas del campo dicen por qué cuesta tanto:

1. Los simuladores no separan regioisómeros porque predicen espectros casi idénticos.
2. Fuera de la biblioteca, lo que más pesa en los concursos son los priors de metadatos, y esos ya están en el stack 0,531.

## Experimentos propuestos

### H-1. Prior de familia estructural tipo SNAP-MS dentro del test (CPU, ~4 h)

- **Mecanismo:**
  1. Agrupar las 400 moléculas del test por similitud espectral: MS2DeepScore o coseno ≥ 0,7, en el mismo aducto.
  2. En cada grupo de ≥ 3 moléculas, tomar las 5 primeras candidatas de cada vecino.
  3. A cada candidata de una molécula, darle un bonus proporcional a su similitud Dice-Morgan máxima con esas candidatas de los vecinos.
  - La diferencia con la propagación ya medida es que el bonus va por **estructura de candidatas**, no por espectro ni por etiqueta. Premia la candidata que pertenece a la misma familia química que sus vecinos espectrales.
- **Por qué podría mover el MRR:** el test viene de extractos de pocas plantas. Los congéneres (glicósidos de la misma aglicona, withanólidos de la misma serie) deberían compartir familia. SNAP-MS reporta un 89 % de precisión a nivel de familia.
- **Prueba:** en los 294 replays, con los vecinos tomados del mismo panel, como desempate solo entre las 3 primeras cuando el margen de cabeza es pequeño.
- **Criterio de éxito:** ≥ +3 primeros puestos netos y MRR pareado con IC95 % > 0.
- **Objeción más fuerte:**
  - Puede ser casi lo mismo que la propagación y las hermanas que ya dieron cero.
  - Si los vecinos tienen la primera candidata equivocada, el bonus arrastra el error.
  - SNAP-MS anota familias, no la molécula exacta, y entre isómeros de la misma familia no decide.

### H-2. Puntaje anclado al análogo tipo ModiFinder (solo si A1 de la ronda 2 no se midió)

- **Mecanismo:** la tesis de Zare Shahneh detalla la receta: fragmentación a profundidad 2, alineación de picos desplazados y no desplazados contra el análogo de biblioteca, y claridad por átomo basada en entropía. Con eso, sumar la evidencia por átomo del análogo sobre los átomos en que difieren las candidatas.
- **Coste:** 1 día de CPU. El paquete `modifinder` está en PyPI.
- **Criterio de éxito:** ≥ +3 primeros netos en los 294 replays.
- **Objeción:** necesita un análogo cercano con estructura conocida, y su métrica original es la del sitio de modificación, no el top-1. EXP86 (hermanas) ya dio negativo, aunque con otro puntuador.

### H-3. Diagnóstico de prior frente a señal (CPU, 2 h, no da ganancia directa)

Se toman dos controles del audit de MassSpecGym y se aplican a FRNet + cola en los replays:

1. puntuar las candidatas sin espectro (solo el prior);
2. puntuar con el espectro de otra molécula del mismo aducto.

Si la mayoría de los primeros puestos correctos se mantienen en el control 1, el margen restante está en el prior, y conviene dedicar los días que quedan a la elección de finales, no a señales espectrales nuevas.
