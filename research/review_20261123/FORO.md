# Foro y pestaña de código de la competencia — lectura del 23-nov-2026 (~00:15 UTC)

Lectura hecha por un subagente con el navegador, sin iniciar sesión (160 temas listados, unos 60 abiertos). Es un
resumen parafraseado; las fechas del foro son relativas (±1 día). `D/` =
`https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/`. Lo que dice una fuente y
lo que es inferencia va marcado. Antes de apoyar una decisión en un punto de aquí, abrir el hilo.

## Tabla de posiciones
5.807 equipos. Primeros: 0,552 · 0,542 · 0,539 · 0,532 · 0,530. Puesto 10: 0,521; puesto 20: 0,511; puesto 49: 0,504.
Los equipos de cabeza no publican métodos. MarvinTMB (22.º, antes 1.º): techo analítico ~0,76 y máximo realista ~0,55
(D/746302); "no hace falta NIST ni datos adicionales para un puntaje mejor" (D/744470).

## Composición del test (anfitrión)
- Página de datos: ~400 moléculas, ~1.500 espectros, 1–16 por molécula (mediana 3), todo timsTOF, 157–1.159 Da. El
  test cubre productos naturales confirmados e hipotéticos, análogos de productos naturales y sintéticos que podrían
  darse en la naturaleza. enveda-180 es química de cribado en otra región; enveda-np-examples son 250 productos
  naturales **deliberadamente comunes**.
- Clase 3 = ausente de PubChem y de COCONUT (D/742274). Pregunta abierta sin respuesta sobre si esa búsqueda usó la
  clave InChI completa o el primer bloque (D/761105, 22-nov): si fue la completa, parte de la clase 3 sería
  alcanzable con una búsqueda sin estereoquímica.
- El anfitrión no da proporciones de clases ni etiquetas (D/745758, D/750684); las tres clases están en la parte
  pública y en la privada (D/748882). Tamaño del test oculto ≈ el del visible (D/756064).
- Estimaciones de la comunidad: Bull ajusta ~28 / 20 / 52 a partir de puntajes del leaderboard (D/748524); otro
  usuario sitúa la clase 1 cerca del 16 %. Especulación de que la clase 3 pesa más en la parte privada (D/755039).

## Lo que la comunidad midió y nos afecta
- **Priors de documentación sobrevalorados por el panel** (Aryan Awasthi, D/748524, D/748068): un prior de popularidad
  de PubChem dio +0,50 de MRR en una partición de enveda-np-examples y solo +0,075 en el leaderboard; la respuesta es
  la más popular en el 67 % de los ejemplos y en ~0 % de estructuras de enveda-180 sin espectros públicos. Coincide
  con P18 y P21 (69 % en el panel, 31,5 % en productos naturales medidos, casi nada en bibliotecas de cribado).
- **Mover el primer puesto con priors o capas neuronales resta** (alexchilton, "What Moved the Board: 67 Arms",
  22-nov): entre −0,004 y −0,047; la única capa de primer puesto con ganancia medida es el overlay de biblioteca
  externa (+0,007 en total; umbral de coseno 0,85 → 0,80: +0,006). Sus FPNet reentrenados: −0,007 a −0,024. Un panel
  reservado prefirió el umbral contrario al que ganó en el leaderboard.
- "Rasgos de fragmentación y de análogos" movieron una partición tipo clase 2 de 0,502 a 0,660 y el leaderboard
  +0,03 a +0,04 (Aryan Awasthi; detalle pendiente de ampliar).
- Insertar candidatas solo de PubChem bajó el leaderboard en una tubería temprana (0,295 → 0,288; Bull).
- Clase 3: varios resultados negativos. Reglas de biotransformación sobre análogos generan la respuesta en el 46 % /
  32 % / 16,5 % según el tope de similitud, con MRR de clase 3 de 0,03–0,08 (D/753400); generación de isómeros con
  xTB +0,006–0,011 local y nada en el leaderboard (D/755089); en 130 moléculas fuera de las bases la respuesta es
  primera 7 veces aunque el generador puede producirla en 100 (D/750241).

## Aclaraciones del anfitrión desde el 10-nov
- Sin cambios en métrica, límite de 9 h, calendario (fusión de equipos 7-dic, cierre 14-dic), 2 envíos finales y 5
  por día. Conviene seleccionar a mano los dos finales; un final descalificado no arrastra al otro (D/753502).
- **Reproducibilidad** (Marie Killian y David Healey, D/750330, D/748882, D/753662 y otros): se pueden usar
  checkpoints y datasets públicos sin reentrenar, pero el equipo debe poder entregar el código de entrenamiento o
  generación y los datos permitidos; cargar intermedios que no se pueden regenerar no es reproducible. No se exige
  salida idéntica bit a bit.
- **Permitido**: MassSpecGym y MIST; GNPS-NIST14-MATCHES para búsqueda y entrenamiento; COCONUT, ChEBI, LIPID MAPS,
  NPAtlas; la marca de depositante de PubChem que incluye NIST MSDC; DreaMS `ssl_model.ckpt`; asistentes LLM alojados.
  Predicciones de un ICEBERG entrenado con NIST'23 para 91 M de estructuras de PubChem ("atlas"), como biblioteca si
  se incluye el código de búsqueda (D/745134; detalle pendiente de ampliar).
- **Prohibido**: NIST y pesos derivados de NIST; SIRIUS / CSI:FingerID.
- Consecuencia para nuestro filtro: las 117 filas que quita el filtro de cumplimiento son de GNPS-NIST14-MATCHES, que
  el anfitrión declara permitidas; el filtro no hace daño, pero ya no es necesario para esas filas (comprobar el hilo
  antes de retirarlo).

## Notebooks públicos
- kozykappa/casmi26-0501-0502-e180x-npx figura con 0,505 (mejor de sus versiones). El archivo actual tiene el mismo
  sha256 (9c011a3a…) que la copia que usamos como base: no hay código más nuevo que tomar. Su propio texto sitúa la
  variación entre reejecuciones en ±0,002.
- NPX cambia el primer puesto solo si el líder tiene p < 0,02 de ser producto natural y no está en ninguna tabla, y
  hay una candidata de tabla con p > 0,6 en los puestos 2–5: equivale a ~1 molécula.
- Existe un re-rankeador ICEBERG afinado en timsTOF publicado como dataset (`hjyact/casmi26-timstof-iceberg`,
  28-oct) que la base 0.501 no adjunta; sin dato de leaderboard conocido.
- Avisos: algunos forks toman un camino vacío tras la comprobación `IS_RERUN` (D/760172); un fork listado con 0,487
  dio 0,483 al reejecutarse (D/758596).

## Lectura para nuestro trabajo
1. (fuentes) La brecha es de primer puesto y los cambios de primer puesto por priors o redes han restado en público.
   (inferencia) De 0,505 a 0,552 hay unos 6 aciertos más en primer puesto sobre ~125 moléculas.
2. (fuentes + nuestras medidas) El panel de ejemplos exagera la documentación; el test incluye productos naturales
   hipotéticos y análogos. La regla DOCLEAD puede salir nula o negativa: su par del leaderboard decide.
3. (fuente) El atlas de ICEBERG sobre PubChem está permitido y la línea pública no lo usa: es la pista nueva más
   grande para la clase 2.
4. (fuente) El riesgo de descalificación es la reproducibilidad: todo checkpoint e intermedio necesita código y
   datos. Elegir dos finales con riesgo de procedencia distinto.

## Ampliación de tres hilos (segunda lectura del subagente, 23-nov ~01:00 UTC)

### Atlas de ICEBERG sobre PubChem (D/745134, https://iceberg-ms.mit.edu/, https://github.com/coleygroup/ms-pred)
- (fuente) Recurso público del grupo Coley del MIT, en línea desde abril de 2026; no lo generó un competidor. 91,4 M
  de estructuras de PubChem, con las de NIST'23 excluidas. Un `.mgf` por fórmula y aducto en un WebDAV de solo
  lectura; solo [M+H]+ y [M−H]−; energías en NCE (5–100 %) con instrumento etiquetado Orbitrap. Licencia no indicada
  en la página. El WebDAV devolvió 502 al subagente y no está claro si `/public` pide cuenta.
- (fuente) Anfitrión, ~17-nov: permitido si se incluye el código con el que se recuperan los espectros. Antes, en el
  mismo hilo: se pueden adjuntar predicciones precalculadas para el pool propio como dataset privado, con el script
  que las bajó y procesó; no hay que regenerarlas en el notebook; la lista de pertenencia al atlas puede ser un rasgo.
- (fuente) Nadie informa de ganancia local ni de leaderboard; ningún dataset o notebook público lo trae.
- (inferencia) Cubre 2 de los 10 aductos del test y sus energías son NCE de Orbitrap: hace falta una correspondencia
  con los eV del timsTOF, y no aporta a Na, NH4, formiato ni pérdidas de agua.
- Relacionado, no es el atlas: `hjyact/casmi26-timstof-iceberg` afina el modelo de intensidades de ICEBERG con
  espectros timsTOF de train; su autor informa +0,030 / +0,018 de MRR@25 en dos bancos reservados de 400 consultas
  (−0,018 / −0,004 con el ICEBERG de MassSpecGym sin afinar). Sin dato de leaderboard.

### Validación tipo clase 2 de Aryan Awasthi y Bull (D/748524, D/748068 y sus notebooks)
- (fuente) Partición S2: 490 estructuras de enveda-180 que no están en ninguna biblioteca pública, con los modelos
  de huellas reentrenados sin ellas; candidatas = todo PubChem a ±10 ppm (5–10 mil por molécula). S1 = los 250
  ejemplos de productos naturales.
- (fuente) Rasgos: ajuste de huella, popularidad, fragmentación (cortes de 1 y 2 enlaces casados con picos a
  max(10 ppm, 3 mDa), solo para las 40 mejores por huella y las 10 más populares) y análogos (coseno contra ~985 mil
  espectros de biblioteca y Tanimoto de cada candidata a las 20 mejores coincidencias). Modelo LambdaRank entrenado
  sobre las propias 740 moléculas, fuera de pliegue. S2: 0,502 → 0,627 (+ fragmentación) → 0,660 (+ análogos).
- (fuente) En su motor propio decide el primer puesto y sube el leaderboard de 0,222 a 0,256; **fusionado con la
  tubería pública de 0,437 dio 0,438**. (inferencia) La ganancia no se traslada a la línea pública.
- (fuente) Su "+0,075 de popularidad" es en su motor propio (0,146 → 0,221). Por popularidad sola la respuesta es
  primera en ~67 % de los ejemplos de productos naturales, ~18 % de las moléculas de bibliotecas públicas y ~0 % de
  las de enveda-180 sin espectros públicos.
- (fuente) Bull: 1.250 estructuras reservadas con clases simuladas por retirada; candidatas COCONUT + train, sin
  PubChem. (inferencia) Su 52 % de "clase 3" incluye todo lo que no está en COCONUT ni en train: es un techo.

### Notebook público kozykappa (0,505)
- (fuente) V23 (22-nov) es, celda por celda, el notebook de koushikrudra `casmi26-with-180x` (0,501: pila APRIOR +
  E180X) más una celda NPX. V21 y V22 eran otro contenido (0,500 y 0,499).
- (inferencia) La diferencia 0,501 → 0,505 es NPX: ~1 molécula que pasa del segundo al primer puesto, con una
  variación entre reejecuciones de ±0,002 según el propio texto de la base.

## Comprobación propia
- `ext_meta.parquet` del dataset `taeyangg4/casmi26-extlib-gnps-full` (198.581 filas): las 117 filas con "NIST" en
  `source_library` son todas `gnps2:GNPS-NIST14-MATCHES`. El grueso de la biblioteca externa es
  MULTIPLEX-SYNTHESIS-LIBRARY-ALL (~195 mil filas), también declarada permitida.

## Bases públicas nuevas y notebook de Heliosli (lectura del 23-nov ~06:50 UTC)

- (fuente: pestaña de código ordenada por puntaje) No hay base pública reproducible por encima de 0,505.
  `kozykappa/casmi26-lb-0-505` (V23) es el mismo notebook que usamos (antes `casmi26-0501-0502-e180x-npx`); nuestro
  control conforme marcó 0,505 (ref 58748075). `goodpjw2008/enveda-casmi-stack-npx-e180x-1-1-lb-0-505` es de la
  misma línea.
- (fuente) `heliosli/public-inference-pipeline-v4-final`: mejor versión 0,508 (V6), 222 copias. Depende de seis
  datasets privados (los comentarios lo reprochan); una copia corre solo su base. El código sí es público
  (`research/review_20261123/public/heliosli_public-inference-pipeline-v4-final/`) y enseña el método:
  1. **Compuerta p1**: logística L2 sobre las vistas propias del notebook que estima si el primer puesto es
     correcto; leída en el leaderboard, el 30 % de listas con p1 más bajo tiene el líder correcto 22 % de las veces
     y el resto 56 %.
  2. **Sonda de metano**: para medir la precisión de una regla de cambio de líder sin enviarla, ponen metano en el
     primer puesto de las listas que la regla tocaría; la caída del leaderboard cuenta cuántos de esos líderes eran
     correctos. Dos envíos (metano y cambio) dan ganados y perdidos.
  3. **CV-JOINT**: todos los isómeros de PubChem de la fórmula del líder + tabla de productos naturales + la lista,
     puntuados por FPNet fold-safe, el puntaje de canal, un modelo de recuperación propio y pertenencia a productos
     naturales; un LightGBM los ordena. El líder cambia solo con margen >= 2,66 (en su banco, 91 % de aciertos en
     esos desacuerdos); con margen >= 0,58 la candidata va al segundo puesto. Líder con biblioteca >= 0,9 intocable.
  4. **M5**: juicio entre isómeros dentro de la lista con registros de fragmentos (MAGMa + cortes de 1-2 enlaces),
     un ICEBERG afinado en timsTOF («ICE-T») y dos modelos propios. Nota suya: validado solo en listas tipo fármaco;
     en el panel de productos naturales timsTOF ICE-T falla 5-10 veces más, así que no tocan listas cuyo líder está
     en la tabla de productos naturales.
  5. **FRIGID + E1**: huella predicha (media de los espectros positivos) + fórmula del líder -> generación con
     FRIGID-base; la primera candidata va al SEGUNDO puesto si su similitud con la huella predicha es >= 0,7 y la
     fórmula tiene <= 30 átomos pesados. El primer puesto nunca cambia.
  6. Reordenador de isómeros de igual fórmula con corrección para estructuras de train (las puntúa 0,34 DE más bajo).
- (inferencia) Toda esa maquinaria les da ~+0,01 sobre su base, que no lleva NPX ni E180X.
- (fuente: README de github.com/coleygroup/FRIGID) FRIGID es público: modelo de difusión enmascarada que genera
  cadenas SAFE condicionadas a una huella Morgan de radio 2 y 4096 bits y a la fórmula; preentrenado con 230 M de
  estructuras sin espectros; pesos en Zenodo (record 23543494, `DLM.ckpt`); 13,3 % de acierto exacto en primer lugar
  en NPLIB1 y 8,2 % en MassSpecGym con huellas de MIST; 6,6 s por espectro. El modelo de longitud de tokens (NGBoost)
  no viene en el archivo.
- Lectura para nosotros: nuestro modelo espectro->huella predice justo esa huella. Banco en
  `experiments/frigid_bench_20261123/`.
