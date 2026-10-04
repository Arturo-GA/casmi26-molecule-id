# Lo que dice el foro (corte: 4-oct-2026, día 20)

Resumen de unos 50 hilos de la pestaña Discussion. Todas las cifras son mediciones de
participantes sobre sus propios pipelines, no nuestras ni oficiales; cuando el dato viene
del anfitrión se indica. Los hilos se citan por número:
`https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/<n>`.

Estado del leaderboard público ese día: 1.º 0.471, 2.º 0.466, 3.º 0.441; del puesto 4 al 50
todos entre 0.418 y 0.440; 2 460 equipos. El público usa el 33 % del test (~130 moléculas).

## 1. Composición del test y techos

- Las proporciones por clase son secretas. La estimación que circula (16 % clase 1, 45 %
  clase 2, 39 % clase 3) sale de sondear el leaderboard (741597): un envío solo-librería da
  0.151 y la búsqueda por entropía logra ~0.93 en una simulación de clase 1, de ahí
  f1 ≈ 0.16. El 45 % no sale de ninguna ecuación: el propio hilo reconoce que su cuenta da
  18 % y que el resto depende de supuestos. Tratar 45/39 como desconocido.
- El anfitrión confirmó (742274) que la clase 3 está ausente de PubChem **y** de COCONUT.
  Por definición, entonces, toda la clase 2 está en PubChem ∪ COCONUT.
- Con esas proporciones un sistema solo de recuperación no puede pasar de 0.16 + 0.45 =
  0.61 (742088). Hay una pregunta abierta al anfitrión pidiendo el orden de magnitud de la
  clase 3 (745758), sin respuesta.
- El `test.parquet` visible es un placeholder hecho con filas de enveda-180 (741404,
  respuesta del anfitrión): sirve para probar formato y tiempos, no para estimar nada del
  test oculto. Su rango de masas (246–439 Da) y sus aductos (7 de 10) no coinciden con lo
  documentado para el oculto (157–1 159 Da, 10 aductos) (741423).

## 2. Dónde se pierde el puntaje

**El fallo dominante es elegir el isómero equivocado, no que falte la respuesta.**

- Taxonomía de fallos sobre 250 productos naturales en condición de clase 2 (742055,
  comentario de DancingLumberjack): respuesta fuera del pool 1.6 % (+0.016 de MRR
  recuperable), respuesta presente en puestos 2–25 el 40 % (+0.274), por debajo del 25 el
  2.4 % (+0.024). Ranking contra recall: 17 a 1. De los que quedan en puestos 2–25, 36
  están en el puesto 2 y 23 en el 3.
- Cuando la respuesta está en la lista pero no primera, el ganador equivocado tiene la
  misma fórmula el 98 % de las veces (743254).
- El ganador equivocado no es un análogo cercano de la respuesta: Tanimoto mediano 0.48
  entre ambos, solo el 20 % por encima de 0.7. Y a la respuesta no le falta evidencia de
  análogos: su puntaje de propagación es ~90 % del mejor candidato (mediana). Conclusión
  de ese equipo: la meseta es discriminación de isómeros *después* de que los análogos ya
  hablaron (742055).
- En 95 % de sus ejemplos otro participante acierta la fórmula y falla el isómero (745468).
- Sondas al leaderboard con el pipeline público (742088): solo el "gemelo de librería" en
  el puesto 1 da 0.275; solo el n.º 2 del ranker da 0.055; solo los puestos 3–25 dan 0.059;
  el envío completo 0.324. Techo de reordenar ese top-25: ~0.40. Reordenar sin cambiar el
  pool pelea como mucho por +0.076.
- Meseta 0.33–0.34 (742055): con el pipeline público, seis variantes (constantes de un
  fork, 2 modelos de huella extra, sus modelos en vez de los originales, candidatos
  derivados ±O/±CH₂/±hexosa/+acetilo/±2H, mezcla de dos rankers) dieron 0.323–0.337. La
  escalera previa de la misma persona con pipeline propio: librería 0.158 → +COCONUT con
  análogos 0.223 → COCONUT más nuevo 0.243 → término de librería con compuerta 0.250 →
  +fragmentación in silico 0.283.

**Lo que sí reportan que separa isómeros: evidencia que depende de la estructura.**

- "Una vez que la fórmula es correcta, las señales que no ven cómo se conectan los átomos
  se saturan rápido. La evidencia que depende de la estructura (fragmentación in silico y
  similares) es donde encontramos ganancias" (743254).
- Ablación de un fragmentador tipo MetFrag (743254, NeckBeard; panel de 241 moléculas,
  todos los isómeros de la misma fórmula). Base: todas las rupturas iguales, intensidad
  raíz, tolerancia 0.01 Da, desplazamientos de H de −2 a +2.
  - Ayudó: penalizar rupturas de 2 enlaces (×0.6 frente a 1 enlace) +0.030; intensidad
    lineal en vez de raíz +0.017; tolerancia 0.005 Da +0.005; H de −2 a +3 +0.010; los
    cuatro juntos +0.065.
  - No ayudó: pesos de propensión de enlace escritos a mano −0.002; permitir 3 enlaces
    −0.031; penalizar fragmentos alcanzables por muchas vías −0.015; restar una línea base
    de coincidencia al azar ~0.
  - Lectura del autor: importa "cuántas rupturas necesita este candidato" (parsimonia),
    no "qué enlace debería romperse".
  - Corrección posterior del mismo autor: esos +0.065 estaban ajustados sobre el mismo
    panel. Con la configuración congelada en cuatro paneles ajenos: gnps +0.031, riken
    +0.020, mona+msdial +0.039, massbank +0.008; conjunto +0.023 ± 0.007. En el
    leaderboard: 0.341 → 0.336 (nada visible).
- Isótopos (mismo hilo): el M+1 del precursor sobrevive en el MS2 (se conservan picos
  hasta precursor + 2 Da). Con precursor > 30 % del pico base y energía baja,
  log(M+1/M0 observado) = 0.998·log(teórico) − 0.083, desviación 0.251: el número de
  carbonos sale a ±25 %. Solo es usable en ~41 % de las moléculas y aporta +0.011 sobre la
  masa del precursor; lo descartaron. El M+2 sale suprimido ~9× e inservible.
- Los LLM genéricos no sirven para esto: con la fórmula correcta, Claude Opus dejó la
  respuesta última entre las dihidroxi-antraquinonas (745468).

**El pool: más candidatos solo ayudan si el ranker separa isómeros.**

- PubChem como fuente completa movió el leaderboard +0.002; restringido a los puestos
  16–25, +0.001 (742088, mismo equipo; a ~6 000 candidatos por consulta su ranker hace
  0.27 de MRR).
- Para otro equipo PubChem ∪ COCONUT es "neto positivo, pero solo junto con un paso de
  ranking que maneje señuelos de la misma fórmula" (743254).
- Bases curadas (ChEBI, LIPID MAPS, NPAtlas) no añadieron cobertura sobre
  PubChem ∪ COCONUT para las moléculas de librería que faltaban, y las *banderas de
  pertenencia* a esas bases se veían muy bien en holdout y dañaron el leaderboard, porque
  las moléculas de holdout están sobrerrepresentadas en bases curadas (743254).
- PubChemLite CC0 añade 385 760 estructuras que no están en COCONUT (pool 712k → 1 074k);
  el resultado quedó pendiente de reportar (743254).
- Ancho de ventana: en timsTOF el 99 % de los precursores cae dentro de ~5 ppm; pasar de
  8.5 a 10 ppm no cambia el número de candidatos (743254). Ventanas muy anchas añaden
  señuelos (741745).
- "La respuesta casi nunca está en la librería" (744417): la búsqueda en librería da cero
  al retener estructuras completas; PubChem contiene la respuesta en ~96 % de sus
  espectros retenidos pero deja ~10 000 candidatos por consulta; la fragmentación de un
  solo enlace da 16.7 % de top-25 frente a 8.9 % con un espectro cambiado de control.

**Clase 3 y la métrica.**

- Mover un acierto del puesto 1 al 2 cuesta 0.5; del 2 al 3, 0.167. Recuperar una
  molécula nueva en el puesto 5 gana 0.2. Un falso positivo generado que desplace un
  acierto de recuperación anula varios aciertos de novo en puestos bajos (741659). El hilo
  pide "aumento seguro de candidatos": compuerta de confianza, fusión calibrada, o dejar
  entrar candidatos generados arriba solo con evidencia de que el pool no alcanza.
- Simular novedad borrando la respuesta de la base sobreestimó el alcance de un generador
  de derivados unas 3× respecto de moléculas genuinamente ausentes; añadir candidatos
  generados aún no les rindió en el leaderboard ni insertándolos solo donde predicen
  novedad (743254).
- Por qué nadie publica un codificador-decodificador (741984): los SMILES generados pueden
  ser inválidos y cuesta mucho cómputo; los rankers siempre eligen moléculas válidas.

## 3. Validación

- `enveda-np-examples` como holdout por nombre de librería está contaminado: sus 250
  estructuras tienen 55 599 espectros en riken, gnps, mona, massbank, pluskal_ms2, msdial,
  drug_plus y masaryk (741597, 742055). Hay que retirar la estructura de **todas** las
  librerías por InChIKey14. Si una búsqueda de librería sobre el holdout devuelve
  coincidencias exactas, el holdout está contaminado.
- Un split aleatorio de estructuras es demasiado fácil para el modelo de huella: 0.694 y
  0.640 de top-1 con negativos duros en un 2 % aleatorio, y al cambiarlos por los modelos
  originales el leaderboard bajó a 0.330 (742055).
- Brecha de dominio: los modelos de huella públicos puntúan ~0.80 en las librerías
  públicas con las que se entrenaron y ~0.49 en productos naturales de timsTOF retenidos
  (742055).
- Piso de ruido: una molécula del test completo vale 0.0025 de MRR; reentrenar el mismo
  GBDT con otra semilla mueve el holdout hasta ±0.007 (743254) y el leaderboard ±0.006
  (742088). Con ~130 moléculas públicas, el error estándar de la diferencia entre dos
  envíos es ~0.016. Regla de ese equipo: mejoras offline menores a ~0.03 no se ven.
- Una mejora medida en un panel de isómeros se encoge dos veces antes de llegar al
  leaderboard (743254): por dilución (solo un tercio de las moléculas se decide entre
  isómeros de la misma fórmula) y por solapamiento con lo que el resto del pipeline ya
  sabe. Conversión aproximada: ganancia de panel × fracción limitada por isómeros, con
  descuento por solapamiento.
- Panel de isómeros (743254): la respuesta más sus rivales de la misma fórmula mejor
  puntuados, unas pocas docenas, ordenados por el ranking de primera etapa. Es más
  sensible que el MRR global, pero hereda los puntos ciegos del canal que elige a los
  rivales; por eso exigen que un cambio se sostenga en paneles de varios datasets y en las
  listas completas.
- Dos proxies pueden discrepar: un holdout tipo clase 2 de librerías públicas y un panel
  pequeño de productos naturales en timsTOF. Para cambios dirigidos a química de
  productos naturales predijo mejor el panel timsTOF (743254).
- Un CV construido con estructuras cubiertas por COCONUT (99.6 %) no puede medir cobertura
  de base de datos: mide solo ranking (742088).
- Evaluar exactamente como la métrica: deduplicar con la clave de la métrica (InChIKey14
  tras canonicalizar tautómeros), no con el InChIKey crudo. En un holdout, ~8 % de las
  moléculas tenía una copia tautomérica de la respuesta con otra clave de PubChem
  (743254).

## 4. Datos: defectos conocidos

- Aductos (742087): 6.9 % de las filas de librerías (174 977 de 2 532 125) tienen la masa
  neutra del aducto etiquetado a más de 10 ppm de la estructura. En una muestra, 40 % se
  rescata con otro aducto, y 12 043 de 16 037 rescates son `[M+CH2O2-H]-` mal etiquetado
  (artefacto de curación de GNPS/MassBank). En `enveda-np-examples`, 0 de 250 fallan.
  Conclusión del hilo: no re-hipotetizar aductos en test; limpiar o bajar de peso el
  formiato en train.
- Desbalance train/test (744011): train es 46 % timsTOF y 30 % Orbitrap; 13 % son dímeros
  (`[2M+Na]+`, `[2M+H]+`, `[2M-H]-`) que el test no documenta; hay precursores absurdos
  (mínimo 2, máximo ~2.4 millones); la misma energía aparece como `60`, `60.0` y `[60.0]`;
  el instrumento viene en ~15 grafías.
- Calibración (743395): en el código de Enveda-180 los calibrantes de modo positivo usan la
  masa del átomo de Na (22.989769) en vez del ion Na⁺ (22.989221). Los fragmentos en
  `[M+H]+` leen ~0.49 mDa más alto que en `[M−H]−`, constante en todo el rango. No importa
  con tolerancia ≥ 0.01 Da; sí para emparejar fórmulas de fragmentos con tolerancia
  estrecha (restar ~0.5 mDa en positivo). El anfitrión está averiguando qué espectros del
  test pasaron por esa versión.
- Etiquetas en conflicto (744446): 22 pares de filas con espectro idéntico e InChIKey14
  distinto (seis pares de isómeros, msdial frente a riken; por ejemplo bergapteno y
  xantotoxina). Sin respuesta.
- Ruido (741404, 741423, 741641; medido sobre el archivo visible): mediana de 230 picos
  por espectro, pero 93 % por debajo del 1 % del pico base (77 % por debajo del 0.1 %).
  Con piso de 1 % quedan 18 de mediana (14 en train); con 0.1 %, 52.
- El pico del precursor aparece solo en 56 % de los espectros (a 0.01 Da). El precursor es
  metadato, no un pico con el que contar.
- Moléculas medidas con más de un aducto coinciden en masa neutra con mediana de 1.3 ppm
  (percentil 90: 3.1 ppm). 97 de 400 tienen ambas polaridades.
- Energía (741423): cociente m/z medio de fragmento / precursor de 0.64 a 20 eV, 0.44 a
  40 eV, 0.36 a 60 eV; el espectro fusionado 20/40/60 queda en 0.57, cerca del de baja
  energía. Solo 24 % de las moléculas tiene la escalera completa. En negativo
  `collision_energy_orig` viene con signo negativo; usar `collision_energy_ev`.
- Una fórmula no es una respuesta: 51 291 fórmulas para 275 810 estructuras en train, 5.4
  estructuras por fórmula de media y cola larga (741423).
- Trampa del archivo visible (744172): cualquier fuente de candidatos precalculada y
  filtrada por las masas o fórmulas del test visible no coincide con nada al puntuar. El
  pipeline no falla, devuelve el puntaje base. Todo lo que dependa de las masas del test
  debe construirse dentro de la corrida.

## 5. Reglas aclaradas por el anfitrión

| Recurso | Estado | Hilo |
|---|---|---|
| NIST y cualquier modelo entrenado con NIST | prohibido, descalifica | 744470, 742193 |
| METLIN y librerías comerciales de fabricantes | a evitar | 742193 |
| Estructuras de PubChem como candidatos | permitido | 741857 |
| COCONUT (su licencia propia basta) | permitido | 743234 |
| CFM-ID 4 y espectros simulados con él sobre COCONUT | permitido (pese a METLIN) | 743774, 741912 |
| MassSpecGym y modelos entrenados con él con licencia permisiva | permitido | 742991 |
| GLACIER con pesos de MassSpecGym | permitido | 744338 |
| Modelos abiertos entrenados con `train.parquet` | permitido | 742265 |
| Release de Enveda-180 en Zenodo (21346580, CC BY 4.0) | permitido | 743569 |
| Dependencia LGPL en tiempo de ejecución | permitido | 741912 |
| Entrenar en nube privada y traer los pesos | permitido | 741876 |
| DreaMS (pesos CC BY, afinado con MoNA, evaluado en NIST20) | sin respuesta | 745604 |
| Atlas de ICEBERG sobre PubChem (modelo entrenado con NIST'23) | sin respuesta | 745134 |
| Releases nuevas de GNPS/MassBank/MoNA filtradas a CC0/CC BY | sin respuesta | 745228 |
| Entradas no comerciales: ¿solo sin premio o fuera del ranking? | sin respuesta | 745615 |

Criterio general del anfitrión (741844, 742193): lo que importa es si la licencia de los
datos de entrenamiento permite redistribuir derivados como pesos de modelo. La solución
ganadora no puede incluir licencias que prohíban uso comercial o redistribución (741359).
No hay forma de verificar a quienes no reclaman premio (744470), así que parte del
leaderboard puede usar recursos no elegibles.

Otros datos oficiales: el test no trae CCS ni 1/K0, a propósito (743368, 743569); el
scorer en vivo es idéntico al `casmi-mean-reciprocal-rank` v13 publicado (742265); las
GPU P100 están retiradas.

## 6. Casos borde de la métrica

- Las entradas vacías se descartan antes de asignar rangos: `A;;B` son dos intentos y B
  queda en el puesto 2. Un `;` final no cuenta (742274, anfitrión).
- Las soluciones se guardan sin estereoquímica antes de canonicalizar (744556, anfitrión).
  Importa porque la clave de la métrica puede cambiar con la estereoquímica escrita: el
  ejemplo del hilo da `KOJSSZPTECJRNW` con estéreo y `SRMRLHNLDDQJLJ` sin ella para la
  misma molécula. **Quitar la estereoquímica de nuestros SMILES antes de enviar y antes de
  deduplicar.**
- En el scorer v13 un intento que RDKit no puede leer solo consume un puesto (742265).
  Aun así un participante reporta 0.000 dos veces al rellenar filas con SMILES basura
  hasta 25 (742088); el anfitrión lo está investigando. No rellenar con cadenas inválidas.

## 7. Asuntos abiertos que pueden mover el leaderboard

- Fuga de `molecule_id` (745715): un notebook público fija en el puesto 1, para cada
  `molecule_id` del archivo visible, la estructura que ese id tiene en el placeholder, y
  sube de 0.402 a 0.417. Eso solo es posible si el test oculto reutiliza ids y parte de
  las estructuras coincide. Dos docenas de equipos en 0.416–0.418 son forks. Varios
  equipos pidieron remapear los ids antes del rerun final. No usarlo: es probable que
  desaparezca y no es identificación por espectro.
- 816 estructuras del release de Enveda-180 en Zenodo no están en `train.parquet`
  (745148); preguntan si alguna es del test oculto. Sin respuesta.
- La calibración de +0.5 mDa en modo positivo (743395).

## 8. Ideas del foro sin medición publicada

- Entrenar también un predictor molécula → espectro (744343). Ya está en los notebooks
  públicos de arriba, ver `PUBLIC_PIPELINES.md`.
- Anotar cada pico con su fórmula de fragmento y ensamblar desde ahí en vez de ir directo
  de espectro a SMILES: `[(mz, intensidad)] → [(mz, intensidad, fórmula de fragmento)] →
  estructura`, con refinamiento iterativo y usando las distintas energías; permite datos
  sintéticos (745070).
- Usar DreaMS sin entrenar como sonda de cobertura del test contra distintas librerías de
  referencia (744893). Un notebook público reporta un resultado negativo honesto con
  DreaMS (ver `PUBLIC_PIPELINES.md`).
- Señal física que los cuatro canales ignoran: patrones isotópicos, reglas del portador de
  carga, comportamiento con la energía (742055, pregunta sin respuesta).
