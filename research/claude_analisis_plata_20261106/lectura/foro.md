# Clase 3 en el foro de CASMI 2026: qué se sabe y cómo reconocerla

Corte: 6-nov-2026 02:10 UTC (5-nov 21:10 Lima). API oficial de Kaggle en solo lectura: 148 hilos listados y 148 descargados, más metadatos de 207 notebooks. JSON crudos y manifiesto SHA-256 en `research/claude_analisis_plata_20261106/foro/` (`MANIFEST_FINAL_20261106T021018Z.json`). Hilos: `https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/<id>`; c. = id del comentario. **[H]** = hecho con fuente; **[I]** = inferencia mía.

## 1. Lo oficial (anfitrión)

- [H] Página de datos (copia: `research/r66_blind_elimination/primary_class3/page_data-description.json`): clase 1 = estructura con espectros públicos; 2 = en PubChem o COCONUT sin espectros; 3 = no está en PubChem, de novo. Dominio: química de muestras naturales de plantas, mamíferos y microbios (productos naturales confirmados o hipotéticos, análogos y sintéticos plausibles). Test: ~1 500 espectros, ~400 moléculas, timsTOF, 157–1 159 Da (mediana 348), 1–16 espectros (mediana 3), 10 aductos. Limpieza: se quitaron espectros con precursor incoherente con la estructura, pico base < 1 000 cuentas y picos > precursor + 2 Da. La distribución de clases se oculta «para imitar una mezcla compleja real».
- [H] 742274 c.3527095, D. Healey, 23-sep: «Class 3 is absent from both PubChem and COCONUT.»
- [H] 748552 c.3538183, M. Killian, 13-oct: por definición no está en PubChem y debe predecirse de novo; se puede usar cualquier fuente pública lícita, no solo las nombradas.
- [H] 741359 (bienvenida), D. Healey, 14-sep: aportan «spectra for many molecules whose structures have not been previously described».
- [H] 745758 c.3533332, M. Killian, 5-oct: no darán el reparto; esperan que haya bastantes estructuras nuevas como para que valga la pena trabajarlas.
- [H] 750684 c.3545841, M. Killian, 27-oct: no publicarán fechas de corte ni pertenencia; las clases no afectan el puntaje; se permiten versiones más nuevas de las fuentes.
- [H] 748882 c.3538202, 13-oct: hay miembros de las tres clases en público y en privado (el 31/69 lo cita quien pregunta; no se dice si la partición está estratificada). La corrección de masa del electrón solo se aplicó al test oculto: restar 0.000548 Da en modo positivo a train/Zenodo Enveda-180 para alinearlos.
- [H] 753419 c.3550249, 5-nov: la energía es nominal; una lista = adquisiciones fusionadas. 743368 c.3529239 y 743569 c.3529651: sin CCS ni 1/K0. 745715 c.3534546 (7-oct): ningún `molecule_id` se comparte con el archivo visible.
- [H] 752297 c.3544964 (M. Killian) y 751373 c.3545025 (D. Healey), 26-oct: se permite procesar en conjunto los espectros del test, sin supervisión, incluido usar una molécula identificada con confianza para ordenar candidatas de otra parecida.
- [H] 754732 c.3550225, 4-nov: sobre EnvedaDark, «IIRC it was not in fact published». Contexto (secundario, resumen de buscador; PDF de ChemRxiv con 403): el preprint MS2Mol de Enveda describe EnvedaDark como 226 productos naturales ausentes de las bases grandes, medidos en timsTOF Pro 2. MS2Mol llega a «coincidencia cercana» en 21 % y «similitud significativa» en 62 %, no a identidad exacta. Pista dada por hengck23 en 745029 (1-oct).

## 2. Proporciones estimadas (ninguna oficial)

| Fuente | Estimación 1/2/3 | Base |
|---|---|---|
| prvsiyan vía haideptry, 741597 c.3525011, 16-sep | 16/45/39 | f1 = 0.151 (LB solo-librería) / 0.93; su ecuación da f2 ≈ 18 %; el 45 es supuesto |
| haideptry, 741745, 17-sep | 10–15/45–55/30–40 | «estimación actual» |
| Bull, 748524, 12-oct | ~28/20/52 | ajuste al LB de varios envíos; clase 3 simulada borrando todo con Tanimoto ≥ 0.7 |
| Aryan Awasthi, 748524 c.3538740, 14-oct | clase 1 ~16 | corridas solo coseno |
| k256.dev, 755039, 2-nov | — | especula clase 3 concentrada en el privado |

[I] Con 28/20/52 el techo de pura recuperación sería 0.48, incompatible con puntajes públicos > 0.48 salvo que ya se puntúe clase 3. Con 16/45/39 el techo es 0.61 (DancingLumberjack, 742088 c.3525965) y la base 0.480 implicaría MRR ≈ 0.69–0.74 en clase 2 si la 3 aporta entre 0 y 0.02. Con ~125–132 moléculas públicas (753511, 753525) cada reparto tiene ±10 puntos.

## 3. Qué son las moléculas de clase 3

- [H] Anfitrión: estructuras no descritas antes, en dominio de productos naturales (§1).
- [H] haideptry (741745): esqueleto o isómero difícil de recuperar de las bases; propone razonar subestructuras y fragmentación in silico.
- [H] Toshiko Miyake (755089, 2-nov): una molécula real debe ser estable, alcanzable por biosíntesis y medible. Con GFN2-xTB, ΔE mediano: generadas +1.7, registradas 0, correctas −2.7 kcal/mol. Las generadas que superan a la correcta son menos estables solo en 55–56 %. La estabilidad no separa; su hipótesis es «biosynthetic reachability is what matters».
- [H] Pathik Patel (752735): en su partición honesta, 21.6 % no está en ninguna base. Bull (748524): insertar candidatas de PubChem en rangos fijos bajó el LB de 0.295 a 0.288; concluye que casi no hay moléculas del test solo en PubChem. Otras bases tampoco amplían el alcance: NPAtlas añade 1 113 estructuras y ninguna verdad de holdout, y LOTUS ya estaba contenida al 97.5 % (742055 c.3526586, alex chilton, 21-sep). ChEBI, LIPID MAPS, PubChemLite y COCONUT casi no aportan nada fuera de PubChem (748552, Marco Pereira, 12-oct).
- [I] Perfil probable: productos naturales nuevos de muestras de Enveda, más análogos o derivados semisintéticos, casi todos CHNO, a menudo isómeros de fórmulas conocidas y cercanos a esqueletos conocidos. Si el test imita una mezcla, puede traer familias relacionadas. Nada de esto está confirmado.

## 4. Métodos probados y efecto medido

| Método | Hilo, autor, fecha | Local | LB |
|---|---|---|---|
| Derivados ±O, ±CH2, ±hexosa, +acetilo, ±2H | 742055, starkhushi, 19-sep | — | 0.337→0.335 |
| Generadas solo donde se predice novedad | 743254, Udam Liyanage, 25-sep | borrar la respuesta sobreestima el alcance ~3× | sin ganancia |
| Generador desde análogos | 750241, Kino Lutor, 17-oct | 7/130 en top-1; 100/130 alcanzables con padres adecuados (oráculo) | — |
| 65 reglas de biotransformación, 15 vecinos espectrales, ≤ 2 pasos | 753400, blaise yonga, 28-oct | verdad generada 46/32/16.5 % (Tanimoto sin tope/≤0.70/≤0.55); MRR clase 3 0.080/0.056/0.030; coste en el pool 0.004–0.011; neto esperado +0.004–0.010 con 20 % de clase 3 | no enviado |
| gen20 sin compuerta / genfix (inserta sin re-puntuar, δ = 2) | 752356, Aryan Awasthi, 24-oct | rango 1 desplazado 18/270 frente a 0/270 | gen20 −0.010; genfix + compuerta de PubChem, enviados juntos: 0.464→0.465 |
| Isómeros por recableado MC + FPNet, filtro de anillos | 755089, 2-nov | +0.006 a +0.011 | sin cambio |
| «Palanca de clase 3» sin detalles | 751300 c.3543348, Tra Crew, 23-oct | — | +0.003–0.004 «consistente» |
| Validación con tres máscaras | 745952, YahiaZakaria20, 5-oct | 0.933/0.630/0.347 | — |

- [H] Generadores de novo: el tutorial oficial (`inversion/casmi-denovo-tutorial-notebook`) es un transformer codificador-decodificador de 1 época. Un notebook de kazu02 explica en su título por qué saca 0 (solo metadato). DiffMS fue abandonado en 755089 y su encoder MIST tiene un problema de reproducibilidad (750444). FRIGID está permitido (746430 c.3538189); un participante reporta que falta su predictor NGBoost de longitud y pregunta cómo forzar la fórmula exacta (750401). También están permitidos DiffMS/DualLGD (750252 c.3541154), MIST de MassSpecGym (751373 c.3545007) y modelos de lenguaje químico (751373 c.3543071). Nadie reporta ganancia en el LB con ellos. MSNovelist no aparece en los 148 hilos.
- [H] El incentivo de la métrica (741659, 16-sep): bajar un acierto del rango 1 al 2 cuesta 0.5; recuperar una molécula nueva en el rango 5 da 0.2.
- [H] Según la tabla de dariushafshar citada en 752356, los pasos repetibles del linaje líder (+0.008 cada uno) vinieron de dar cobertura de ICEBERG/GLACIER a más moléculas. El mismo autor llama al reentrenamiento del ranker del motor 1 con banderas de fuente «la verdadera palanca de clase 3», sin medirla.

## 5. Señales para reconocer una molécula de clase 3 [I]

1. No hay gemelo en biblioteca (la clase 1 ronda 0.93 de MRR, 741597).
2. Posterior de recuperación plano: verosimilitud FPNet baja frente a todas las candidatas de la ventana y poco margen top1–top2.
3. La fórmula inferida no tiene ninguna estructura en PubChem ∪ COCONUT. Por definición, eso implica novedad.
4. Un análogo espectral fuerte con Δmasa de una transformación conocida, sin la estructura exacta en la base.
5. Una vecina dentro del propio test, identificada con confianza (permitido, §1).

La compuerta por sí sola recorta tanto el daño como la ganancia (753400). Hay que medirla junto con la política de inserción.

## 6. Aritmética de inserción [I]

Supuestos: reparto 16/45/39; en clase 2, la distribución de rangos de DancingLumberjack (742055: 56 % en rango 1, 14.4 % en 2, 9.2 % en 3, 16.4 % en 4–25); clase 1 con 90 % en rango 1. Se inserta una candidata generada en la posición k de todas las filas. q = fracción de moléculas de clase 3 donde esa candidata es exacta.

| k | pérdida/molécula | q de equilibrio | neto q=5 % | q=10 % | q=20 % |
|---|---|---|---|---|---|
| 2 | 0.0165 | 8.4 % | −0.0067 | +0.0030 | +0.0225 |
| 3 | 0.0046 | 3.5 % | +0.0019 | +0.0084 | +0.0214 |
| 5 | 0.0007 | 0.9 % | +0.0032 | +0.0071 | +0.0149 |
| 10 | 0.0004 | 0.9 % | +0.0016 | +0.0036 | +0.0075 |

Para plata hace falta +0.010 en el privado (~2.7 molécula-equivalentes de ~270). Insertando en k = 3–5 se necesita q ≈ 11–14 %. El 7/130 (5.4 %) de Kino Lutor y el ~3× de sobreestimación sugieren que hoy q real ronda el 2–5 %. La generación sola no basta: hay que subir q con mejores padres, plausibilidad y simulador.

## 7. Reproducibilidad: riesgo y oportunidad

- [H] 753662 c.3547273 (30-oct, aclarado el 4-nov), 754292 c.3550245 y 754610 c.3550242 (5-nov), 748882 c.3545819 (27-oct): pesos e intermedios deben ser reproducibles; lo que no lo sea puede retirarse del LB, y el LB se re-ordena. Varios notebooks públicos altos, entre ellos una copia sin cambios de 0.477, montan `prvsiyan/casmi26-ranker-features`, `megayak/casmi26-simulated-ranker-rows`, `ahmedberatozer/casmi26-fpnet-full1` y otros datasets sin código de generación completo (753662, 753900, 754292). Según 753662, prvsiyan publicó parte de ese código el 31-oct.
- [I] La línea de plata del privado puede moverse si se retiran bloques de copias. Falta verificar si nuestra base 0.480 depende de esos datasets.

## 8. Límites

Las cifras son reportes de participantes, no reproducidas. El LB público tiene un error estándar de ~0.016–0.04. EnvedaDark se conoce de fuente secundaria. De los notebooks solo se leyeron metadatos, salvo el tutorial oficial.
