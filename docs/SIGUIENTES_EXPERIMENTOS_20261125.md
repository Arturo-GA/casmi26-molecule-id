# Siguientes experimentos — plan del 25-nov-2026

Lo produjo un análisis con agentes: 5 lectores del estado del proyecto, 6 generadores con lentes distintas y 3 revisores adversariales por lente (evidencia, viabilidad y medición), más una síntesis y un crítico de completitud. En total, 31 propuestas y 93 revisiones. La síntesis final falló tres veces por cortes de red. La integró Claude con la síntesis previa, las 19 observaciones del crítico, el puntaje de FIX3 y una verificación propia de las cifras clave. Los resultados crudos están en el journal del workflow `wf_6085a7a7-0cb` (local).

## 0. Dónde estamos

- **Pila propia:** base pública de ishankarnick (0,509) + GEN v1 + FIX3 (envío 58860995).
  - Puntaje público 0,509, hacia el puesto 111 según lo vio Arturo.
  - Por el desempate, FIX3 queda por encima de los clones de la base: mejora menor de 0,001 ([resultados](../experiments/fix3_0509_20261125/RESULTS.txt)).
- **Tabla del 25-nov (~10:40 UTC):**
  - Unos 5.966 equipos.
  - El puesto 21 tiene 0,520: la línea de oro (10 + 0,2 %) subió de 0,517 a ~0,520 en un día.
  - El bloque de 0,510 empieza en el puesto 80.
  - Plata llega hasta el puesto ~298 (5 %) y bronce hasta el ~597 (10 %).
- **Peso del tablero público:** son unas 130 moléculas (~33 % del test). Un líder nuevo vale ≈0,008 y un acierto en el puesto 2, ≈0,004.
- **Expectativa honesta:**
  - Frente al bloque de clones, lo propio suma ≈+0,001 (rango −0,001 a +0,003).
  - El oro pide hoy ≈+0,011 sobre nuestro puntaje, y la línea sube a diario. Con capas propias no llega.
  - Desde el 22-nov, todo prior nuevo en los puestos 2–25 dio cero o negativo en el tablero. Solo sumó una fuente nueva de candidatas, la VT (+0,004).
- **Lectura por desempate:**
  - Una mejora del puntaje exacto sobre nuestro mejor envío sube al equipo dentro de su bloque redondeado.
  - Un retroceso no se ve, porque la tabla muestra el mejor envío.
  - Ya estamos cerca del techo del bloque de 0,509, así que una mejora pequeña puede no notarse hasta cruzar 0,5095.

## 1. Decisiones grandes (de Arturo)

1. **Fusión de equipos.**
   - El plazo vence el **7-dic**, junto con el de aceptar las reglas ([COMPETITION.md](../research/nist_update/COMPETITION.md)). Los equipos admiten hasta 5 miembros.
   - Los envíos ya hechos por todos los miembros deben caber en el cupo acumulado del equipo fusionado.
   - Es la única vía plausible al oro, si el otro equipo tiene una tubería distinta.
   - Conviene decidir antes del 5-dic. Contactar a otros equipos es una acción de Arturo.
2. **Porte diario a la mejor base pública.**
   - Es lo único que subió el puntaje de forma repetida (0,495 → 0,501 → 0,505 → 0,509). Es defensivo: una base mejor sube también a los demás.
   - Cada porte cuesta:
     - bajar el notebook, un `kernel-pull` de ~1 MB;
     - volver a anclar los tres arreglos de FIX3, que están escritos contra `ishan_0509`;
     - una corrida de prueba (~45 min de T4);
     - un envío.
   - Hay que copiar la versión que puntuó, porque la pestaña Code muestra el máximo entre versiones. Todas las fuentes deben estar versionadas; si no, Kaggle devuelve HTTP 400.

## 2. Experimentos propios, en orden

**E1. Vista fusionada A1 en un panel grande y sin fuga.** Responsable: Codex en RunPod; Claude revisa.
- **Qué mide:** si A1 (el ítem fusionado de cada polaridad solo con el aducto mayoritario) ordena mejor la respuesta.
- **Panel:** moléculas de train con ítem fusionado incoherente, cada una puntuada por la FPNet fold-safe cuyo fold la excluye. Hay 2.188 de enveda-180 (timsTOF; 1.201 con formiato + [M−H]−) y 2.747 de RIKEN (plantas), más una muestra de GNPS. Censo: `research/senales_complementarias_20261124/ronda2/acquisition_and_compute/merged_view.json`.
- **Por qué este panel:** sustituye a las 53 NP ya vistas en A2(b) y a las ~117 de R10b.
- **Método:** candidatas fijas del pool ±10 ppm, con el arnés de A2(b).
- **Criterio:** ΔMRR con IC95 > 0 en las afectadas y Δtop1 ≥ 0 en todo el panel.
- **Coste:** ≤5 USD y medio día. A2(b) costó 0,04 USD.
- **Si pasa:** A1 dentro de la VT, sin tocar la etapa congelada. Como la VT inserta líderes (margen 1,5), entra en el final prudente solo si su lectura emparejada da ≥ −0,001; si no, va al audaz.
- **Valor:** ≈+0,0005, de −0,0005 a +0,002. Depende de que el oculto se parezca a los NP: con la distribución del test visible, A1 daba +0,0013.
- **Brazo secundario:** sensibilidad del ranker del Motor 1 a la convención del electrón (usa `mass_ppm` y `mass_ppm_rank`). Primero un chequeo barato de dependencia parcial sobre filas en caché, quitando de la biblioteca las filas `enveda-np-examples` en los NP. Una corrida completa necesita su propio tope de gasto. Si cambia menos del 1 % de los líderes, se cierra.

**E2. Nivel 3 de ExtLib como celda tardía.** Responsable: Claude, en CPU local, 0 USD.
- **Qué hace:** fuente B (MassBank), coseno 0,60–0,72, inserción en el puesto 3.
- **Por qué tardía:** hay que aplicarla después de la VT y de APRIOR y antes de GEN. Las etapas siguientes reordenan los puestos 3–25, así que un «puesto 3» dentro de la celda ExtLib sería nominal.
- **Seguridad:** vuelve a la base (A0) ante cualquier excepción y tiene un tope de tiempo.
- **Banco:**
  - 250 NP contra train, sin las filas `enveda-np-examples`, contando solo las inserciones cuya respuesta no esté ya en los puestos 1–3;
  - el corte se elige en una mitad (por andamio) y se lee en la otra;
  - falsos disparos en 2.000 moléculas de enveda-180.
  - En el tramo 0,60–0,72 hay 17 coincidencias en NP y 13 son la respuesta.
- **Criterio:** ≥4 inserciones nuevas correctas, precisión por encima del equilibrio del puesto 3 y ≤1,5 falsos disparos por cada 100 moléculas.
- **Valor:** ≈+0,0002 (de 0 a +0,0015).

**E3. GEN v2 con compuerta en productos naturales no vistos.** Responsable: Claude, en CPU; si hace falta, un pod de 1–2 USD.
- **Qué mide:** si un segundo hueco (la huella del MIST afinado M, en el puesto 3) suma sobre GEN v1.
- **Panel P1:** identidades NP de train fuera de MassSpecGym (RIKEN, MS-DIAL, Pluskal) que ni M050 ni M vieron. Sustituye a los 22 NP no vistos, que dan 1–3 aciertos según la tirada.
- **Compuerta (las cuatro):**
  - la precisión del segundo hueco supera el equilibrio del puesto 3;
  - el coste en las listas reales es ≥ −0,001;
  - queda un margen ≥15 min antes de las 8,25 h. Hay que presupuestar la VT del oculto con +21 % de ventana (≈3.150 s), no con el +9 % del smoke.
  - La condición «la unión da ≥1,3× los aciertos de v1 en E» ya se cumple con los datos en caché (60 frente a 27).
- **Si pasa:**
  - subir M (289 MB) a un dataset privado;
  - escribir un árbitro del puesto 3: `gen_cell.py` hoy solo admite una entrada nueva por lista y, si hay dos, restaura la lista en silencio y se pierde GEN v1.
- **Valor:** +0,0003, de −0,0015 a +0,002.

**E4. Cumplimiento de los candidatos a final.** Responsable: Claude, en local, 0 USD.
- Versión fijada y licencia de las 16 fuentes de terceros y del kernel v80.
- Receta o procedencia de los pesos de terceros de la base: casmi26-vtlp, x1full, scorer-v2, Saner, el kernel v80 y la FPNet fold-safe.
- sha256 de `DLM.ckpt` (kvswim/frigidckpts-casmi26) frente al checkpoint oficial de Zenodo 23543494. Decide el permiso de «FRIGID oficial».
- Receta de M050 dentro de nuestro dataset.
- Reglas del anfitrión: un derivado sin receta no se admite; un final descalificado no arrastra al otro; recomienda elegir los dos finales a mano.

**E5. Cargador único con manifiesto.** Responsable: Claude; requiere versionar un dataset.
- Todos nuestros parches pasan a un dataset privado, cargados por sha256, antes del próximo parche. Quedan 5.642 bytes bajo el límite de 1 MiB y los parches previstos suman 3–4,5 KB.

## 3. Selección final (2 envíos, a mano)

- **Prudente:**
  - la mejor base verificada del 12-dic;
  - FIX3, si sigue sin daño;
  - GEN v1, en el puesto 2 o en el 3 según su lectura;
  - solo capas con lectura emparejada ≥ −0,001 que no muevan líderes;
  - filtro NIST de ExtLib y ningún componente dudoso;
  - una capa propia de respaldo sin GEN, para no quedar nunca como base sola.
  - Antes del 11-dic se puntúa una vez la variante «GEN en el puesto 3», una post-celda de ≤0,5 KB.
- **Audaz:**
  - la misma base, más todo lo que pasó su compuerta con signo favorable (A1-VT, GEN v2, señales pequeñas);
  - admite componentes dudosos pero permitidos, como el atlas ICEBERG, según la decisión de Arturo del 22-nov: usarlo todo y dejar una variante con filtro.
  - Su pila completa debe leer ≥ prudente − 0,002.
- **Reglas fijadas antes:**
  - cada candidato se puntúa al menos una vez y se replica entre el 8 y el 11-dic;
  - su corrida dura ≤7,5 h;
  - no se elige por diferencias públicas menores de 0,004;
  - a igualdad, gana lo más simple;
  - todas las fuentes, con versión y receta.

## 4. Plan de la semana (sujeto a los OK de la sección 7)

- **Mié 25-nov:**
  - Nada con compuerta pasada para enviar: los 4 envíos de hoy se guardan.
  - Encargo a Codex: E1 y el chequeo del Motor 1.
  - En local: banco de E2, censo P1 de E3, E4, E5 y el libro de señales.
  - Censo de bases.
- **Jue 26-nov:** leer E1. Si pasa, construir A1-VT. Cada capa que pase va en su propio envío sobre FIX3, nunca dos capas nuevas juntas.
- **Vie 27-nov:** si E3 pasa, subir M y construir GEN v2 con el árbitro; corrida de prueba midiendo el tiempo por fila.
- **Sáb 28-nov:** se renuevan las 30 h de GPU. Enviar GEN v2 y la variante prudente, cada una en su envío.
- **Dom 29 y lun 30-nov:** leer, decidir y cerrar E4.
- **Mar 1-dic:** protocolo de selección final, para que Arturo lo apruebe.
- **Antes del 5-dic:** decisión sobre la fusión.
- **Cada día:** censo de bases y porte si aparece una mejor verificada. Cada envío lleva su PROTOCOL previo y su entrada en STATUS.

## 5. Aparcadas, con la condición para reabrirlas

- **Atlas ICEBERG como maestro del codificador espectro→huella.**
  - Es la apuesta grande. El cuello de botella de GEN es la huella: con la verdadera, FRIGID pone la estructura exacta primero en el 74,7 % de los NP; con la de consenso, en el 9,3 % (`experiments/frigid_bench_20261123/RESULTS.txt`).
  - El anfitrión permite usar como entrenamiento los espectros predichos por ICEBERG sin licencia NIST (D/745134).
  - Condición: acceso al atlas y una prueba de tamaño y tiempo con 3 fórmulas. Con 19 días, solo si arranca esta semana.
- **Consenso de fórmula y aducto entre espectros.**
  - Su oráculo vale +0,038 en R10b (~+0,018 escalado al tablero), pero 0,000 en el estrato NP de R10b. El oculto tiene formiato y 4–5 espectros por molécula, y R10b no.
  - Condición: una auditoría barata en CPU sobre los 250 NP. Se reabre si ≥3 % de los líderes tienen una fórmula incoherente con sus espectros.
- **Motor de ediciones FAM-PROP v2.** Dio 17 aciertos en 27 disparos en familias NP, pero dispara 0,23 veces por cada 100 listas. Después del 6-dic, si sobra tiempo.
- **APRIOR+ y cola MIST:** solo en el audaz, leídos después del 6-dic.
- **Prior de masa por polaridad estimado en la corrida:** FIX3 ya recentró el prior. Se reabría solo con ≥0,511.
- **Rama de Pablo con la VT:** se reabre si la mejor base pasa a ser de esa rama.
- **Ahorro de reloj (VT solo en su estrato):** hoy no hace falta.
- **Baliza de composición del oculto:** un envío sacrificado que borra por hash una fracción de listas para leer la mezcla de aductos del oculto. Está en zona gris: solo con el OK explícito de Arturo.

## 6. Descartadas (con evidencia en contra)

- **Réplica exacta de FIX3 (T2):** FIX3 ya se leyó y el desempate dio la lectura. Las cuasi-réplicas coinciden a tres decimales y las corridas son deterministas.
- **Puerta de pertenencia a PubChem en GEN:** quitaría los únicos 4 rescates reales.
- **MIST reordenando el relleno de la VT:** techo de ~0,004.
- **FRIGID anclado a un análogo:** TG02 acertó 2 de 301.
- **Isómera de PubChem por MIST:** esa familia ya restó (−0,0073 y −0,035).
- **Sitio de edición por fragmentos:** R73–R75 y SL03 sin efecto.
- **Reglas de cambio de líder:** van 0 de 4 sobre bases fuertes.
- **Ensayo general a escala:** la pila 0,501 ya corrió completa.
- **Token de instrumento del Motor 2:** quitarlo costó −0,245.
- **Carril de GEN en la GPU 1:** riesgo de quedarse sin memoria.
- **Afinar MIST con el test:** las moléculas seguras ya están memorizadas.
- **Reentrenar el puntuador kit:** restó −0,016.
- **LoRA del decodificador de FRIGID:** el cuello es la huella, no el decodificador.
- **GLYCO-Y0 y APRIOR-X:** sin efecto o sin datos.
- **Pila audaz leída en bloque:** simulación con fuentes inexistentes.

## 7. Libro de señales pequeñas (regla de Arturo: guardarlas y apilarlas)

| Señal | Evidencia | Dónde entra |
|---|---|---|
| FIX3 (tres arreglos) | 0,509; por el desempate, por encima de los clones | ya en la pila |
| A1, vista fusionada | NP: global +0,0077 [+0,0002; +0,0168], afectadas +0,026 [−0,005; +0,062] | E1 decide |
| APRIOR+ | +0,0019 [−0,0013; +0,0060] | audaz |
| Cola MIST | +0,0076 [+0,0053; +0,0098] en R10b (R10b ha fallado el signo del tablero varias veces) | audaz |
| FAM-PROP | 17 aciertos en 27 disparos en familias NP | aparcada |
| Nivel 3 de ExtLib | pendiente (E2) | E2 decide |

## 8. Permisos que hacen falta

1. **RunPod:** ≤5 USD para Codex (E1 y el chequeo del Motor 1).
2. **Kaggle:** kernel-push y un envío por cada capa que pase su compuerta, siempre sobre FIX3; y por cada porte a una base mejor. Puede darse caso por caso o como permiso permanente para capas con compuerta pasada.
3. **Datasets privados:** crear o versionar el cargador con manifiesto, M (289 MB, si E3 pasa) y copias de dependencias pequeñas (E4).
4. **Descargas:** `kernel-pull` de las bases públicas nuevas (~1 MB cada una).
5. **Fusión de equipos:** decisión antes del 5-dic.
6. **Opcional:** acceso al atlas ICEBERG; baliza en zona gris.

## 9. Estado al 26-nov (13:40 UTC)

- **E1 (Codex):** el encargo está en [PROMPTS_CODEX_20261126.md](PROMPTS_CODEX_20261126.md); Codex todavía no lo ha empezado. La tarea 3 ahora compara también con el registro de Zenodo 19685145 que cita la ficha de kvswim.
- **E2, nivel 3 de ExtLib: no pasa.** En R10b hay 0 aciertos nuevos y el cambio es ≤ 0 con todos los cortes, porque MassBank cubre solo el 1,7 % de esas respuestas. Queda aparcada ([resultados](../experiments/extlib_tier3_20261126/RESULTS.txt)).
- **E3, compuerta de GEN v2: inalcanzable.** En las listas NP del grupo débil falta la respuesta en el 2,8 %, así que un segundo hueco no compensa ni con un generador perfecto. Se archiva. Queda como opción medir GEN v1 en el puesto 2 frente al 3 sobre el panel P1 (3.032 identidades), con un pod de ~1,3–2,7 USD; decide Arturo ([resultados](../experiments/gen_v2_p1_census_20261126/RESULTS.txt)).
- **E4, cumplimiento: sin bloqueantes en la pila de FIX3.** Hay 9 riesgos ([COMPLIANCE.txt](../experiments/compliance_finals_20261126/COMPLIANCE.txt)). Los de prioridad 1:
  - el sha256 de DLM.ckpt, que verifica Codex; la ficha de kvswim cita otro registro de Zenodo;
  - scorer-v2 de bgunshui, con licencia desconocida y sin receta (decide Arturo: aceptarlo, reentrenar una copia o quitarlo);
  - catalogue-experiment-saner, que está montado sin que el código lo lea: se quita en el próximo porte.
- **E5, cargador: listo.** Pasa 102 de 102 pruebas y la celda ocupa 2.006 bytes. Con GEN dentro del manifiesto, el notebook baja 442 bytes. Hace falta permiso para crear el dataset `jarturo/casmi26-own-layers` y una corrida de prueba en Kaggle antes de usarlo; solo se activa cuando haya una capa nueva que cargar ([resultados](../submissions/hr_exactmass_0495/own_layers/RESULTS.txt)).
- **Censo de bases del 26-nov:** el máximo sigue en 0,509; no hay porte.

**Revisión independiente (26-nov, ~14:10 UTC; un revisor adversarial por banco).** E2, E3 y E5 salen bien; E4 tenía dos errores de fondo. Cada carpeta tiene su `ADENDA_REVISION_26NOV.txt`.
- **Reproducibilidad (E4).** El anfitrión escribió el 27-oct, en D/748882: «We reserve the right to remove submissions that are not reproducible from the leaderboard, regardless of ranking, which would affect the final leaderboard and medal eligibility».
  - La receta de los pesos de terceros condiciona la medalla, no solo el premio.
  - Siguen sin receta: scorer-v2 de bgunshui, x1full y vtlp de ishankarnick y el DreaMS afinado de v4b (por comprobar). La de nuestro M050 está en local y falta subirla al dataset.
  - La de fp-models-v2 de prvsiyan sí existe (repositorio público cubres/enveda-casmi-2026).
  - **E6 (nuevo, decide Arturo):** que uno de los dos finales use solo componentes con receta, midiendo antes cuánto cuesta quitar los que no la tienen.
- **GEN v2 (E3).** La compuerta es inalcanzable solo en el escenario de las listas NP, que está sesgado. En todo el grupo débil basta una precisión ≥ 0,30. La medición sobre P1 sí informaría.
- **Margen del notebook (E5).** El CLI de Kaggle vuelve a serializar el notebook al subirlo (ensure_ascii), así que FIX3 sube con 1.047.610 bytes: quedan **966 bytes**, no 5.642. `build.py` ahora mide y registra el tamaño que se sube y falla si pasa del límite.
- **E2.** «No pasa» es correcto, pero el panel no tenía potencia para mostrar ganancia: no es evidencia en contra.

**Instrucción de Arturo (26-nov, ~17:40 UTC):** «no te preocupes por las limitantes y sobre los reglamentos puede[s usar] todo». Las acciones de cumplimiento de E4 y la tarea E6 dejan de ser prioridad: se usan todos los componentes tal cual. La sonda REPRO ya enviada se lee por su puntaje y nada más. Los límites técnicos (9 h, 1 MiB, datasets con versión, cupo) sí siguen contando.
