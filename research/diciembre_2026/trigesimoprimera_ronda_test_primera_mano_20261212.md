# Ronda 31 — La especificación del test oculto, leída de primera mano

Fecha: 2026-12-12 (hora de Perú). Hilo: "Averiguar cómo es el test oculto".
Fuente: pestaña **Data** de la competencia, leída entera con el navegador en la nube.
Es la descripción oficial del anfitrión, no una transcripción de foro.

## El test, en números oficiales

> **~1.500 espectros de ~400 moléculas, de 1 a 16 espectros por molécula (mediana 3), todos
> adquiridos en un Bruker timsTOF. Masas monoisotópicas de 157 a 1.159 Da (mediana 348).**

Y las tres clases, con la redacción exacta:

| Clase | Definición oficial |
|---|---|
| 1 — en bibliotecas espectrales públicas | Tiene espectros MS/MS de referencia públicos, así que puede encontrarse por similitud con los espectros de entrenamiento |
| 2 — estructura conocida, sin espectros públicos | No existen espectros públicos, pero la estructura **está en PubChem o en COCONUT**, así que es alcanzable por recuperación en base de datos |
| 3 — estructura novedosa | **No está en PubChem en absoluto** y hay que predecirla de novo |

> "Para imitar una mezcla compleja real, la distribución entre clases — y qué molécula pertenece a
> cuál — permanece oculta durante toda la competencia."

Confirma la ronda 13 y la 17, y confirma lo que dijo el anfitrión en el hilo 742274.

## El hallazgo nuevo: la cola de masa alta

**El test llega hasta 1.159 Da.** Nuestro catálogo y varios de los datasets públicos que circulan
están construidos para masas mucho menores: en las notas de Kaggle aparece una
*"Natural Product Candidate Library (190-470 Da)"*, y el filtro de la ronda 35 del repo fue
"orgánicos neutros de 3 a 100 átomos pesados".

Una molécula de 1.159 Da con 100 átomos pesados **cabe justo en el límite**, y por encima de ~1.200
Da ya no cabría. La mediana es 348 Da, así que la cola alta son pocas moléculas, pero en MRR@25 cada
molécula pesa lo mismo que las demás: **~400 moléculas, así que cada una vale 1/400 = 0,0025 del
puntaje total si se acierta en el puesto 1.** Perder sistemáticamente la cola de 700-1.159 Da es
perder puntos enteros del leaderboard si son varias decenas de moléculas.

**[inferencia, no dato]** En productos naturales de plantas, el tramo de 700 a 1.159 Da está
dominado por **glicósidos: saponinas triterpénicas, glicósidos de flavonoides con dos o tres
azúcares, glicoalcaloides**. Encaja con la ronda 27, que midió que la clase 3 está dominada por
terpenoides. Si eso es así, la cola alta del test son sobre todo **terpenoides glicosilados**, que
son exactamente la química donde el bloque VT (añadir o quitar azúcares) tiene sentido.

**Qué medir (barato, en la máquina de Arturo):**
1. Histograma de masas monoisotópicas del pool de candidatas, y **cuántas candidatas hay en la banda
   700-1.159 Da**. Si son pocas, la ventana de masa devuelve listas cortas ahí (y entonces C-1/C-13
   de la ronda 29 se vuelven más valiosos justo en esas filas).
2. Sobre el panel de validación, el MRR **estratificado por masa** en tres tramos (157-300,
   300-700, 700-1.159). Si el pipeline se desploma en el tramo alto, hay una ganancia localizada.
3. Si el pool tiene un corte superior de átomos pesados o de masa heredado de alguna etapa,
   **subirlo hasta cubrir 1.159 Da** y volver a medir el recall de la ventana.

## Lo que confirma y refuerza

- **La ventana de masa estrecha está justificada por el propio anfitrión.** La limpieza del test
  dice: *"se descartaron los espectros cuya masa de precursor medida era inconsistente con la
  estructura conocida y el aducto"*. O sea que en el test **el precursor es consistente con la
  estructura verdadera y su aducto por construcción**. Es la justificación oficial de lo que E16
  midió (recall 1,0000 a 10 ppm). Cierra del todo el debate de la ventana.
- Las otras dos limpiezas: se descartaron espectros con pico base por debajo de **1.000 cuentas
  crudas** (ruido probable), y se **quitaron los picos por encima de precursor + 2 Da**. Esto último
  significa que filtrar por encima del precursor en nuestro preproceso **no hace nada en el test**:
  ya viene hecho. Si el pipeline lo aplica igual, no hay daño, pero tampoco ganancia.
- **Los diez aductos** están confirmados uno por uno y coinciden con la tabla del notebook público
  que verifiqué en la ronda 25. Nota menor: **la propia página se contradice**, el texto enumera
  diez y la descripción de la columna `adduct` dice "uno de los siete anteriores". La lista
  enumerada tiene diez; es un error de redacción de la página, no un dato nuevo.
- `enveda-np-examples` es, con palabras del anfitrión, **"the closest library to the test set"**:
  250 productos naturales comunes en los mismos instrumentos y el mismo pipeline que el test.
  Y: *"solo `enveda-180` y `enveda-np-examples` están etiquetados uniformemente como `timsTOF`,
  igual que el test"*. Confirma la ronda 2.

## Dos señales de datos que no estábamos usando

1. **`base_peak_intensity`**: *"intensidad cruda del pico mayor antes de normalizar. **Los espectros
   más intensos suelen contener menos ruido**"*. Está en el test. Con 1 a 16 espectros por molécula
   (mediana 3), es un **peso natural al agregar la evidencia de varios espectros**: hoy el pipeline
   los promedia o los trata por igual. Medible: ponderar por `base_peak_intensity` (o por su
   logaritmo) al fusionar los espectros de una molécula.
2. **`precursor_error_ppm` en train**: *"se entrega sin limpiar, así que sirve además como señal de
   calidad de la etiqueta"*. Es un filtro de etiquetas malas en entrenamiento, dicho por el
   anfitrión. Útil para cualquier reentrenamiento, no para el envío.

## Recursos que el anfitrión recomienda, y su elegibilidad

MIST-CF, SIRIUS, matchms, MassIVE, GeMS/DreaMS y **FragHub** (github eMetaboHUB/FragHub), este
último descrito como *"solapa mucho con `train.parquet` pero puede contener algunos espectros
adicionales, experimentales o predichos"*. **Aviso de elegibilidad:** FragHub armoniza bibliotecas
abiertas; antes de usarlo hay que **verificar que no arrastre NIST**, igual que pasó con TIMS-Bench
(ronda 16). No lo he comprobado.
También: las anotaciones propagadas ("suspect") de GNPS están **excluidas de `train.parquet`**
porque las etiquetas son inferidas, pero **no están prohibidas** como fuente externa.

## Lo que esto NO dice

- La distribución entre clases sigue oculta. Los ~400 y el 157-1.159 Da son oficiales; **cuántas
  moléculas hay en la cola alta no lo es**, y mi estimación de "varias decenas" no tiene apoyo.
- La composición química de la cola alta es **inferencia mía**, no un dato del anfitrión.
- No se tocó ningún archivo del repositorio ni ninguna submission. La página se leyó sin sesión
  iniciada; la competencia ya no admite nuevos participantes ("2 days to go").
