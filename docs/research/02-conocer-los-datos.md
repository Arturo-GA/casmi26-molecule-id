# 02 · Conocer los datos: cómo se generó cada espectro

Un espectro de `train.parquet` no es comparable con otro solo porque ambos sean
listas de m/z. Cada librería salió de un instrumento, un protocolo y una limpieza
distintos. Esta página resume lo que se puede saber de cada una sin abrir los datos.

Etiquetas: **[código]** leído en un repositorio público; **[paper]** publicado;
**[foro]** medido por otro participante; **[lectura]** inferencia nuestra, a validar.

## 1. El instrumento del test: timsTOF y el pipeline de Enveda-180

`enveda-180` (1.15 M de espectros, el 45 % de train) y `enveda-np-examples` salen del
mismo instrumento que el test. El código de procesamiento de Enveda-180 es público
(`github.com/enveda/enveda-180`, MIT; preprint Krettler et al. 2026). Lo que hace,
leído en el código **[código]**:

- **Extracción dirigida**: para cada compuesto conocido busca el m/z teórico de cada
  aducto con ventana de **±5 ppm** y solo usa el pico monoisotópico del precursor
  (`isotope == 'm0'`).
- **Aductos que busca**. Positivo: `[M+H]+`, `[M+Na]+`, `[M+NH4]+`, `[M+K]+`,
  `[2M+Na]+`, `[2M+H]+`, `[M-H2O+H]+`, `[M-H4O2+H]+`. Negativo: `[M-H]-`, `[M+Cl]-`,
  `[M+FA-H]-`, `[M+Br]-`, `[M+Hac-H]-`, `[2M-H]-`, `[2M+FA-H]-`, `[2M+Hac-H]-`,
  `[M-H2O-H]-`. Cationes nativos: `[M]+`.
- **Filtros de señal** (`ms_prepper/filters.py`): descarta un canal de tiempo de vuelo
  si aparece menos de 5 veces en los MS2 de la corrida, descarta señales por encima del
  borde superior de la ventana de aislamiento + 1, y recorta señales sueltas que no se
  repiten entre scans.
- **Centroidado** (`extraction/centroid.py`): agrupa canales TOF contiguos (salto < 2
  índices); el m/z del pico es la media ponderada por intensidad y la intensidad es
  **la suma**.
- **Un espectro por aducto y energía**, sumando microscans, y además **un espectro
  fusionado** cuando hay dos o más energías. El fusionado es una suma, no un promedio.
- **Calibración**: ajuste lineal de m/z por corrida contra iones de referencia, entre
  ellos clusters de formiato sódico. En positivo la constante usada para esos
  clusters es la masa del Na neutro (22.989769) y no la de Na⁺ (22.989221): de ahí
  el desfase de ~0.5 mDa en modo positivo (ver [01](01-estado-competencia.md),
  alertas).
- Campos de calidad que el pipeline calcula y que **no** vienen en la competencia:
  entropía espectral normalizada, intensidad explicada por SIRIUS, nº de picos
  explicados, error mediano de los fragmentos en ppm, nº de microscans fusionados, CCS.

Consecuencias **[lectura]**:

1. No hay espectros consenso ni picos anotados como en NIST. Lo que llega es la suma de
   cuentas crudas, con cola de señales débiles. Por eso un espectro timsTOF trae una
   mediana de ~140–230 picos y uno de Orbitrap/QTOF curado trae 14–22 ([foro], §3).
2. La intensidad normalizada multiplicada por `base_peak_intensity` devuelve cuentas
   absolutas. Con un pico base de 1 000 cuentas (el mínimo que deja pasar el test), el
   0.1 % relativo es **una cuenta**: ruido puro. Con un pico base de 10⁶, el 0.1 % son
   1 000 cuentas: señal. Un piso en cuentas absolutas discrimina mejor que uno
   relativo (ver [03](03-preprocesamiento-espectros.md), P2).
3. El espectro "fusionado 20,40,60" pesa más las energías con más señal total. En el
   test visible queda cerca del de 20 eV: fragmento medio / precursor = 0.57, frente a
   0.64 a 20 eV, 0.44 a 40 eV y 0.36 a 60 eV ([foro], hilo [741423](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/741423)).

## 2. Las otras librerías de train

| Librería | Qué es | Qué implica |
|---|---|---|
| `enveda-180` | timsTOF, química sintética tipo fármaco (Enamine REAL) | enseña el estilo de fragmentación del instrumento, no la química del test. En train hay 1 154 969 filas timsTOF y 1 153 785 son de aquí **[foro]** |
| `enveda-np-examples` | timsTOF, 250 productos naturales | lo más parecido al test, pero las 250 estructuras tienen además 55 599 espectros en otras 8 librerías **[foro]** |
| `pluskal_ms2` | MSnLib: Orbitrap ID-X, inyección directa, HCD; tres energías por precursor (20, 60 y una "asistida") **[paper]** | cada precursor puede aparecer como mejor scan, fusión de la misma energía o **fusión de todas las energías**. El paper define también un pseudo-MS2 que mezcla todo el árbol MSⁿ; según un notebook público, train solo conserva MS2 |
| `spectraverse` | agregación curada de GNPS, MoNA, MS-DIAL, HMDB, MSnLib y literatura **[paper]** | ya pasó por: piso de 0.1 %, top-4096 picos, 9 aductos comunes, precursor a ≤10 ppm, deduplicado por coseno > 0.99, sin QqQ |
| `gnps`, `mona`, `massbank`, `msdial`, `riken` | envíos de muchos laboratorios | instrumentos, energías y ruido heterogéneos; etiquetas de aducto poco fiables (§4) |

Sobre Spectraverse **[paper]** (Anal. Chem. 2026): de 1 672 217 espectros públicos
solo 488 630 (29 %) sobrevivieron a la curación, y encontraron 77 774 casi-duplicados
dentro de MassSpecGym. Dos resultados suyos que nos tocan: centroidar y quitar ruido
electrónico **bajó** ligeramente el AUROC para distinguir "mismo compuesto / distinto
compuesto" con coseno, y quitar picos débiles también lo bajó, saturando a partir de
~4 096 picos. Es decir: en espectros de librería ya curados, limpiar más no ayuda. El
problema del ruido está en la consulta timsTOF, no en la librería.

## 3. Diferencias entre familias de instrumento

Medido sobre train por un notebook público (Dmitrii Gluzdov) **[foro]**:

| Familia | Error mediano del precursor | Picos por espectro (mediana) | Nota |
|---|---|---|---|
| timsTOF | ~1–2 ppm | ~140 | muchas señales débiles |
| Orbitrap, QTOF de librerías curadas | ~1–2 ppm | 14–22 | ya limpios |
| Triple cuadrupolo | ~80 ppm | — | masa nominal: emparejar solo por fragmentos o con ventana ancha |
| Trampa de iones | — | — | excitación resonante: no retiene fragmentos por debajo de ~1/3 del m/z del precursor |

- QTOF, timsTOF y Orbitrap-HCD fragmentan en celda de colisión y dan patrones
  parecidos a energías parecidas. La trampa de iones es más suave y favorece los
  canales de menor energía: sus espectros son más simples (Cooper et al. 2019).
- La movilidad iónica del timsTOF cambia qué iones se aíslan juntos, no cómo se
  fragmentan.
- Entre Orbitrap y QTOF, el mejor emparejamiento cruzado de dos librerías de 233
  compuestos comunes se dio con **20–50 eV en QTOF frente a 30–60 unidades nominales en
  Orbitrap** (Oberacher et al. 2018). En péptidos, un Orbitrap-HCD con unos pocos eV
  menos que un QTOF de Bruker da espectros casi idénticos, y el QTOF produce iones
  "más fríos" (Szabó et al. 2021).
- La NCE de Thermo se convierte con la fórmula nominal
  `eV = NCE × m/z del precursor / 500` (para carga 1). Es aproximada. La columna
  `collision_energy_ev` ya la trae aplicada; conviene guardar además la unidad
  original.

## 4. Etiquetas y metadatos sucios en train

Todo **[foro]**, con el hilo o notebook entre paréntesis.

| Problema | Tamaño | Qué hacer |
|---|---|---|
| Aducto etiquetado que no cuadra con la estructura (> 10 ppm) | 6.9 % de las filas de librerías de productos naturales (174 977 de 2 532 125) | limpiar o bajar peso en la librería |
| De esos, rescatables con otro aducto | 40.1 %; **12 043 de 16 037 rescates son formiato `[M+CH2O2-H]-` mal etiquetado** | corregir el aducto en la librería (hilo [742087](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/742087)) |
| Aducto mal etiquetado en Enveda | 0 de 250 en `enveda-np-examples` | **no** gastar esfuerzo en re-hipotetizar el aducto del test |
| Error del precursor > 20 ppm | ~120 000 filas | fuera de la librería de referencia, o ventana ancha solo para esa fuente |
| Menos de 3 picos | ~99 000 filas | casi sin información: bajar peso |
| Espectros idénticos byte a byte de la misma estructura | 57 642 filas | deduplicar antes de buscar |
| Espectros idénticos con **estructuras distintas** | 22 pares (6 pares de isómeros; p. ej. bergapteno / xantotoxina, msdial vs riken) | excluir de train: enseñan que dos isómeros son indistinguibles (hilo [744446](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/744446)) |
| Misma configuración repetida para una estructura | 27 % de las filas | pesar por estructura, no por fila |
| Varias energías fusionadas en un espectro | 19.5 % de las filas | tratar como tipo de adquisición aparte |
| Sin energía de colisión | 13 % de las filas | codificar "desconocida", no imputar |
| `base_peak_intensity` ausente | 46 % de las filas | no usarla como feature de librería: identifica la fuente, no la molécula |
| Dímeros (`[2M+H]+`, `[2M+Na]+`, `[2M-H]-`) | 13 % de train, 0 en el test visible | fuera de la librería o del ranking (hilo [744011](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/744011)) |
| Precursor fuera de ~50–2 000 m/z | pocos (mín. 2, máx. ~2.4 millones) | error de unidades o de parseo: descartar |
| Energía escrita como `60`, `60.0` y `[60.0]` | — | parsear a número antes de usar |
| Energía en negativo guardada con signo menos en `collision_energy_orig` | — | usar `collision_energy_ev` |
| Nombres de instrumento | ~15 grafías de QTOF | normalizar a familia |
| `inchikey14` almacenado ≠ clave del scorer | algunas estructuras (el almacenado no canonicaliza tautómeros) | agrupar, unir y deduplicar con la clave recalculada como el scorer |
| `precursor_error_ppm` | solo existe en train | sirve para limpiar la librería, nunca como feature |

## 5. Qué se sabe del test

Oficial (página de datos y host): ~400 moléculas, 1–16 espectros por molécula, todo
timsTOF, masas 157–1 159 Da, 10 aductos, sin CCS; se quitaron espectros con pico base
< 1 000 cuentas y picos por encima de precursor + 2 Da.

Del test visible **[foro]** (hilos [741423](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/741423) y [741641](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/741641)). Ojo: es un marcador de formato
sacado de train, así que esto describe el *formato* de los espectros Enveda, no la
química del test oculto.

- Mediana de 230 picos por espectro; **93 % de los picos está por debajo del 1 %** del
  pico base y 77 % por debajo del 0.1 %. Con piso al 1 % quedan 18 picos de mediana;
  con piso al 0.1 %, 52.
- El pico del precursor (± 0.01 Da) aparece solo en el 56 % de los espectros. ~3 % de
  los picos está por encima del precursor, dentro del margen de +2 Da.
- Energías 20 / 40 / 60 eV más el fusionado; solo el 24 % de las moléculas tiene la
  escalera completa en positivo.
- 86 % de las moléculas tiene más de una energía; ~25 % tiene más de un aducto o las
  dos polaridades (97 de 400 tienen ambas).
- Aductos distintos de la misma molécula coinciden en la masa neutra con una mediana
  de 1.3 ppm (percentil 90: 3.1 ppm).

## 6. Lo que NIST enseña sobre cómo cambia un espectro con la energía

Medido sobre NIST20 por Li et al. 2021 **[paper]**:

- La entropía espectral sube con la energía: mediana 0.7–0.8 por debajo de 15 eV y
  1.8–2.5 por encima de 45 eV. Sube rápido al principio y luego casi linealmente.
- 57 % de los espectros de NIST20 tiene entropía entre 1 y 3. Por encima de 5 suele
  haber contribución fuerte de iones débiles (ruido): GNPS tiene muchos más espectros
  con S > 5 que NIST, y la diferencia casi desaparece al quitar los picos < 1 %.
- Entre 20 y 40 eV, los lípidos dan la entropía más alta y los nucleósidos (positivo)
  la más baja.
- Conclusión de los autores: adquirir a varias energías es muy recomendable. El test
  ya lo hace; hay que usar las tres, no solo la fusión.

## Reglas

- **D1.** Tratar cada librería como un dominio: instrumento y librería de origen son
  features de la *referencia* (peso de fiabilidad), nunca de la consulta.
- **D2.** Limpiar la librería antes de indexar: aductos de formiato mal puestos,
  precursores a > 20 ppm, dímeros, duplicados, pares idénticos con etiquetas en
  conflicto, espectros de < 3 picos.
- **D3.** Agrupar por la clave del scorer (InChIKey14 tras canonicalizar tautómeros con
  RDKit 2026.03.3), no por el `inchikey14` almacenado.
- **D4.** El ruido está en la consulta timsTOF, no en la librería curada. Aplicar el
  mismo piso a ambos lados al comparar, pero no "limpiar más" espectros que ya pasaron
  por Spectraverse o MSnLib.
- **D5.** Distinguir tres tipos de adquisición: energía única, fusión de energías
  (lista en `collision_energy_ev`) y energía desconocida.
- **D6.** Las referencias de trampa de iones y triple cuadrupolo pesan menos que las de
  celda de colisión; las de QqQ no admiten ventana de 10 ppm.
- **D7.** No re-hipotetizar el aducto de las consultas del test; sí corregirlo en la
  librería.
