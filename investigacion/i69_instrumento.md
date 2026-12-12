# I69-A: qué bibliotecas de train están medidas en timsTOF

**Fecha:** 2026-12-12 · solo lectura sobre `train.parquet` (2 538 424 filas, 18 columnas), por
proyección de columnas: los espectros no se cargan. **No se ha construido ningún replay.**

## El resultado, en una línea

**Solo una biblioteca de train es timsTOF: `enveda-180`. Las otras nueve tienen cero.**

| Biblioteca | Estructuras únicas | En timsTOF | % |
|---|---:|---:|---:|
| **enveda-180** | **182 941** | **182 941** | **100,0** |
| pluskal_ms2 | 46 821 | 0 | 0,0 |
| gnps | 45 750 | 0 | 0,0 |
| riken | 15 892 | 0 | 0,0 |
| mona | 11 681 | 0 | 0,0 |
| massbank | 9 180 | 0 | 0,0 |
| spectraverse | 9 631 | 0 | 0,0 |
| msdial | 9 127 | 0 | 0,0 |
| drug_plus | 2 539 | 0 | 0,0 |
| masaryk | 416 | 0 | 0,0 |

**Las cuatro que se preguntaban —riken, gnps, massbank, mona— tienen 0 estructuras en timsTOF.**

### Biblioteca × instrumento, las mayores

| Biblioteca | Instrumento | Espectros | Estructuras |
|---|---|---:|---:|
| enveda-180 | **timsTOF** | 1 153 785 | 182 941 |
| pluskal_ms2 | Orbitrap | 527 581 | 46 821 |
| riken | QTOF | 125 936 | 2 524 |
| gnps | Orbitrap | 118 223 | 29 108 |
| riken | Orbitrap | 97 824 | 3 099 |
| massbank | LC-ESI-QTOF | 46 569 | 4 925 |
| gnps | qTof | 29 328 | 10 837 |
| riken | ESI-QFT | 28 254 | 2 226 |
| mona | ESI-QFT | 27 555 | 2 236 |

82 tipos de instrumento distintos en total. Los más frecuentes: timsTOF 1 153 785 espectros,
Orbitrap 745 562, QTOF 125 936, LC-ESI-QTOF 104 482.

## Lo que esto implica

Nuestro panel limpio tiene **74 moléculas timsTOF de 357** mientras el test visible es **100 %
timsTOF**. Este censo dice que **el único sitio de donde se puede sacar un panel que iguale la
población del test es `enveda-180`**, que es justo la biblioteca del organizador: 182 941 estructuras
timsTOF disponibles.

Y encaja con el resto de lo medido hoy: np250 son timsTOF y están memorizadas (248 de 250 en train),
y el desastre de VT —panel +0,025, público −0,049— es exactamente lo que se espera si el panel mide
una población distinta de la que puntúa.

## Coste de un replay sobre N listas nuevas, estimado honestamente

Medido, no supuesto: `exp100/out/w_base/run_manifest.json` dice **`secs: 4450`** (74 minutos) para las
**607** moléculas del panel, en una **RTX 4090**, y con `"ice_health": "ICE NOT RUN"` — es decir **sin
ejecutar ICEBERG ni GLACIER**, consumiendo puntajes ya guardados. Eso son **≈ 7,3 s por molécula** de
la parte no simuladora.

| Partida | N = 200 | N = 400 | N = 600 |
|---|---:|---:|---:|
| Pipeline sin simuladores (7,3 s/mol) | ~25 min | ~49 min | ~74 min |
| ICEBERG + GLACIER (hay que ejecutarlos: son listas nuevas) | ~1,5-3 h | ~3-6 h | ~4,5-9 h |
| Recuperación de candidatas y preparación | ~20 min | ~40 min | ~1 h |
| **Total con GPU** | **~2-3,5 h** | **~4-7 h** | **~6-11 h** |

**Sí hace falta GPU**, y la parte dominante es ICE/GL, que en el replay del panel **no se corrió**: por
eso 74 minutos no es el coste de este experimento, y conviene no citar esa cifra como si lo fuera.

**Dónde correrlo: Kaggle.** Es la única opción viable hoy: el sesgo de Arturo fue explícito —«No,
subirlo a Kaggle directo»— y RunPod no tiene ruta desde esta máquina (su host REST no resuelve y la
clave nueva da 401 contra la API antigua). Con el límite de 9 h por sesión y 2 sesiones a la vez,
**N = 400 entra en una sesión; N = 600 va justo y conviene partirlo en dos.**

Un aviso de diseño, no de coste: para que el panel sirva hay que **dejar esas estructuras fuera de la
biblioteca**, y la capa de biblioteca es donde el pipeline gana casi todo lo memorizado. Un panel
enveda-180 sin fuga medirá mucho más bajo que np250 (0,94) y probablemente más bajo que las 357
limpias; eso es lo correcto y hay que esperarlo, no tratarlo como un fallo.

**No construyo el replay. Esta es la cifra que pediste antes de decidir.**

Reproducir: `exp102/i69_instrumento.py` → `exp102/i69_instrumento.log`.
