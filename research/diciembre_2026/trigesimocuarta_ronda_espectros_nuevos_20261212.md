# Ronda 34 — Espectros públicos publicados **después** de `train.parquet`

Fecha: 2026-12-12 (hora de Perú). Hilo: "Averiguar cómo es el test oculto".
Sin navegador: leído con búsqueda y lectura web.

## Por qué esta ronda

**[dato]** El anfitrión (Marie Killian, hilo 750684) dijo literalmente:
*"You are welcome to use more recent updates of the data sources used in `train.parquet`."*
Es permiso explícito. Y la **clase 1** del test se define como *"tiene espectros MS/MS de referencia
públicos"* — pero "públicos" no quiere decir "están en `train.parquet`". Si una biblioteca publicó
espectros **después** de que se construyera el train, esas moléculas son clase 1 para el anfitrión y
clase 2 o 3 para nosotros.

Esa diferencia es puro regalo: un espectro de referencia convierte una molécula difícil en una
búsqueda por coseno.

## Lo que se encontró

**MassBank** (`github.com/MassBank/MassBank-data`, releases) ha sacado dos versiones en 2026, y en
train hay 101.727 espectros / 9.180 estructuras de MassBank:

| Versión | Fecha | Aportes |
|---|---|---|
| **2026.11** | 9 nov | Tolmar 7, Eawag 670 + 1.256, Innsbruck 1.100, MSSJ 598, BAFG 1.264, Empa 108 (≈ 5.003) |
| **2026.03** | 15 abr | Qingdao 14, **CyanoMetDB (Eawag) 3.126**, MSSJ 287, Shim-MassBank 1.139 (≈ 4.566) |
| 2025.10 | 24 oct | ACES_SU 1.507, UFZ 18, Eawag 1.167, NILU 207, mFam 7.872 (> 10.000) |

**[inferencia]** La mayoría de esos aportes son de química ambiental y farmacéutica (Eawag, BfG,
NILU, Empa son institutos de agua y medio ambiente), o sea **lejos** de la química del test. Pero hay
una excepción que importa.

## La excepción: CyanoMetDB

**[dato]** Una curación publicada en enero de 2026 subió a **MassBank EU** **2.911 espectros MS/MS
únicos de 150 metabolitos especializados de cianobacterias**. El artículo dice explícitamente que el
emparejamiento con SIRIUS se restringió a espectros de MassBank y propios, y describe NIST como
biblioteca comercial: **no hay indicio de datos derivados de NIST**. Las ventanas de barrido llegan
a *m/z* 1.000-1.250 en varios compuestos.

Por qué encaja con el test:

1. **El anfitrión dice que el test son moléculas parecidas a las de "plantas, mamíferos o
   microbios"**. Nuestra investigación (rondas 13, 27, 31, 33) ha ido casi toda hacia plantas.
   **Los microbios son un punto ciego nuestro**, y los metabolitos de cianobacterias son
   exactamente eso.
2. **Son grandes.** Los cianopéptidos (microcistinas, anabaenopeptinas, cianopeptolinas) viven en
   la banda de 700-1.200 Da, que es justo la cola de masa alta de las rondas 31 a 33.
3. **Son peptídicos**, y ahí el pipeline tiene otro punto ciego: las huellas de Morgan y los
   scorers entrenados mayormente sobre química tipo fármaco y productos naturales de plantas no
   tienen por qué ordenar bien un depsipéptido cíclico.

## Qué medir (barato, en la máquina de Arturo)

1. **Cruzar los InChIKey14 de los aportes de MassBank 2026.03 y 2026.11 contra `train.parquet`.**
   Cuántos son nuevos. Si los 150 metabolitos de CyanoMetDB no están en train, son 150 moléculas con
   espectro de referencia público que hoy nuestro pipeline trata como si no lo tuvieran.
2. **Cuántos de esos nuevos están en el pool de candidatas** (COCONUT, PubChemLite). Si están en el
   pool pero sin espectro, añadir el espectro los sube de "recuperación por base de datos" a
   "coincidencia por coseno", que es el canal fuerte.
3. **Cuántos caen por encima de 700 Da**, para cruzar con M-1 y M-2.
4. En el panel de validación, **mirar si hay algún péptido o depsipéptido** y qué MRR saca. Si el
   panel no tiene ninguno, el punto ciego de los microbios no está medido en absoluto.

## Elegibilidad (hay que mirarlo antes de usar nada)

- **MassBank**: cada registro lleva su propia licencia (CC0, CC BY, CC BY-SA, y alguno más
  restrictivo). Hay que **filtrar por licencia registro a registro**, no asumir que todo vale.
- **No hay indicio de NIST** en la curación de CyanoMetDB, pero eso es lo que dice su artículo; no
  lo he verificado contra el contenido.
- Recordatorio de la ronda 31: **FragHub**, que el propio anfitrión recomienda, puede arrastrar
  NIST. Sigue sin comprobar.

## Lo que esto NO dice

- **No sé cuándo se construyó `train.parquet`.** Que MassBank 2026.03 sea posterior es una
  suposición razonable (la competencia arrancó antes), pero **el solapamiento hay que medirlo, no
  asumirlo**: ese es el punto 1 de arriba.
- Los recuentos de los aportes salen de la página de releases de MassBank; las sumas por versión son
  mías, no las declara la página.
- **No he descargado ni un espectro.** Todo es lectura de páginas y artículos.
- Que los cianopéptidos estén en el test es **inferencia**: lo que hay de dato es que el anfitrión
  menciona microbios y que el test llega a 1.159 Da.
- No se tocó ningún archivo del repositorio ni ninguna submission.

Fuentes: [MassBank-data releases](https://github.com/MassBank/MassBank-data/releases) ·
[curación CyanoMetDB, bioRxiv 2026](https://www.biorxiv.org/content/10.64898/2026.01.12.698359.full.pdf) ·
[CyanoMetDB en Eawag](https://www.eawag.ch/en/department/uchem/projects/cyanometdb/)

---

## CERRADO el 12-dic 13:38 UTC por el hilo de experimentos

E-1 y E-2 **ya estaban hechos**. El experimento **E-B (10-dic)** cruzó
`markbarney/casmi26-massbank-open-202611` (MassBank abierto 2026-11, que es acumulativo, así que
incluye los aportes de 2026.03 y por tanto CyanoMetDB) junto con `sergiomalv open-msms`:
**431.528 espectros sin CASMI, sin Enveda y sin NIST**, contra las 607 consultas del panel.

Resultado: **9 aciertos nuevos de cabeza y 7 rotos, ninguno fuera del top-25. No se adoptó.**

O sea que el regalo de "espectros públicos posteriores al train" **ya se cobró y era casi nulo**.
No reabrir. Lo único que queda abierto de esta ronda es **E-3**, si el panel contiene péptidos o
depsipéptidos, y queda en **prioridad baja**.

Aprendizaje para mí: antes de proponer una fuente externa, preguntar al hilo de experimentos si ya
la cruzó. Las rondas 16 y 34 han llegado las dos a fuentes ya agotadas.
