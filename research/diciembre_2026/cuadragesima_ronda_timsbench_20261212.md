# Ronda 40 — TIMS-Bench: el panel limpio en timsTOF que nos falta puede existir, y es de Enveda

Fecha: 2026-12-12. Búsqueda web y lectura del repositorio por `raw.githubusercontent.com`.
`zenodo.org`, `massive.ucsd.edu` y `explorer.gnps2.org` están bloqueados desde este contenedor, así
que todo lo de descarga tendría que hacerse en la PC.

## 1. Qué busqué y por qué

La ronda 39 dejó esto: el test es todo timsTOF, nuestros dos paneles limpios son de otros
instrumentos, y el único panel en timsTOF (Myco, 51) probablemente está contaminado porque viene
de una biblioteca espectral. Fui a buscar si existe públicamente lo que nos falta: **espectros
MS/MS de productos naturales con estructura conocida, adquiridos en un timsTOF Bruker, que no
estén en el train de la competencia.**

## 2. Lo que encontré

**TIMS-Bench** (Rajkumar et al., 2026, bioRxiv 10.64898/2026.05.23.724673), y el detalle
importante: **es de Enveda**, el repositorio es `github.com/enveda/tims-bench`. Es decir, los
mismos que montaron la competencia, con lo que su configuración de adquisición es lo más parecido
al test oculto que hay en abierto.

Tres conjuntos con identidad conocida, los tres en **Bruker timsTOF Pro2**:

| Conjunto | Contenido | Accesión |
|---|---|---|
| **Productos naturales de planta** | **45 compuestos comerciales de origen vegetal**, 124–505 Da, cada uno corrido solo a 50, 100 y 200 ng en columna | MSV000101619 |
| ReFRAME | **4 723 estándares de fármacos** agrupados, con biblioteca espectral y de CCS | MSV000098263 |
| NIST SRM 1950 enriquecido | 126 metabolitos añadidos a plasma humano, cuatro concentraciones, 8 réplicas | MSV000101615 |

Y lo que lo hace barato: **los datos procesados están en Zenodo** (DOI 10.5281/zenodo.20816379),
no hay que procesar los crudos de MassIVE. En la estructura del repositorio figura el fichero
**`plant_spikein_lib.pq`**, que es la biblioteca del conjunto de plantas en parquet.

## 3. Qué podría darnos, y qué no

**Podría dar**: un panel de hasta 45 productos naturales con estructura conocida, en el
instrumento del test, adquiridos por Enveda. Es del tamaño de Rypar (43). Si una parte de esos 45
no está en el `train.parquet` oficial, esa parte es exactamente el panel que la ronda 39 dice que
nos falta: **limpio y del instrumento correcto**.

**El riesgo principal**: son **compuestos comerciales**, es decir productos naturales muy
conocidos y comprables, que es justo el tipo de molécula que suele estar en las bibliotecas
públicas y por tanto en el train. Mi expectativa honesta es que **la mayoría de los 45 estén en
el train** y queden pocos utilizables. Pero eso se contesta en minutos, no hay que adivinarlo.

**Lo que no da**: 45 consultas dan intervalos anchos, igual que Myco. No sustituye a los 243; los
complementa en el eje que falta.

## 4. El plan, con su punto de corte

1. **En la PC, bajar Zenodo 20816379** y leer `plant_spikein_lib.pq`. Sacar SMILES e InChIKey14 de
   los 45. Minutos.
2. **Cruzar con `train.parquet`** por InChIKey14. **Punto de corte: si quedan menos de 15 fuera
   del train, se abandona** y se anota el número como dato (sería además la confirmación de que no
   hay panel limpio en timsTOF disponible en abierto). Si quedan 15 o más, se sigue.
3. Comprobar que el parquet trae los MS2 y los metadatos que necesita nuestro pipeline: `ms2_mzs`,
   intensidades, `precursor_mz`, aducto, modo y energía. Si falta la energía, se trata como
   desconocida igual que hace el stack.
4. Correr el control 0,532 sobre esas consultas y medir, con el control de espectro donante.
5. Usarlo solo como **tercer panel**, reportado aparte, nunca promediado con los 243.

A dos días del cierre esto probablemente **no llega** para decidir las submissions de hoy, y lo
digo claramente. Pero los pasos 1 y 2 cuestan minutos y su resultado es informativo por sí mismo.

## 5. Otra cosa que vi y que no nos sirve, para que no se persiga

Uno de sus notebooks evalúa la **discriminación de isómeros estructurales por CCS** (movilidad
iónica) con la biblioteca ReFRAME. Es justo el problema donde está nuestro margen, y funciona. Pero
la ronda 31 ya cerró esa vía: `COMPETITION.md` dice que el test **excluye CCS y movilidad iónica a
propósito**. Que Enveda publique un benchmark donde la movilidad separa isómeros y a la vez la
quite del test sugiere que la quitaron precisamente porque resuelve demasiado. No es accionable,
pero explica el diseño.

## 6. Lo que no sé

- **No sé la licencia de los datos.** El repositorio cita Zenodo y las accesiones de MassIVE, pero
  no vi una licencia de datos. Hay que mirarla en Zenodo antes de usarlos. Para la regla que nos
  aplica (nada entrenado con NIST) no hay problema: el conjunto de plasma se llama "NIST SRM 1950",
  que es un **material de referencia certificado**, no la biblioteca espectral NIST. Son cosas
  distintas y conviene no confundirlas, pero por prudencia yo usaría solo el conjunto de plantas.
- No sé el tamaño de la descarga de Zenodo ni cuántos espectros MS2 hay por compuesto.
- No sé las fechas de depósito, así que no puedo saber si el train de la competencia pudo
  incluirlos. El cruce por InChIKey14 lo resuelve de todas formas.
- Los 45 son "compuestos comerciales de origen vegetal" según el artículo; no he visto la lista.

Fuentes:
- [TIMS-Bench, bioRxiv 2026](https://www.biorxiv.org/content/10.64898/2026.05.23.724673v1.full)
- [`enveda/tims-bench`, README](https://raw.githubusercontent.com/enveda/tims-bench/main/README.md)
- Datos procesados: Zenodo DOI 10.5281/zenodo.20816379
