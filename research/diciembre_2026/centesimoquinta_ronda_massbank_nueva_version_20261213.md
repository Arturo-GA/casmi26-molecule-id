# Ronda 105 — MassBank 2025.05.1 frente al MassBank que ya tenemos

Fecha: 2026-12-13. Búsqueda externa, con una comprobación contra el repo.

## El dato

El artículo de referencia de MassBank, *«MassBank: an open and FAIR mass spectral data
resource»* ([PMC12807615](https://pmc.ncbi.nlm.nih.gov/articles/PMC12807615/)), declara para
la release **2025.05.1**:

- **119 845 espectros** de **18 529 compuestos únicos** por InChI, de 53 contribuyentes.
- 82,3 % son MS2, es decir del orden de 98 600 registros de MS/MS.
- Descarga: archivos de texto en el repositorio `MassBank/MassBank-data` de GitHub, con
  release etiquetada y DOI; la 2025.05.1 está archivada en Zenodo con DOI
  10.5281/ZENODO.15341877 y en Software Heritage. **Cada release incluye exportaciones de
  todos los espectros en JSON y en dos variantes de MSP.**
- Licencia: el artículo dice que cada registro «incluye información explícita de licencia»,
  pero **no declara una licencia única para los datos**. Hay que mirarla registro a registro.

Ahora lo comparé con lo que ya tenemos. La tabla `ingest_lib` de
`research/nist_update/COMPETITION.md`, línea 97, dice que la fuente `massbank` aporta al
`train.parquet` de la competencia:

| | espectros | estructuras |
|---|---|---|
| MassBank dentro de `train.parquet` | 101 727 | **9 180** |
| MassBank release 2025.05.1 | 119 845 | **18 529** |

**La diferencia en estructuras es de unas 9 300, o sea el doble.** Si una parte de esas
estructuras tiene espectros de referencia públicos que nuestra biblioteca no contiene, eso es
material de clase 1 directo, que es justo la clase donde el emparejamiento de biblioteca
funciona y que el test tiene en un 16-28 % según el sondeo del leaderboard.

## Permiso

Está permitido. La regla general de la competencia, línea 39 de COMPETITION.md, dice:
«Se permiten datos externos públicos y gratuitos, incluidos modelos preentrenados.» La lista
explícita (PubChem, COCONUT, CFM-ID 4, MassSpecGym, Enveda-180) son ejemplos, no un cierre.
MassBank es un consorcio curado, no NIST, así que no cae en la prohibición. Lo que sí hay que
revisar es la licencia por registro antes de incorporar cualquier subconjunto.

## La medición que propongo

Barata y de sólo lectura: bajar la release 2025.05.1 (texto y MSP/JSON, no son gigabytes
como ISDB), calcular el InChIKey14 canónico de sus compuestos con la receta del scorer, y
cruzarlo contra dos cosas:

1. Las claves de nuestra biblioteca actual, para contar cuántas estructuras con espectro de
   referencia público nos faltan.
2. Las verdades de los paneles y de np250, para ver si alguna de las que fallamos tiene
   espectro público que no estamos usando.

Si el cruce (1) da un número pequeño, la veta se cierra en una tarde. Si da miles, hay un
canal de clase 1 sin explotar a dos días del cierre.

## Límites, explícitos

- **Las dos cifras pueden no ser comparables.** Enveda filtra por adulto, modo de ionización,
  número mínimo de picos y probablemente más; su «9 180 estructuras» puede ser el resultado de
  ese filtro sobre la misma base, no una versión más vieja. No afirmo que falten 9 300
  estructuras; afirmo que la diferencia declarada es de ese orden y que hay que medirla.
- Enveda ingirió MassBank en algún momento de 2026; no sé qué release usó. El artículo que leí
  describe la 2025.05.1, anterior a eso, así que la hipótesis más probable es filtrado, no
  antigüedad. Aun así el cruce es el que decide.
- No pude bajar nada desde aquí: `api.github.com` responde 403 para repositorios fuera del
  alcance de esta sesión, y Zenodo está bloqueado por el proxy. La descarga tiene que hacerla
  la máquina de Arturo.
- Un espectro de referencia público sirve sólo si el instrumento y la energía son utilizables
  por nuestro emparejador. MassBank es mayoritariamente Orbitrap y QTOF; el test es 100 %
  Bruker timsTOF. Ese desajuste de plataforma es el mismo que ya limita el panel.

## Lo que no logré cerrar en esta ronda

Busqué si existe una regla publicada para alinear energías de colisión entre plataformas
(QTOF/Orbitrap frente a timsTOF) que permitiera usar mejor los espectros públicos. Lo que hay
es la serie de trabajos de Révész y colaboradores sobre QTOF frente a Orbitrap en proteómica
y metabolómica, y la copia abierta en HAL devuelve acceso denegado desde aquí. No encontré
ninguna regla publicada que incluya timsTOF. Lo dejo como pregunta abierta, no como hallazgo.

---

## Corrección de la ronda 105

El thread de experimentos corrigió la comparación, y tienen razón. La biblioteca externa
(`extlib`) que ya usan A y B **incluye una parte de MassBank**: la revisaron esta semana, le
quitan 117 filas de NIST14 y la parte de MassBank no tiene NIST. Por lo tanto la comparación
que vale no es «9 180 de train frente a 18 529», sino **train ∪ extlib frente a 18 529**, y
mi número de 9 300 estructuras faltantes queda sin fundamento hasta que se haga ese cruce.

Además aportaron dos datos que bajan mucho la expectativa de este canal: `extlib` **no
contiene ninguna de las 357 verdades limpias**, y en el subpanel donde sí pesa (17 consultas
limpias con `lib_max` ≥ 0,825) acierta **0 de 17**. Es decir que ampliar la biblioteca externa
ya demostró no servir en el único sitio donde se puede medir.

Mantengo el pedido sólo como último de la cola: el recuento de estructuras de MassBank
2025.05.1 ausentes de train y de extlib. Si ese número es pequeño, la veta se cierra del todo.
