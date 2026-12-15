# Ronda 33 — Cómo atacar la cola de masa alta: desglicosilación

Fecha: 2026-12-12 (hora de Perú). Hilo: "Averiguar cómo es el test oculto".
Continúa las rondas 31 y 32. Todo lo numérico está **calculado con RDKit 2026.03.3**, no recordado.

## El razonamiento

- **[dato oficial]** El test llega a 1.159 Da, con mediana 348 (ronda 31).
- **[dato]** En la banda alta, el único canal del pool que puede cubrirla es COCONUT, y COCONUT
  marca con un descriptor la presencia de restos de azúcar (ronda 32).
- **[inferencia]** En productos naturales de plantas, de 700 a 1.159 Da se llega casi siempre
  **colgando azúcares de una aglicona más pequeña**, y la aglicona suele estar en el tramo de
  300-500 Da, que es justo donde el pipeline ya funciona.

Si eso es así, la cola alta no hay que resolverla de cero: hay que **quitarle los azúcares,
identificar la aglicona con lo que ya tenemos, y volver a ponérselos**.

## Las pérdidas neutras, calculadas

Construidas como moléculas reales y pesadas con RDKit (masa monoisotópica de la molécula menos el
H₂O de condensación):

| Resto | Fórmula de la molécula libre | Molécula intacta | **Pérdida neutra** |
|---|---|---|---|
| Hexosa (glucosa, galactosa) | C6H12O6 | 180,0634 | **162,0528** |
| Desoxihexosa (ramnosa, fucosa) | C6H12O5 | 164,0685 | **146,0579** |
| Pentosa (xilosa, arabinosa) | C5H10O5 | 150,0528 | **132,0423** |
| Ácido glucurónico | C6H10O7 | 194,0427 | **176,0321** |
| Malonilo | C3H4O4 | 104,0110 | **86,0004** |
| Acetilo | C2H4O2 | 60,0211 | **42,0106** |
| Agua | H2O | 18,0106 | **18,0106** |

Coinciden con los valores canónicos de la literatura, pero aquí están **calculados**, no citados.

## El puente aritmético

Combinando de una a cuatro unidades de esos seis restos salen **209 combinaciones que dan 181 sumas
distintas**, de 42,0106 a **704,1284 Da**. En el tramo útil (200 a 820 Da) hay **167 sumas
distintas**. Solo **4 pares** caen a menos de 0,01 Da uno de otro, o sea que a 10 ppm sobre 900 Da
las sumas son casi todas distinguibles.

Ejemplos: `hex` = 162,0528; `hex+dhex` = 308,1107 (el patrón rutinósido/neohesperidósido);
`hex+hex` = 324,1056; `hex+hex+dhex` = 470,1635; `hex+hex+hex+hex` = 648,2112.

**Consecuencia:** una aglicona de 450 Da más cuatro hexosas llega a 1.098 Da, dentro del rango del
test. Toda la cola alta es alcanzable desde agliconas del tramo bueno con cuatro unidades o menos.

## Las dos formas de usarlo, y cuál recomiendo

**(a) A ciegas, por masa.** Para cada consulta por encima de ~600 Da, generar las ~167 masas de
aglicona implícitas y buscar cada una en el pool. Funciona, pero multiplica el trabajo por 167 y
mete ruido.

**(b) Guiada por el espectro, que es la buena.** Un glicósido fragmenta perdiendo sus azúcares, así
que **el propio espectro dice qué pérdidas ocurrieron**: basta mirar si hay un pico en
`precursor − 162,0528`, `− 146,0579`, `− 132,0423`, `− 176,0321` o en sus sumas, a 10 ppm. Eso
reduce las 167 posibilidades a un puñado, y además **el tramo de baja masa del espectro del
glicósido contiene el espectro de su propia aglicona**, que es lo que la biblioteca sí reconoce.

## El diagnóstico que decide si esto vale algo (barato, hoy)

Antes de implementar nada, una sola medición dice si la hipótesis es cierta:

1. Sobre `enveda-np-examples` (los 250 productos naturales en el mismo instrumento que el test) y
   sobre el `test.parquet` visible, tomar los espectros con **precursor por encima de 600 Da**.
2. Contar qué fracción tiene **al menos un pico** a `precursor − L` dentro de 10 ppm, para L en
   {162,0528; 146,0579; 132,0423; 176,0321} y sus sumas de hasta cuatro unidades.
3. Contar también, en `enveda-np-examples` (donde la estructura es conocida), **cuántas de esas
   moléculas son efectivamente glicósidos**, y si la aglicona implícita por la pérdida observada
   coincide con la aglicona real.

Los tres resultados son accionables:
- **Si la fracción es alta**, la cola alta tiene una ruta barata y hay que construirla: buscar la
  aglicona en la biblioteca y reglicosilar con las ediciones que ya tiene el bloque VT.
- **Si es baja**, la inferencia de la ronda 31 sobre glicósidos está mal y hay que mirar la cola
  alta de otra manera. Sabremos que no es por ahí, que también vale.

## Encaje con lo que ya hay

El bloque VT **ya hace ediciones de este tipo** (añadir y quitar azúcares está entre sus ~25
reglas, ronda 12), y R-1 de la ronda 15 propone insertarlo condicionalmente en los puestos 23-25.
Lo que esta ronda añade es **cuándo dispararlo y con qué edición concreta**: no a ciegas, sino
cuando el espectro muestra la pérdida, y con la unidad que la pérdida indica.

## Lo que esto NO dice

- **Que la cola alta del test sean glicósidos es inferencia mía**, igual que en la ronda 31. El
  diagnóstico de arriba existe precisamente para comprobarlo o tirarlo.
- Las pérdidas están calculadas para los restos **más comunes**. Hay muchos más (sulfatos,
  prenilos, ácidos cinámicos) y no he enumerado nada exhaustivo.
- No he medido ningún espectro: no tengo `train.parquet` ni `test.parquet` en este contenedor.
- Las sumas de cuatro unidades suponen que todas las unidades son de esos seis tipos; un glicósido
  con un azúcar raro no cae en la rejilla.
- No se tocó ningún archivo del repositorio ni ninguna submission.

## Script

`/mnt/project-files/investigacion/azucares_perdidas.py` — reproduce la tabla con
`PYTHONPATH=/tmp/rd0303 python3 -I`.
