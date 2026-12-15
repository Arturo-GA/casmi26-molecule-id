# Ronda 39 — Nuestro instrumento de decisión mide en el instrumento equivocado

Fecha: 2026-12-12. Todo de ficheros del repo.

## 1. El hallazgo

El test es **todo timsTOF Bruker**, un solo instrumento. De nuestros paneles, `RESULTADOS_20261208.md`
dice textualmente:

> *"El panel Myco comparte la familia instrumental timsTOF con los ejemplos públicos de Enveda."*

Y en `exp57`: *"Myco, el único de esos cuatro paneles con timsTOF identificado"*.

Es decir: **de las 294 consultas con las que decidimos, solo 51 están en el instrumento del
test.** Las 243 de Rypar y CIeaD, que son las limpias (verificado en la ronda 36), vienen de otros
instrumentos.

## 2. Por qué importa, con los números de exp64

El control con espectro donante de exp64 aísla la parte de la ganancia que **sí depende del
espectro de la consulta** (se sustituye el espectro por el de otra molécula con el mismo aducto y
masa). Desglosado por panel, de `exp64/results.json`, brazo `actual_ice_tail_frnet`:

| Panel | Instrumento | ΔMRR vs base | **ΔMRR vs control con donante** | Listas cambiadas vs donante |
|---|---|---|---|---|
| Rypar, 43 | otro | +0,03295 | **0,00000** | **0** |
| CIeaD, 200 | otro | +0,02519 | **+0,00333** | 13 |
| **Myco, 51** | **timsTOF** | +0,02344 | **+0,02288** | 6 |
| Las 294 | mezcla | +0,02602 | +0,00624 | 19 |

La lectura es incómoda y clara: **la parte de la ganancia que depende del espectro aparece casi
solo en el panel que comparte instrumento con el test.** En Rypar es exactamente cero: el
resultado es idéntico con el espectro verdadero y con el de otra molécula. En CIeaD es tres
milésimas. En Myco es **+0,0229**, siete veces el promedio de las 294.

Y al promediar las 294, Myco pesa 51 de 294, un 17 %, así que su señal queda diluida: el
+0,02288 de Myco se convierte en +0,00624 al mezclarlo con dos paneles donde la señal espectral
es nula.

## 3. Lo que esto implica para las 48 horas que quedan

1. **Nuestro instrumento de decisión está sesgado contra exactamente lo que queremos medir.**
   Cualquier mejora que funcione por el espectro y no por el prior se va a ver pequeña o nula en
   los 243 limpios, y grande en los 51 de Myco. Si se decide por el promedio de 294, se
   descartarán mejoras que sí sirven para el test.
2. **La ronda 32 dijo que B tiene que diferenciarse por algo que dependa del espectro.** Si eso
   es cierto, el panel donde hay que medir B es Myco, no el promedio.
3. **Pero Myco tiene dos problemas serios**: n = 51, con intervalos pareados anchos (el de exp23
   fue [−0,01983, +0,04858] para un ΔMRR de +0,01037, cruza cero); y **no he encontrado censo de
   contaminación para Myco**, mientras que Rypar y CIeaD sí lo tienen y salen limpios. Myco viene
   de MycoMSBase, que es una biblioteca espectral, así que sus moléculas probablemente **sí tienen
   espectros de referencia públicos**, lo que las acerca a la clase 1 y las haría contaminadas.

**Conclusión honesta: no tenemos ningún panel que sea a la vez limpio y del instrumento del
test.** Rypar y CIeaD son limpios y de otro instrumento; Myco es del instrumento correcto y
probablemente contaminado. Esa es una limitación de fondo de nuestra evidencia, no un detalle.

## 4. Lo que pido

1. **Censar Myco igual que Rypar y CIeaD**: `in_train` y filas de referencia en GNPS/MassBank para
   sus 51 moléculas. Si sale limpio, Myco pasa a ser el panel más valioso que tenemos a pesar de
   su tamaño, porque es el único del instrumento del test. Si sale contaminado, hay que decirlo y
   dejar de usarlo como evidencia de transferencia.
2. **Al decidir B, reportar los deltas por panel y contra el control con donante**, no solo el
   promedio de las 294. Un +0,02 en Myco contra donante vale más que un +0,02 en las 294 que se
   evapora contra el donante.
3. Si Myco resulta contaminado y no hay forma de construir un panel limpio en timsTOF a dos días
   del cierre, entonces hay que asumir explícitamente que **no podemos medir la parte espectral**
   y decidir B por otro criterio, por ejemplo por diversidad de mecanismo respecto a A.

## 5. Lo que no sé

- No sé si las 51 de Myco están en el `train.parquet` oficial ni si tienen referencia pública. Es
  la pregunta 1 y no la puedo contestar desde aquí.
- El control con donante no es perfecto: sustituye el espectro por el de otra molécula con el
  mismo aducto y masa, así que conserva parte de la información (precursor, aducto). Mide la
  dependencia del patrón de fragmentos, no de toda la información espectral.
- `exp64` es una intervención concreta; no he comprobado si el mismo patrón por instrumento se
  repite en otros experimentos con control de donante. Si se repite, el argumento se refuerza
  mucho; si no, puede ser una peculiaridad de exp64.
- Rypar con cero listas cambiadas frente al donante puede deberse a que la intervención apenas
  toca ese panel, no necesariamente a que la señal espectral sea nula ahí.
