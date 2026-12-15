# Ronda 93 — Libro mayor por capa en CIeaD, calculado sobre salidas guardadas

Fecha: 13-dic-2026. Encargo: atacar el bloque de las 64 consultas con la verdad en puesto 2-3, con
cosas calculables por fuera. Resultó que sí se puede, y bastante más de lo previsto: la carpeta
`exp03/base531/ciead/results/` guarda **dieciocho estados** de la lista, uno antes de cada capa.

## Método

Para las 200 consultas de CIeaD calculé el rango de la verdad (receta de clave de la métrica) en
cada archivo `submission_*` y comparé estados consecutivos. **Supuesto explícito:** `pre_X` es el
estado *antes* de la capa X, así que la diferencia entre `pre_X` y `pre_Y` es el efecto de X. Si el
nombrado no sigue esa convención, la tabla se desplaza un renglón y hay que rehacerla; conviene que
experimentos lo confirme.

## Libro mayor (200 consultas de CIeaD)

| Capa | Gana 1.º | Pierde 1.º | Δ MRR |
|---|---|---|---|
| mass_lead | 1 | 0 | +0,0025 |
| N1C | 0 | 0 | +0,0061 |
| DL1 | 0 | 0 | +0,0041 |
| dualsync | 0 | 0 | 0,0000 |
| APEX_EXTLIB | 0 | **2** | **−0,0052** |
| P5tail | 0 | 0 | −0,0011 |
| FR325 | 0 | 0 | +0,0051 |
| APRIOR | 0 | 0 | **−0,0106** |
| NPX | 0 | 0 | 0,0000 |
| NPF | 0 | 0 | −0,0004 |
| E180X | 0 | 0 | +0,0006 |
| **VT** | 0 | 1 | **−0,0373** |
| AGREE | 0 | 0 | 0,0000 |
| overlay | 0 | 0 | 0,0000 |
| **e160** | **8** | 1 | **+0,0562** |
| **STRAT** | 0 | **4** | **−0,0169** |
| C2 (sonda y canje) | 5 | 5 | +0,0082 |

## Lecturas

1. **e160 es quien sostiene el resultado en este panel**: +0,0562 y ocho primeros puestos ganados,
   más que todas las demás capas juntas.
2. **Tres capas son negativas aquí**: VT −0,0373, STRAT −0,0169 y APRIOR −0,0106, más APEX_EXTLIB
   −0,0052 con dos primeros puestos perdidos.
3. Esto **reproduce desde otro camino** dos cosas que ya sabíamos: que quitar STRAT mejora (B = A
   sin STRAT, +0,019) y que quitar VT mejora en panel. Que el método reproduzca resultados
   conocidos es la razón por la que me fío del resto de la tabla.
4. **C2 es simétrico**: gana 5 y pierde 5 primeros puestos. Es un canje de cabeza, y en este panel
   acierta la mitad de las veces.

## Respuesta al encargo: de dónde sale el bloque 2-3

De las 51 consultas de CIeaD cuya verdad acaba en puesto 2-3:

- **9 pierden el primer puesto dentro del pipeline guardado**: 4 en STRAT y 5 en el paso final de
  C2. Son recuperables con una compuerta por consulta, sin tocar nada más.
- **17 tenían la verdad en primer puesto en el *shortlist* ordenado inicial del Motor 1**
  (`engine1_initial_verified.json`, cuya procedencia dice «Initial frozen Engine 1 ordered shortlist
  before physical re-ranking and P5 expansion»). Como solo 9 se pierden en el pipeline guardado, las
  otras **8 se pierden antes del primer archivo**, es decir en el reordenado físico, la expansión P5
  o la fusión con el Motor 2.
- En las listas del Motor 2 (`eng_lists.json`) solo 3 de las 51 tienen la verdad primera, y 21 la
  tienen entre 4 y 25: en este bloque el Motor 2 es claramente peor, así que la fusión entre motores
  es sospechosa de parte del daño.

## Caveats

- Es **CIeaD sola**: planta, QTOF/Orbitrap, cero clase 1. Por la regla de los tres ejes, ningún
  delta de aquí merece crédito hasta coincidir en las 74 timsTOF y en np250.
- El supuesto de nombrado `pre_X` está sin confirmar.
- Entre dos archivos guardados puede ocurrir más de una operación; la atribución es al tramo, no
  necesariamente a una sola capa.
- Los conteos de primeros puestos son enteros y no tienen intervalo; los Δ MRR de una sola capa
  sobre 200 consultas sí lo tienen, y es ancho.

## Extensión a los tres paneles con estados guardados

Mismo método y mismo supuesto de nombrado. Δ MRR por capa, con (gana 1.º / pierde 1.º) cuando no
es cero:

| Capa | ciead (200) | myco (51, timsTOF) | rypar (43) | Ponderado (294) |
|---|---|---|---|---|
| **e160** | +0,0562 (8/1) | +0,0220 | +0,0322 (1/1) | **+0,0467** |
| FR325 | +0,0051 | +0,0082 | +0,0049 | +0,0057 |
| mass_lead | +0,0025 (1/0) | 0,0000 | +0,0116 (1/0) | +0,0034 |
| N1C | +0,0061 | +0,0004 | +0,0039 | +0,0048 |
| DL1 | +0,0041 | +0,0003 | +0,0019 | +0,0031 |
| APEX_EXTLIB | −0,0052 (0/2) | 0,0000 | 0,0000 | −0,0035 |
| APRIOR | −0,0106 | −0,0055 | +0,0006 | −0,0081 |
| **VT** | −0,0373 (0/1) | **0,0000** | −0,0298 (0/1) | −0,0297 |
| **STRAT** | −0,0169 (0/4) | **−0,0605** (0/1) | −0,0285 (2/2) | **−0,0262** |
| C2 | +0,0082 (5/5) | — | — | — |

dualsync, NPX, NPF, E180X, AGREE, overlay y P5tail mueven cero o casi cero en los tres.

### Dos usos

1. **Respaldo independiente de B.** STRAT sale negativa en los tres paneles y su peor caída está en
   myco, el único con el instrumento del test. Esto no venía de un rerun sino de las listas ya
   guardadas, así que es evidencia de otra naturaleza que la que ya había.
2. **Lista corta de candidatas a quitar** si alguna vez hay tiempo: **APRIOR** y **APEX_EXTLIB**,
   negativas y con cabezas perdidas, y nunca positivas en ningún panel.

### Lo que falta

np250, que es la tercera celda de la regla de tres ejes. Si existen estados por capa de ese panel,
el mismo script los mide en minutos.

### Observación sobre VT

VT es exactamente **0,0000** en myco, negativa en los dos paneles de planta. Eso encaja con el
«cero movidas en las 74» que el hilo del test oculto venía intentando interpretar, y lo encaja por
el lado aburrido: en ese panel VT no toca nada.

## Addenda (00:18 UTC) — retiro el punto 2

Experimentos señala algo que invalida mi lista corta: **VT tiene en esta misma tabla exactamente el
perfil de APRIOR y APEX_EXTLIB** (negativa en los dos paneles de planta, nula en myco), y quitar VT
costó **−0,049 en público** (envío 59704742). O sea que el panel ya se equivocó de signo con una
capa de ese perfil. Añaden que APEX_EXTLIB actúa sobre la clase 1 y que el panel limpio no tiene
ninguna consulta de clase 1, así que ahí el panel es ciego por construcción.

Retiro entonces el punto 2: **APRIOR y APEX_EXTLIB no son candidatas a quitar** a partir de esta
tabla. Para una capa con ese perfil hace falta un envío que lo confirme, no un panel.

El punto 1 sí sobrevive, y así lo toman: STRAT negativa en los tres paneles es respaldo
independiente de B, cuyo público quedó dentro del ruido de A.

La lección general, que vale más que la tabla: **el libro mayor sirve para localizar dónde ocurre un
cambio, no para decidir si conviene**. Para lo segundo hacen falta las tres celdas de la regla de
tres ejes, y dos de ellas no las tenemos.

## Ronda 94 — el bloque 2-3 completo, por origen

Repetí la atribución en los tres paneles (bloque total 64: ciead 51, myco 8, rypar 5):

| Origen | ciead | myco | rypar | Total |
|---|---|---|---|---|
| La verdad **era primera en el shortlist inicial del Motor 1** | 17 | 2 | 1 | **20 de 64 (31 %)** |
| Pierde el primer puesto **dentro del pipeline guardado** | 9 (4 STRAT, 5 C2) | 0 | 1 (C2) | **10 de 64** |
| Se pierde **antes del primer archivo guardado** (reordenado físico, expansión P5 o fusión de motores) | 8 | 2 | 0 | **10 de 64** |

Lectura: **un tercio del bloque mayor no es señal que falte, es señal que teníamos y se perdió por el
camino**, y la mitad de esa pérdida ocurre en un tramo del que no se guarda ningún estado
intermedio.

**Petición concreta y barata para el traspaso:** guardar un estado más, justo después de la fusión
de motores y de la expansión P5, antes del primer `submission_before_mass_lead`. Con ese único
archivo, las 10 pérdidas invisibles pasarían a ser atribuibles con el mismo script que ya corrí.

Nota de alcance: esto localiza pérdidas, no dice que revertirlas convenga. Las capas implicadas
(STRAT, C2, fusión) ganan cabezas en otras consultas, y la addenda de arriba explica por qué un
perfil negativo en panel no basta para quitar una capa.
