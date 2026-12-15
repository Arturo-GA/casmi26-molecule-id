# Ronda 118 — Por qué la «mejor veta» de otro equipo no nos sirve, y qué implica

Fecha: 2026-12-13. Síntesis de la ronda 116 con nuestras propias mediciones. Sin cómputo nuevo.

## La tensión

`Mathys-Gouverneur/Enveda-CASMI-2026` llama a la brecha de instrumento **«the strongest
angle»**: el test es 100 % timsTOF, las únicas dos bibliotecas con timsTOF en `train.parquet`
son `enveda-180` (1,15 M espectros, 182 941 moléculas) y `enveda-np-examples` (1 184 espectros,
250 moléculas), y el tutorial oficial excluye la primera con un filtro de una línea que todo el
campo heredó. Su primer experimento propuesto es comparar recuperación con referencias públicas
frente a referencias de Enveda.

Nosotros **ya** explotamos `enveda-180`, por la capa E180X. Y en mi libro mayor de la ronda 93,
E180X aporta prácticamente nada:

| Panel | ΔMRR de E180X |
|---|---|
| CIeaD (200) | **+0,0006** |
| myco (51) | ~0 |
| rypar (43) | ~0 |

O sea que la veta que otro equipo considera la más fuerte, en nuestros paneles no mueve la aguja.

## La explicación, y está en nuestro propio documento

`research/nist_update/COMPETITION.md`, línea 92, describe `enveda-180` así: «mismo timsTOF que
el test, **pero química sintética tipo fármaco**».

Ahí está la reconciliación. `enveda-180` es la única biblioteca grande con el instrumento
correcto **y con el espacio químico equivocado**. Nuestros paneles son fitoquímica (CIeaD,
rypar), dafnanos (mfsa) y hongos (myco). Un emparejamiento de biblioteca contra moléculas tipo
fármaco no va a encontrar un flavonoide glicosilado por mucho que el instrumento coincida.

Y al revés: `enveda-np-examples` sí tiene instrumento y química correctos, y es exactamente
np250, el único panel que ha predicho el público según dos fuentes independientes. Pero son 250
moléculas, no una biblioteca.

## Qué implica, y es lo útil de la ronda

**El campo tiene que elegir entre instrumento correcto y química correcta, y no hay opción que
tenga las dos a escala.**

- Instrumento correcto, química equivocada: `enveda-180`, 182 941 moléculas tipo fármaco.
- Química correcta, instrumento equivocado: GNPS, MassBank, RIKEN, MoNA, MSDIAL, SpectraVerse,
  con medianas de 9 a 57 picos frente a los 230 del test.

Eso tiene dos consecuencias para nosotros:

1. **La corrección de densidad de picos de la ronda 116 sube de prioridad.** Si para una consulta
   de producto natural estamos obligados a usar bibliotecas con el instrumento equivocado, el
   desajuste de soporte (230 picos frente a 11) es el impuesto que pagamos en cada una de esas
   comparaciones. Corregirlo no requiere datos nuevos.
2. **Confirma por qué el techo de clase 1 es bajo para nosotros.** La clase 1 es «existen
   espectros de referencia públicos», y los públicos son del instrumento equivocado. El sondeo
   del leaderboard estimaba 16-28 % de clase 1 en el test; para esa fracción tenemos referencias
   de química correcta pero con una décima parte de los picos.

## Lo que no afirmo

- No he medido qué cuesta la brecha de instrumento en recuperación; nadie lo ha medido en el
  registro público, y el propio autor lo reconoce como pendiente.
- E180X es una capa incremental: `enveda-180` podría estar ya dentro del canal de biblioteca de
  los motores, y entonces el +0,0006 sería sólo lo que añade la capa por encima, no el valor
  total de la biblioteca. Eso lo sabe el thread de experimentos, yo no.
- «Química sintética tipo fármaco» es la caracterización de nuestro propio `COMPETITION.md`, no
  una medición mía sobre los 182 941 esqueletos.
