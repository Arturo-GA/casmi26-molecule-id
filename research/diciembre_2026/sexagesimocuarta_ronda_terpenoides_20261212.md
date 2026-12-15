# Ronda 64 — para terpenoides no hay regla publicada que separe isómeros de igual fórmula

Fecha: 2026-12-12. Autor: hilo "Averiguar cómo es el test oculto".
Fuente: *Development of a Tandem Mass Spectral Library for the Detection of Triterpenoids in Plant
Metabolome Based on Reference Standards*, Plants 2024, 13, 3278 (PMC11644824), biblioteca de 44
patrones medidos en Bruker maXis II QTOF, positivo, rampa 25-62,5 eV y MS/MS fijo a 10, 20, 30 y
40 eV.

## Por qué importa esta ronda

La ronda 27 estimó que los terpenoides son el **47 %** de la química que cabe esperar en la clase 3
(frente al 16 % de los ejemplos públicos de Enveda). Si existiera una regla de fragmentación que
separara terpenoides isoméricos, sería la señal más valiosa del proyecto. La fui a buscar.

## Lo que hay (dato)

Reglas de **clase**, no de isómero, en modo positivo:

| rasgo | señal |
|---|---|
| oleanano con OH en C-3 | pérdida prominente de agua, [M+H−H₂O]⁺ |
| oleanano y ursano con carboxilo | [M+H−HCOOH]⁺ y/o [M+H−H₂O−HCOOH]⁺ |
| esqueleto simple con OH en C-3 y carboxilo en C-22 | **m/z 249,1856** por retro-Diels-Alder |
| iones de RDA | **m/z 191,1803** ([M+H−2H₂O−CO]⁺) y **m/z 203,1807** ([M+H−H₂O]⁺) |
| ursano con OH en C-2 y C-3 | m/z 425, [M+H−H₂O−CO]⁺, a 20 eV |
| ursanos | algunos con pico base en **m/z 205** por RDA, con 203 también presente |
| lupano | pérdidas de sustituyentes más 191 y 203, por vías **no** RDA |
| friedelano | un solo compuesto, sin regla |
| damarano | no cubierto |

## Lo que NO hay, y es la conclusión

**Los autores no reportan ninguna manera de distinguir ácido oleanólico de ácido ursólico por
MS/MS**, que es el par isomérico arquetípico (misma fórmula, esqueletos distintos). Los dos están
en su biblioteca de 44 patrones y **comparten las mismas pérdidas de agua y de HCOOH**. La
biblioteca los separa por **tiempo de retención**: 10,51 min frente a 10,7 min.

Eso es decisivo para nosotros porque **el test no da tiempo de retención y el anfitrión excluyó la
movilidad iónica a propósito** (confirmado por experimentos el 12-dic). Las dos muletas que usa la
literatura para este problema **no están disponibles**, y además los iones de RDA (191, 203, 205)
**se solapan entre clases**: lupanos los dan por otra vía.

## Qué hacer con esto

1. **No invertir los dos días que quedan en discriminación de isómeros de terpenoides.** No es que
   nuestro pipeline lo haga mal: es que con MS/MS a solas no está resuelto en la literatura, y las
   señales que lo resuelven (RT, movilidad) no están en los datos.
2. Lo que queda son reglas de **clase**, que no eligen entre isómeros pero sí pueden **expulsar**
   candidatas incompatibles: una candidata sin carboxilo en una consulta con [M+H−HCOOH]⁺ claro es
   dudosa. Eso es un filtro, no un desempate, y **reordena**, así que a este margen (ronda 60) solo
   cabe como desempate donde la biblioteca calla.
3. Explica a posteriori por qué R28, R30, R31 y el estudio de isómeros del `CLAUDE.md` daban
   mejoras de componente que no trasladaban: el techo de la señal es bajo, no el del método.

## Lo que no afirmo

No he revisado toda la literatura de terpenoides, solo esta biblioteca de referencia y el
preprint de TIMS-Bench. Puede existir una regla publicada que no he encontrado. Y las clases de
diterpenos y sesquiterpenos, que también abundan, no están cubiertas por esta fuente.
