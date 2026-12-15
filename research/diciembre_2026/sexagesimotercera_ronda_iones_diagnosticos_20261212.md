# Ronda 63 — tres iones diagnósticos de flavonoides, traducidos a código y verificados

Fecha: 2026-12-12. Autor: hilo "Averiguar cómo es el test oculto".
Script: `iones_diagnosticos_flavonoides.py` (RDKit 2026.03.3, CPU, sin entrenar nada).
Fuente: *Systematic Characterisation of the Fragmentation of Flavonoids Using High-Resolution
Accurate Mass Electrospray Tandem Mass Spectrometry* (PMC11596855), tablas 1-3.

## Las reglas (dato de la fuente)

En **modo positivo**, tres iones del anillo A dicen cosas concretas de la estructura:

| ion | fórmula | masa exacta calculada | qué indica |
|---|---|---|---|
| 153 | C7H5O4⁺ | **153,0182** | dos OH en el anillo A **y** cetona en C-4 |
| 167 | C8H7O4⁺ | **167,0339** | un OH y un metoxi en el anillo A **y** cetona en C-4 |
| 151 | C8H7O3⁺ | **151,0390** | dos OH en el anillo A **y sin** cetona en C-4 (solo los flavanoles) |

## Traducido a código y verificado

Escribí el reconocedor sin SMARTS rígidos: localiza el anillo C (ciclo de 6 con exactamente un O
en el anillo), de ahí el anillo A (aromático de 6 fusionado al C por dos átomos), cuenta sus OH y
sus metoxi, y detecta el C=O exocíclico sobre el anillo C. Resultado sobre ocho flavonoides
conocidos, que **reproduce exactamente las asignaciones de la fuente**:

| compuesto | OH(A) | OMe(A) | cetona C-4 | ion predicho |
|---|---|---|---|---|
| quercetina (flavonol) | 2 | 0 | sí | 153,0182 |
| apigenina (flavona) | 2 | 0 | sí | 153,0182 |
| naringenina (flavanona) | 2 | 0 | sí | 153,0182 |
| genisteína (isoflavona) | 2 | 0 | sí | 153,0182 |
| catequina (flavanol) | 2 | 0 | **no** | **151,0390** |
| genkwanina | 1 | 1 | sí | **167,0339** |
| sakuranetina | 1 | 1 | sí | 167,0339 |
| rhamnetina | 1 | 1 | sí | 167,0339 |

## La limitación, que es grande y hay que decirla

**La regla no separa flavona de flavonol, de flavanona ni de isoflavona**: las cuatro dan 153.
No resuelve el caso de isómeros de igual fórmula dentro de las familias con cetona en C-4, que es
el caso difícil. Lo que sí separa:

1. **Presencia o ausencia de la cetona en C-4** (153 frente a 151).
2. **Metoxi en el anillo A frente a OH** (167 frente a 153). Esto sí es una distinción entre
   isómeros de igual fórmula real y frecuente: un metoxi en el anillo A y un OH + metilo en otro
   sitio pesan lo mismo y predicen iones distintos.

Es, por tanto, una **comprobación de consistencia barata**, no un clasificador. Δ ≥ 0 no está
garantizado porque reordena, así que solo tiene sentido como desempate donde la biblioteca calla.

## Lo medible, para experimentos

Entre los pares de candidatas de **igual fórmula** que hoy comparten una lista del top-25, en
cuántos **el ion diagnóstico predicho difiere**. Si son pocos, la línea se cierra en una pasada;
si son muchos, el espectro ya tiene la respuesta en 153 frente a 167 o frente a 151, y es un
desempate casi gratis. El script está escrito y verificado; solo hay que pasarle el pool.

## Lo que no afirmo

La fuente usa un **Orbitrap Elite con CID en rampa de 0 a 50 eV**, infusión directa, no un
timsTOF a 20/40/60 eV. Sus autores no dan tasas de error y muestran la discriminación de isómeros
**solo en tres pares**. Y las tres reglas son de flavonoides: no cubren los terpenoides, que según
la ronda 27 son el 47 % de la química que esperamos en la clase 3.
