# Ronda 66 — Propagación en red: la única fuente de información que no hemos tocado

Fecha: 2026-12-12. **Dato** = verificado con fuente; **inferencia** = mía.

## El hueco conceptual

**Dato (nuestro).** Todos los canales del stack son **por consulta**: puntúan una lista con su
espectro y nada más. Nunca usamos que las ~400 moléculas del test **vienen de los mismos
extractos**, así que la información de una consulta no se transfiere a sus vecinas.

**Dato (restricción operativa, del hilo de experimentos, hoy).** Lo que se puede medir en el
plazo es solo aquello que se calcula **fuera del pipeline sellado**, porque el replay guarda
puntajes ya calculados. Esta línea cumple la restricción: necesita similitud
consulta-consulta, los puntajes guardados y Tanimoto entre candidatos. Nada más.

## Dato: NAP (Network Annotation Propagation), *PLoS Comput Biol* 2018, 10.1371/journal.pcbi.1006089

**Mecanismo, en sus términos.** Dos modos, con la misma función (sigmoide, parámetros por
defecto α = 0.3, β = −9, γ = 0.6):

- **Fusion**, cuando un nodo vecino tiene coincidencia de biblioteca: combina el puntaje del
  candidato con un resumen espectral de los cosenos de biblioteca de sus vecinos y con la
  similitud química del candidato a ellos.
- **Consensus**, cuando hay pocas o ninguna coincidencia de biblioteca: en lugar de los
  cosenos usa **"la máxima similitud estructural de hasta los *n primeros* candidatos de cada
  nodo vecino"**, con Tanimoto sobre huellas extendidas de CDK.

**Cifras (banco de 5 467 espectros `[M+H]+`).** Rango medio de la estructura correcta: **14.7
con MetFrag solo, 4.7 con Fusion, 6.3 con Consensus**; rango mediano **5 → 1 → 2**; estructura
correcta en primer lugar **+29.0 % (Fusion) y +19.8 % (Consensus)** respecto a MetFrag; mejores
rangos en el top-20, +18.4 % y +13.0 %. En CASMI 2016, Fusion colocó 113 de 129 primeras en
positivo y 44 en negativo.

**Procedencia.** NAP **no tiene pesos entrenados**: es una fórmula con parámetros publicados.
Su banco de evaluación es NIST17, pero eso es evaluación ajena, no un artefacto que
importemos. No hay nada que nos prohíba la regla.

**Límites que el propio artículo declara, y que hay que respetar.**
- Fusion **exige** una coincidencia de biblioteca en un vecino directo.
- El parámetro *n-first* se ajusta por estudio, y **más no es mejor**: *n-first* = 1 dio más
  compuestos únicamente bien ordenados que valores de 5 a 20.
- Los resultados dependen de los parámetros de red, que cambian la conectividad.
- Con bases grandes como PubChem entran muchas moléculas sintéticas; por eso usaron bases de
  productos naturales.
- **Los flavonoides salieron peor, por la cantidad de isómeros.** Dato incómodo para nosotros:
  nuestras verdades son en buena parte polifenoles.
- Consensus y Fusion son complementarios: Consensus ordenó mejor el 6.9 % de las anotaciones y
  Fusion el 24.4 %.

## Propuesta N66 (censo primero; todo post-hoc, sin tocar el pipeline)

1. **Censo de conectividad (minutos, decide la línea).** Grafo consulta-consulta en el panel
   con coseno modificado, umbrales 0.6 y 0.7 y mínimo de picos compartidos. Contar cuántas de
   las **357 limpias** tienen al menos un vecino, y cuántas de las **49 ciegas**. Si la red está
   casi vacía, la línea se cierra con el número escrito y no cuesta nada más.
2. **Si hay conectividad: columna estilo Consensus.** Para cada candidato *c* de la consulta
   *q*: `nap_sim(c) = max` sobre vecinos *n* de `Tanimoto(c, top1(n))`, con **n-first = 1**, que
   es lo que su propia ablación favorece. Declarar que usamos huellas de RDKit y no las
   extendidas de CDK: es una diferencia, no una equivalencia.
3. **Fusión** con la convención Iter17 (z dentro de la lista sobre finitos, media de columna al
   ausente), **una sola λ** elegida en una mitad estratificada y leída en la otra. Sin filtrar.
4. **Criterio:** ΔMRR con IC95 > 0 en la mitad no usada, contra la pareja que se entrega, **más
   el control sobre las listas cubiertas**.
5. **Riesgo que hay que medir, no suponer: autorrefuerzo.** Si el top-1 del vecino está mal, la
   propagación difunde el error. Control natural: repetir el cálculo con los vecinos
   **permutados al azar** entre consultas. Si la permutación da la misma ganancia, lo que
   medimos es la densidad del catálogo, no la red.

**Inferencia sobre dónde puede ganar.** Como nuestra verdad suele estar ausente del catálogo,
la propagación no puede inventar la molécula; lo que puede hacer es **subir los análogos del
mismo esqueleto**, que es exactamente el bloque de rangos 2 a 25 (69 listas en 607). No espero
nada en las 85 fuera de lista.

## Fuentes

- *Propagating annotations of molecular networks using in silico fragmentation*,
  PLoS Comput Biol 14(4): e1006089 (2018),
  https://journals.plos.org/ploscompbiol/article?id=10.1371%2Fjournal.pcbi.1006089
- Documentación de GNPS para NAP: https://ccms-ucsd.github.io/GNPSDocumentation/nap/
- Trabajo posterior no leído aún: *Improving annotation propagation on molecular networks*,
  biorxiv 2022.11.04.514505.
