# Ronda 84 — El regimen que queda: misma fórmula, otro esqueleto

Fecha: 12-dic-2026. Síntesis de las rondas 81-83 y una petición medible.

## Dónde quedamos

- El bloque mayor del margen es el salto de rango 2-3 a 1: **64 de 294** consultas (ronda 81).
- En **61 de 64** la cabeza equivocada ya tiene la fórmula correcta: la fórmula no arregla esto.
- En **42 de 64** el esqueleto es distinto, pero en **32 de esos 42** las dos moléculas coinciden
  en todas las propiedades gruesas (N, azúcar, anillos aromáticos, número de anillos, S,
  halógeno). El techo de un prior de clase es ~10 de 64 (ronda 83, corrigiéndome).

Queda un régimen bien definido: **misma fórmula, arquitectura distinta, propiedades gruesas
iguales**, y el canal espectral no separa. Eso es exactamente donde una similitud contra análogos
no puede resolver, porque la referencia más parecida comparte la clase pero no el armazón, y donde
se supone que resuelve un modelo de fragmentación **por candidato**.

## Lo que el motor ya tiene

`frozen_0465/engine2_casmi_engine.py`, línea 404, calcula cuatro rasgos de explicación de
fragmentos (`frag`, `frag_ad`, `frag_mean`, `frag_pol`) a partir de `pv.explain_score_adduct`, que
es MetFrag-lite con portadores de carga por aducto, desplazamientos de H y tolerancia 0,01 Da. Es
una implementación distinta de `frag_rescore.py`, el módulo con `PROVENANCE=False` que nunca corrió.
Antes de nada hay que confirmar cuál de los dos está realmente dentro de A y de B.

## Petición (barata, sobre datos guardados)

Sobre los features ya congelados de esas 42 consultas: ¿alguno de los cuatro rasgos de fragmentos
pone la verdad por encima de la cabeza, y en cuántas? Tres desenlaces, los tres informativos:

1. **Los separa en una fracción apreciable** → la señal existe y el ranker no la usa: es un
   problema de peso, barato.
2. **No los separa** → el canal de fragmentos no tiene resolución en este régimen, y la vía es la
   predicción por candidato (ISDB o ICEBERG), después del cierre.
3. **Los rasgos no están guardados por candidato** → se anota y se cierra.

Coste: una lectura de los features congelados y un conteo. Sin GPU, sin rerun, sin tocar el par
A+B. No puedo medirlo yo: los picos no están en mi contenedor.

## Lo que no hago

No propongo entrenar nada nuevo a dos días del cierre, ni un predictor de clase (su techo ya está
medido en ~10 de 64 y además fracasó en R53), ni un modelo de fragmentación propio.
