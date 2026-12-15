# Ronda 47 — Qué diferencias de escritura **no** cuestan nada (resultado negativo, útil)

Fecha: 2026-12-12 (hora de Perú). Complemento de la ronda 46.
Medido con **RDKit 2026.03.3** y el orden oficial del scorer.

## Por qué

La ronda 46 encontró que **el tautómero sí puede cambiar la clave** en moléculas muy
tautomerizables. La pregunta inmediata es si hay **otras** diferencias de escritura que también
cuesten, porque los catálogos están llenos de ellas y cada una sería un paso de normalización que
habría que añadir al pipeline. La respuesta corta: **no, ninguna de las diez probadas.**

## Las diez pruebas

Cada fila es la misma molécula escrita de dos maneras que aparecen de verdad en los catálogos:

| Caso | Resultado |
|---|---|
| Nitro cargado `[N+](=O)[O-]` vs pentavalente `N(=O)=O` | **igual** (LQNUZADURLCDLV) |
| N-óxido cargado vs pentavalente | **igual** (UYPYRKYUKCHHIB) |
| Azida cargada vs no cargada | **igual** (UCSVJZQSZZAKLD) |
| Aromático `c1ccccc1O` vs Kekulé `C1=CC=CC=C1O` | **igual** (ISWSIDIOOBJBQZ) |
| Hidrógenos explícitos `[CH3][CH2][OH]` vs implícitos `CCO` | **igual** (LFQSCWFLJHTTHZ) |
| **Isótopo `[13CH3]CO`** vs normal | **igual** |
| **Deuterio `[2H]C([2H])([2H])CO`** vs normal | **igual** |
| Sulfóxido cargado `[S+][O-]` vs doble enlace `S=O` | **igual** (IAZDPXIOMUYVGZ) |
| Estereoquímica mejorada (grupo OR, `\|o1:1\|`) vs plana | **igual** (QNAYBMKLOCPYGJ) |
| Carboxilato `CC(=O)[O-]` vs ácido `CC(=O)O` | **igual** (QTBSBXVTEAMEQO) |

## Lo que se cierra con esto

- **No hay que normalizar** formas cargadas, nitro, N-óxidos, azidas, sulfóxidos, aromaticidad,
  hidrógenos explícitos ni estereoquímica mejorada. Cada paso de normalización que no hace falta es
  una forma más de romper el envío, así que esto es una lista de cosas que **no** hay que añadir.
- **Los isótopos son gratis.** El InChIKey guarda la información isotópica en el segundo bloque, y la
  métrica solo usa los primeros 14 caracteres. Así que una entrada deuterada o marcada con ¹³C del
  catálogo **casa con la molécula normal**. Eso tiene un efecto práctico: los patrones internos
  deuterados que llevan algunas bibliotecas **no** son candidatas inútiles, son duplicados bajo la
  clave (y por tanto puestos muertos, C-13 de la ronda 29).
- Junto con la ronda 23 (la carga sola no cambia la clave, el contraión sí) y la ronda 46 (el
  tautómero puede cambiarla), queda delimitado el mapa completo: **de todas las formas de escribir la
  misma molécula, las únicas dos que cuestan son el contraión y, en moléculas muy tautomerizables,
  el tautómero de partida.**

## Lo que esto NO dice

- **Son diez casos construidos por mí**, elegidos por ser los que más aparecen en los catálogos. No
  es una comprobación exhaustiva de todas las formas de escribir una molécula.
- Las moléculas de prueba son pequeñas a propósito (para aislar el efecto de la escritura del efecto
  del tope del enumerador, que es lo de la ronda 46). **En moléculas grandes, cualquiera de estas
  diferencias podría interactuar con ese tope**; no lo he probado.
- No se tocó ningún archivo del repositorio ni ninguna submission.

## Script

`/mnt/project-files/investigacion/representacion_invariancia_prueba.py`
