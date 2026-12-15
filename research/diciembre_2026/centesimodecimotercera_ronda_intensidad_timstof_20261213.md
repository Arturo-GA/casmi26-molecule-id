# Ronda 113 — Cuánto se degrada un predictor de intensidades fuera de su instrumento

Fecha: 2026-12-13. Fuente primaria de proteómica, aplicada por analogía y con el aviso
correspondiente.

## Por qué miré esto

B4 y los rasgos de fragmento de exp64 dependen de espectros **predichos** por modelos
entrenados con Orbitrap y QTOF (MassSpecGym es 98 % Orbitrap/QTOF; NIST'20 es HCD). Nuestro
test es **100 % Bruker timsTOF**. En la ronda 92 ya había buscado, sin éxito, una evaluación
publicada de similitud espectral en timsTOF para moléculas pequeñas. Esta vez busqué en
proteómica, donde timsTOF está mucho mejor estudiado.

## El dato

«Fragment ion intensity prediction improves the identification rate of non-tryptic peptides in
timsTOF», [bioRxiv 2023.07.17.549401](https://www.biorxiv.org/content/10.1101/2023.07.17.549401v2.full),
publicado en *Nature Communications* s41467-024-48322-0.

**Fidelidad de intensidad, modelo específico de timsTOF frente a modelo entrenado en Orbitrap**,
medida como fracción de espectros con ángulo espectral ≥ 0,9:

| | modelo timsTOF 2023 | modelo Orbitrap HCD 2020 |
|---|---|---|
| péptidos no trípticos | **26,3 %** | **2,4 %** |
| péptidos trípticos | **42,1 %** | **0,2 %** |

Es decir que el modelo entrenado en Orbitrap reproduce las intensidades de timsTOF entre
11 y 200 veces peor, según el subconjunto. Los autores también muestran un ejemplo concreto,
el péptido VEDPVTVEY, con ángulo espectral de 0,68 entre los dos instrumentos.

**Pero el efecto sobre la identificación es mucho menor.** En el reanálisis de HLA-I, el
aumento de péptidos únicos fue de 2,7 veces con el modelo de timsTOF frente a 2,2 con el modelo
CID de Orbitrap, y 2,8 frente a 2,5 excluyendo rasgos de tiempo de retención.

## La lectura, y es de dos filos

1. **Tempera cualquier expectativa basada en fidelidad de intensidad.** Si en proteómica un
   predictor fuera de instrumento acierta la intensidad en el 2 % de los casos, no hay razón
   para esperar que ICEBERG o GLACIER reproduzcan intensidades de timsTOF. Una mejora que
   persiga fidelidad de intensidad, como alinear energías de colisión, probablemente no se
   traduzca en puntaje.
2. **Pero no es razón para descartar el canal.** El mismo trabajo muestra que la
   identificación es mucho menos sensible que la métrica de intensidad: el modelo equivocado
   de instrumento todavía daba 2,2 veces más identificaciones. La señal útil está en qué
   fragmentos aparecen, no en cuánto miden.

## Lo que propongo medir

Para el canal in silico sobre consultas de timsTOF, sustituir la similitud ponderada por
intensidad por una **de presencia o de rango**: contar coincidencia de picos predichos sin
pesar por intensidad, o usar correlación de rangos en vez de coseno o entropía. Es un cambio de
una función, sin entrenar nada.

Se puede medir donde corresponde: **myco y mycoext son las únicas 74 consultas timsTOF del
panel limpio**, y np250 es timsTOF también. Si la variante de presencia gana en las 74 y no
pierde en np250, cumple la regla de los tres ejes que adoptamos en la ronda 88.

## Límites, y son grandes

- **Son péptidos, no metabolitos.** La fragmentación de péptidos en CID es mucho más regular
  que la de productos naturales, y los modelos comparados son Prosit, no ICEBERG. La
  transferencia es por analogía, no por evidencia directa. No he encontrado el equivalente para
  moléculas pequeñas, ni en la ronda 92 ni en ésta.
- Las cifras de identificación salen de un solo conjunto reanalizado, como reconocen los
  propios autores.
- Nuestra pila ya usa similitud de entropía con pesado por entropía, que amortigua el peso de
  los picos grandes. Parte del problema puede estar ya mitigado, y entonces el margen de la
  variante de presencia sería menor de lo que sugiere la tabla.
