# Ronda 81 — Dónde está el margen: medición propia sobre las listas finales

Fecha: 12-dic-2026. Hasta hoy trabajábamos con «el fallo es de recuperación de candidatas».
Decidí comprobarlo: reconstruí el rango de la verdad dentro de las listas finales de los tres
paneles con etiqueta y SMILES, usando la receta de clave de la métrica (tautómero canónico de
RDKit, InChIKey14).

## Dato

Listas de la base 0,531 (`*/base531/*/results/submission_reference.csv`):

| Panel | n | MRR@25 | Top-1 | Fuera del top-25 | 2-3 | 4-10 | 11-25 | Techo reordenar | Techo cobertura |
|---|---|---|---|---|---|---|---|---|---|
| CIeaD | 200 | 0,4562 | 63 | 41 (20,5 %) | 51 | 25 | 20 | **+0,3388** | +0,2050 |
| Myco (timsTOF) | 51 | 0,3073 | 10 | 14 (27,5 %) | 8 | 11 | 8 | **+0,4182** | +0,2745 |
| Rypar | 43 | 0,2539 | 8 | 22 (51,2 %) | 5 | 4 | 4 | +0,2345 | **+0,5116** |
| Los tres | 294 | 0,4008 | 81 | 77 (26,2 %) | 64 | 40 | 32 | **+0,3373** | +0,2619 |

«Techo reordenar» es lo que se ganaría si **todo lo que ya está en la lista** subiera al primer
puesto. «Techo cobertura», lo que se ganaría si **todo lo ausente** entrara en primer puesto.
Los dos son cotas superiores imposibles; lo que importa es su tamaño relativo.

## Inferencia

1. **El margen mayor está dentro de la lista, no fuera.** En el conjunto de 294, reordenar vale
   1,29 veces más que recuperar candidatas. En Myco, que es el único panel con el instrumento del
   test, vale 1,52 veces más.
2. **El bloque más grande es el salto de rango 2-3 a 1**: 64 de 294 consultas (21,8 %). Solo
   subir esas al primer puesto valdría del orden de +0,14 de MRR en CIeaD.
3. **«El fallo es de recuperación» es cierto en Rypar y falso en los otros dos.** Rypar tiene el
   51,2 % de sus verdades fuera del top-25 y es el único donde la cobertura domina. Esa
   generalización probablemente salió de casos tipo Rypar.

## Caveats, que aquí importan

- Mi receta de clave no es idéntica al evaluador oficial: uso RDKit 2026.09.3 y él fija
  2026.03.3, y además compara composición de átomos pesados y tolera ciertos protómeros. Los
  rangos pueden moverse algo.
- Son las listas de la base 0,531, no las del par A+B que se va a entregar.
- Un techo no es una ganancia. Nadie reordena perfecto. Lo que la tabla dice es dónde buscar, no
  cuánto hay.

## Consecuencia práctica

Si queda tiempo para una sola cosa, mirar el salto 2→1, no el relleno de los puestos 11-25. Y
toda propuesta de cobertura debería declarar sobre qué población actúa, porque la mitad de la
cobertura perdida del conjunto vive en 43 consultas de Rypar.
