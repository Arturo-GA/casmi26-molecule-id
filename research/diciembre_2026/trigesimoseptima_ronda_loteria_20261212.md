# Ronda 37 — Cuánto vale una mejora pequeña: la lotería del bloque empatado

Fecha: 2026-12-12. Simulación propia, hecha aquí, con supuestos explícitos. **Es un modelo, no
una predicción**, y la conclusión depende de los supuestos, que doy todos. Scripts en
`r37_loteria/`.

## 1. Por qué esta cuenta importa más que cualquier idea nueva

El censo de la ronda 23 dejó esto: 7 304 equipos, bronce en el puesto **730**, plata en el 365.
El bloque de 0,532 va del **424 al 1 458** (1 035 equipos) y nosotros estamos en el **637**. O
sea, **el corte de bronce atraviesa nuestro empate**, y estamos dentro por antigüedad de envío,
no por puntaje.

En la ronda 21 dije que nada por debajo de ~0,012 se distingue en el tablero público. Eso sigue
siendo cierto, pero **lo apliqué mal**: es una afirmación sobre *detectar* una mejora en el
público, no sobre si *vale*. Las medallas se reparten en el privado, con ~276 moléculas. Una
mejora real que no podemos ver en el público sigue pagando en el privado. Esta ronda cuantifica
cuánto.

## 2. El modelo por molécula

MRR@25 por molécula es 1/puesto, o 0 si la verdad no está en las 25. Ajusté una distribución de
puestos compatible con un MRR medio de 0,53:

| Puesto | 1 | 2 | 3 | 4 | 5–10 | 11–25 | fuera |
|---|---|---|---|---|---|---|---|
| Probabilidad | 0,44 | 0,09 | 0,05 | 0,035 | 0,08 | 0,075 | 0,23 |

Da media **0,5263** y desviación por molécula **0,4418**. De ahí:

| Moléculas | Error estándar de la media |
|---|---|
| 130 (público) | **0,0387** |
| 276 (privado) | **0,0266** |
| 400 (todo) | 0,0221 |

Confirma la ronda 21 por otra vía: el ruido del público es de ~0,039, así que diferencias de
milésimas allí no significan nada.

## 3. Modelo A: lotería entre 1 035 equipos independientes

Si los 1 035 del bloque tuvieran listas distintas con correlación `rho` entre ellas, las plazas
de bronce dentro del bloque son 730 − 423 = **307 de 1 035, el 29,7 %**.

| Mejora real | P(medalla), rho = 0,80 | P(medalla), rho = 0,95 |
|---|---|---|
| **0,000** | **29,9 %** | **29,4 %** |
| 0,002 | 35,7 % | 41,7 % |
| 0,005 | 45,5 % | 61,9 % |
| **0,010** | **61,5 %** | **87,3 %** |
| 0,015 | 76,9 % | 97,6 % |
| 0,020 | 87,7 % | 99,8 % |
| 0,030 | 97,5 % | 100,0 % |

## 4. Modelo B: el bloque es el mismo notebook

La ronda 23 ya razonó que un empate de 1 035 equipos en tres decimales no es casualidad: es la
receta pública del 0,532 publicada en el foro. Si sus listas son casi idénticas, su puntaje
privado también lo será, se repartirán en una banda contigua de puestos y el desempate será por
antigüedad. Nuestra posición dentro del bloque es la 213.ª, así que para bronce hace falta que
**no más de 516 equipos superen al bloque en privado**.

Modelando los 629 equipos de 0,531 como el mismo notebook con 0,001 menos de habilidad real, y
los 423 de arriba con 0,004 más:

| Mejora real | P(bronce) |
|---|---|
| **0,000** | **49,7 %** |
| 0,002 | 60,9 % |
| 0,005 | 74,9 % |
| **0,010** | **92,2 %** |
| 0,015 | 98,4 % |
| 0,020 | 99,9 % |

## 5. La conclusión, que corrige mi propia ronda 21

Con los dos modelos juntos, el rango honesto es:

- **Sin mejorar nada: entre el 30 % y el 50 % de probabilidad de medalla.** Es una moneda al
  aire, en el mejor caso.
- **Con +0,005 real: entre el 46 % y el 75 %.**
- **Con +0,010 real: entre el 62 % y el 92 %.**
- **Con +0,020 real: entre el 88 % y el 100 %.**

Es decir: **una mejora de 0,005, que yo mismo descarté por "no distinguirse en el público", vale
entre 16 y 25 puntos porcentuales de probabilidad de medalla.** Eso cambia el criterio de
decisión para los dos días que quedan:

> No hay que exigir que una mejora se vea en el leaderboard público. Hay que exigir que esté
> medida en los paneles limpios (Rypar 43 + CIeaD 200, verificados limpios en la ronda 36) con
> IC95 que no cruce cero, **por pequeña que sea**. Y hay que preferir cualquier mejora real, aun
> de 0,002, antes que no tocar nada.

Esto da valor a cosas que había aparcado por pequeñas: las cuatro verificaciones de cobertura de
las rondas 33 y 34 (los dos alias de aducto, el mapa de aductos negativos, el presupuesto de
tiempo del simulador y la forma de la energía de colisión). Si alguna recupera unas pocas
consultas, entra en el rango que mueve la aguja.

## 6. Lo que no sé, y por qué estos números pueden estar mal

- **El censo es de la ronda 23 y los cortes se mueven.** Bronce en el 730 y plata en el 365 se
  calcularon con 7 304 equipos. Si entran más equipos, los cortes se desplazan.
- **La distribución por molécula es mía.** La ajusté para dar media 0,53; con otra forma, la
  desviación cambia y con ella todos los errores estándar. La dirección no cambia, las cifras sí.
- **`rho` es desconocido.** Es el parámetro que más mueve el resultado en el modelo A.
- **El modelo B supone que los 629 de 0,531 son el mismo notebook con 0,001 menos.** Si son
  soluciones genuinamente distintas, su dispersión es mayor y la probabilidad baja.
- **Ninguno de los dos modelos incluye el efecto de la segunda final**, que es un max() y añade
  lo que calculé en la ronda 22 (con 19 top-1 cambiados, +0,0031).
- No sé nuestra posición exacta de desempate en el privado; uso la pública, 637.
