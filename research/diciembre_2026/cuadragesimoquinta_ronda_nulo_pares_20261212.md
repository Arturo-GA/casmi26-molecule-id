# Ronda 45 — El nulo: cuántos pares unidos por una diferencia de masa salen **por azar**

Fecha: 2026-12-12 (hora de Perú). Hilo: "Averiguar cómo es el test oculto".
Es la única parte de mi ronda 44 que el hilo de experimentos no tenía ya (la propagación dentro del
test existe: etapa **N-1c**, red molecular con coseno modificado, `N1C_TAU` 0,60; y **U-1** está en
cola). Esto es lo que pidieron: **el control de azar por diferencia de masa**.

## Qué se calculó

Con solo los dos datos oficiales del test (**~400 moléculas**, masas de **157 a 1.159 Da** con
mediana **348**) y nada más: cuántos pares de moléculas quedarían unidos por cada diferencia
**si las masas no tuvieran ninguna relación entre sí**.

Modelo del nulo: 400 masas de una lognormal calibrada a mediana 348 y truncada a 157-1.159 Da,
2.000 repeticiones, tolerancia **10 ppm sobre la masa mayor del par**.

| Diferencia | Da | Pares por azar (media) | p95 | Moléculas en algún par |
|---|---|---|---|---|
| 2 H | 2,0157 | 1,92 | 4 | 3,82 |
| Metilo | 14,0157 | 1,99 | 5 | 3,96 |
| Oxígeno | 15,9949 | 1,95 | 4 | 3,89 |
| Acetilo | 42,0106 | 1,96 | 5 | 3,91 |
| Sulfato | 79,9568 | 1,97 | 4 | 3,93 |
| Pentosa | 132,0423 | 1,82 | 4 | 3,62 |
| Desoxihexosa | 146,0579 | 1,75 | 4 | 3,48 |
| Hexosa | 162,0528 | 1,71 | 4 | 3,40 |
| Glucurónido | 176,0321 | 1,68 | 4 | 3,35 |

**Suma sobre las nueve diferencias: ≈ 17 pares por azar** entre 400 moléculas.

## Cómo se usa

Es un **listón inmediato**, sin tener que construir el control:

- Para **una sola diferencia**, más de **5 pares** ya está por encima del percentil 95 del nulo liso.
  Si el test visible da, por ejemplo, 40 pares de hexosa, la señal es abrumadora. Si da 3, es ruido.
- El nulo es **casi plano** entre 2 y 176 Da: la tolerancia en ppm crece con la masa, pero la
  densidad de masas cae, y las dos cosas casi se cancelan. O sea que **no hay que esperar más
  coincidencias por azar en las diferencias grandes**, y una diferencia grande con muchos pares es
  tan informativa como una pequeña.
- Y da la escala de lo que se puede ganar: si la señal existe y triplica el nulo, estaríamos hablando
  de **unas pocas decenas de moléculas** con un pariente en el test. Con ~400 moléculas, acertar en
  cabeza 10 de ellas que antes fallaban vale **+0,025** de MRR. Es mucho más que cualquier otra cosa
  de esta tanda.

## Dos avisos importantes

1. **Mi nulo es un límite inferior.** Las masas reales **no** son una lognormal lisa: se agrupan en
   series (homólogos con CH₂, los propios defectos de masa de las fórmulas orgánicas), así que por
   azar aparecerán **más** coincidencias de las que digo, sobre todo en metilo (14,0157), que es
   justo la diferencia de una serie homóloga. **El control empírico por permutación sigue haciendo
   falta** para las diferencias pequeñas; para hexosa, glucurónido o sulfato mi listón es más fiable,
   porque no corresponden a ninguna serie trivial.
2. **Un par unido por masa no es un par emparentado.** El nulo mide coincidencias de masa, no
   química. La confirmación de que el par es de verdad aglicona/glicósido necesita las etiquetas del
   test visible, que es el punto 3 del diagnóstico de la ronda 44.

## Lo que esto NO dice

- **No he medido el test**: no tengo `test.parquet` aquí. Esto es el nulo, no la señal.
- La forma de la distribución de masas es una suposición (lognormal, sigma 0,55) ajustada solo a la
  mediana y al rango oficiales. Con la distribución real el nulo cambiaría algo, aunque la conclusión
  de que es **casi plano entre diferencias** es robusta.
- La cuenta de "+0,025 por 10 moléculas" supone que pasan de fallar a acertar **en el puesto 1**;
  si suben a puestos intermedios vale mucho menos (ronda 28).
- No se tocó ningún archivo del repositorio ni ninguna submission.

## Script

`/mnt/project-files/investigacion/pares_azar_nulo.py`
