# Ronda 50 — A y B no son "mejor" y "peor": son mejores en poblaciones distintas

Fecha: 2026-12-12 (hora de Perú). **Matiza mi propia recomendación de la ronda 49.**

## Los dos datos que hay sobre la mesa

- **A = 59637501**: 0,532 en público.
- **B = 59681180 sin STRAT**: 0,529 en público (**−0,003**), **19 primeros puestos distintos**, y
  **+0,0155 sobre A en las 357 moléculas limpias** del panel (las que no están en train).

Parece una contradicción: B es peor en público y mejor en el panel. No lo es, y lo que explica la
diferencia decide cuál pareja llevar.

## 1. El −0,003 del público **no es evidencia de nada**

Simulación (20.000 repeticiones): la desviación típica de la diferencia entre dos envíos que
difieren en **19 cabezas**, medida sobre un público de ~125 moléculas, es **0,0231**.

**El −0,003 observado es 0,13 desviaciones típicas.** Es indistinguible de cero.

| Dónde se mide | 19 cabezas distintas | 71 | 125 |
|---|---|---|---|
| Público (~125 moléculas, supuesto) | **0,0231** | 0,0449 | 0,0592 |
| Privado (~275) | 0,0105 | 0,0204 | 0,0269 |
| Panel limpio (357) | **0,0081** | 0,0157 | 0,0207 |

**Consecuencia dura: elegir los finales por el puntaje público, a esta resolución, es elegir por
ruido.** Con 19 cabezas distintas haría falta una diferencia pública de ~0,05 para empezar a creerla.

## 2. El +0,0155 del panel limpio **sí dice algo, aunque poco**

Con 19 cabezas y 357 moléculas, la desviación típica de la diferencia es **0,0081**.
**+0,0155 son 1,9 desviaciones típicas**: evidencia débil-moderada de que B es mejor **en las
moléculas que no están en train**. No es concluyente, pero es lo único que apunta en alguna
dirección.

(Las dos desviaciones son un **techo**: el modelo supone que los dos envíos juegan cada molécula de
forma independiente, y en realidad comparten lista, lo que reduce la varianza. Con la varianza real,
el +0,0155 sería algo más significativo y el −0,003 algo menos ruido. La conclusión no cambia.)

## 3. Por qué A gana en público y B en el panel limpio: no es contradicción, es población

**La clase 1 del test se define como "tiene espectros MS/MS de referencia públicos"**, o sea que
**las moléculas de clase 1 están en train por estructura**. Y el panel limpio se construyó
precisamente **quitando** las que están en train.

Entonces:

- **El panel limpio sobre-representa las clases 2 y 3.** Mide identificación sin ayuda de biblioteca.
- **El público sí tiene la mezcla real de clases** (sale del test de verdad), pero con ~125 moléculas
  y por tanto con el ruido de la tabla de arriba.

La lectura natural de los dos números juntos: **A es mejor donde la biblioteca ayuda (clase 1) y B es
mejor donde no (clases 2 y 3).** No es que uno sea mejor: son mejores en poblaciones distintas, y la
mezcla del privado es desconocida por diseño (*"la distribución entre clases permanece oculta"*).

## 4. Lo que eso implica para los dos finales, y corrige mi ronda 49

**La pareja A + B que ya existe es buena por una razón más fuerte que la divergencia numérica: es
complementaria.** Pase lo que pase con la mezcla de clases del privado, uno de los dos está en su
terreno. Eso es exactamente para lo que sirven dos finales.

**Y por eso matizo la ronda 49:** la B fabricada intercambiando 1↔2 en el margen bajo produce
divergencia **correlacionada** con A — mismo pipeline, misma lista, mismo scorer. Ganaría divergencia
numérica pero **perdería la complementariedad**, que es lo que de verdad protege.

**Recomendación revisada, por orden:**

1. **Mantener A + B tal como están.** Es una pareja con divergencia estructural (dos tratamientos
   distintos), no cosmética.
2. **No cambiar B por su puntaje público.** El −0,003 es ruido, y descartarlo por eso sería tirar la
   única pieza complementaria que hay.
3. **La receta de la ronda 49 (intercambiar 1↔2) queda como plan C**: solo si se decide que el
   +0,0155 del panel es azar y se vuelve a tener dos envíos que comparten la cabeza. En ese escenario
   sigue siendo la forma más barata de fabricar divergencia con coste conocido.
4. Si se quiere una sola medición más para afirmar la lectura de "poblaciones distintas": comparar A
   y B **restringiendo a las 248 moléculas del panel que sí están en train**. Si ahí A gana, la
   explicación queda confirmada y la pareja queda justificada con datos, no con un argumento.

## Lo que esto NO dice

- **No sé el tamaño del público.** He supuesto ~125 de las ~400. Si fuera mayor, el ruido baja; aun
  con 200, la desviación típica seguiría en torno a 0,018 y el −0,003 seguiría siendo ruido.
- **La explicación por clases es una inferencia**, apoyada en la definición oficial de clase 1 y en
  cómo se construyó el panel limpio. El punto 4 es lo que la confirmaría o la tiraría.
- Las desviaciones típicas salen de un modelo por molécula calibrado a nuestro orden de magnitud, no
  de nuestras cifras reales.
- No se tocó ningún archivo del repositorio ni ninguna submission.

## Script

`/mnt/project-files/investigacion/ruido_diferencia_sim.py`

---

## CORRECCIÓN (2026-12-12, tras dato de experimentos)

La explicación de arriba —que A y B son **complementarios por clase**, cada uno fuerte en su
mitad— **queda refutada**. El hilo de experimentos midió que **B gana a A en todo el panel,
incluidas las 248 moléculas que sí están en train (+0,008 con intervalo sobre cero)**. No hay
mitades: B es simplemente mejor en el panel, y solo el público (ruido, 0,13 sd) prefiere a A.

El marco correcto y la decisión revisada están en
`quincuagesimoprimera_ronda_pareja_revisada_20261212.md`. Resumen: lo que compite no son dos
poblaciones sino dos **fuentes de evidencia** (panel con potencia y traslado dudoso, público con
traslado perfecto y potencia pésima); el punto de indiferencia entre "A + B" y "B + variante de
B" está en q ≈ 0,3-0,5, y la diferencia es ±0,003 en todo el rango.
