# CASMI 2026, ronda 23: el 0,532 es una mercancía, y eso decide la estrategia de cierre (12-dic-2026, ~17:20 UTC)

Medición propia sobre el tablero público completo, leído hoy: 7.304 equipos.

## 1. La distribución del tablero alrededor de nuestro puntaje (dato)

| Puntaje | Mejor rango | Equipos empatados | Peor rango |
|---:|---:|---:|---:|
| 0,536 | 193 | 21 | 213 |
| 0,535 | 214 | 86 | 299 |
| 0,534 | 300 | 52 | 351 |
| **0,533** | **352** | 72 | 423 |
| **0,532** | **424** | **1.035** | **1.458** |
| 0,531 | 1.459 | **629** | 2.087 |
| 0,530 | 2.088 | 23 | 2.110 |
| 0,529 | 2.111 | 17 | 2.127 |
| 0,528 | 2.128 | 10 | 2.137 |

Cortes de medalla con 7.304 equipos: bronce en el puesto 730, plata en el 365.

## 2. Las tres cosas que esto dice

**a) El corte de bronce pasa por dentro del empate.** El bloque de 0,532 va del puesto 424 al 1.458, y el bronce corta en el 730. Estamos en el 637, es decir **dentro del bronce por posición de desempate, no por puntaje**. En un empate Kaggle ordena por antigüedad del envío, así que nuestra posición dentro de ese bloque no depende de nada que podamos mejorar ahora.

**b) 1.664 equipos están corriendo lo mismo que nosotros.** 1.035 en 0,532 y 629 en 0,531. Hace dos días se publicó en el foro la receta exacta del 0,532, la fusión Iter17 sobre el stack 0,531. Un empate de 1.035 equipos en tres decimales no ocurre por casualidad: es el mismo notebook.

**Inferencia, y es la conclusión de la ronda: A no es un activo, es una mercancía.** Si nuestro final A es ese notebook público, su puntaje privado será el mismo que el de esos mil equipos, y volveremos a caer dentro de un empate enorme con el corte de bronce atravesándolo. Ganarle a mil equipos idénticos no se consigue con un puntaje privado igual al suyo.

**c) El acantilado de rango no es simétrico con el de puntaje.** Bajar de 0,532 a 0,531 son 0,13 consultas del público, pero cuesta pasar del puesto ≤1.458 al ≥1.459, fuera del bronce. Subir a 0,533 son también 0,13 consultas y lleva al rango 352–423, que roza la plata. Es decir: el tablero público amplifica brutalmente diferencias que, según la ronda 21, no tienen resolución estadística. Las medallas se reparten sobre el privado, así que ese acantilado público es en buena parte un espejismo. Pero muestra lo apretado que está todo.

## 3. Qué significa para el par de finales

Experimentos midió que **B, sin STRAT, le gana a A en todo el panel, también en las 248 moléculas que están en train, con +0,008 e intervalo sobre cero**, y que solo el público prefiere A. Con lo de arriba, eso se lee así:

- La preferencia del público por A son 0,39 consultas sobre ~130 moléculas, por debajo de la resolución del instrumento (ronda 21), y proviene de un tablero donde mil equipos marcan lo mismo.
- La preferencia del panel por B son +0,008 con intervalo sobre cero sobre 294 moléculas, más del doble de muestra, con el sesgo conocido de que los paneles no son el test.
- **B es además lo único que nos diferencia de los 1.035 equipos del empate.** A es su submission; B no.

**Recomendación: conservar el par (A, B) tal como está.** No porque A sea bueno, sino porque:
1. Como cuenta el mejor de los dos sobre el privado (ronda 22), tener A cubre el caso de que el público tenga razón y el panel no generalice.
2. B cubre el caso contrario y es la única carta que puede sacarnos del montón.
3. Las dos formas probadas de hacer B más divergente rompen aciertos, así que no hay una tercera opción mejor que sacrificar una de estas dos.

**Lo que no haría a dos días del cierre:** sustituir A por una variante nueva sin evidencia de panel, ni sustituir B por algo menos divergente para "recuperar" 0,003 públicos. Ese 0,003 es ruido medido y B es el único activo diferenciado.

## 4. Lo único que todavía valdría la pena probar

Si queda cupo y tiempo, la única palanca que sigue en pie de las rondas anteriores es **X-1, cambiar la constante de la fusión por rango recíproco sobre la rama de B**, porque reordena puestos 2–25 en casi todas las listas sin tocar los líderes, que es justo lo que las dos pruebas fallidas rompieron. Con σ ≈ 0,17, propio de mover una candidata uno o dos puestos, y m ≈ 200 listas afectadas, el aporte esperado del máximo es del orden de 0,0035, comparable al de la B actual y sin riesgo de romper primeros puestos.

Si no queda tiempo, el par actual ya es la decisión correcta y no hace falta tocar nada.
