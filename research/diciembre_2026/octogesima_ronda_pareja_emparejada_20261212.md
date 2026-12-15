# Ronda 80 — Con los replays bien emparejados: B recupera su argumento, y C sigue siendo la segunda

Fecha: 12-dic-2026, 21:55 UTC. Datos de experimentos con los replays correctamente emparejados
(`w_nostrat/submission_arm1.csv` frente a `w_base/submission_arm1.csv`). Script
`octogesima_ronda_pareja_emparejada.py`. Esto **sustituye** la ronda 79, que se hizo con un
emparejamiento que mezclaba la salida final de una carpeta con el arm1 de la otra.

## 1. Los números cuadran entre sí

| en las 357 limpias | delta | cabezas | netas × 0,819 |
|---|---|---|---|
| B − A | **+0,01881** [+0,00957, +0,02945] | 7-0 | +0,01605 |
| C − B | **+0,01964** [+0,00085, +0,03845] | 21-14 (75 divergencias, 40 sin acertar ninguna) | +0,01605 |
| C − A | **+0,03850** | 27-13 | +0,03210 |

`(B−A) + (C−B) = +0,03845` contra `C−A = +0,03850`: la misma escala. Y en los tres casos las cabezas
netas por 0,819 explican entre el 80 % y el 85 % del delta; el resto son los puestos 2-25. La
aritmética de la ronda 74 se sostiene bien.

## 2. La diferencia cualitativa entre B y C, que es lo importante

- **B es robusta.** +0,0188 sobre A, **7 cabezas ganadas y 0 perdidas**, y positiva incluso en mfsa
  (+0,00917) sin cambiar ninguna cabeza. **No pierde en ningún subpanel.**
- **C es grande pero concentrada.** +0,0385 sobre A, pero toda su ventaja está en **ciead** (+0,032) y
  **mycoext** (+0,040), y **pierde** en np250 (−0,00229, 5-7), myco (−0,00351) y mfsa (−0,01236).

Traslado al test separando clase 1 (np250) y clase 2 (limpias):

| f1 | f2 | C − B | B − A |
|---|---|---|---|
| 0,49 | 0,12 | +0,00123 | +0,00602 |
| 0,42 | 0,28 | +0,00454 | +0,00849 |
| 0,34 | 0,46 | +0,00826 | +0,01126 |
| 0,26 | 0,64 | +0,01197 | +0,01403 |
| 0,18 | 0,82 | +0,01569 | +0,01680 |

**B gana en las dos clases, así que su traslado es positivo en todas las filas.** C depende de la
mezcla: si el privado trae mucha clase 1, C − B baja a +0,001, y con el extremo inferior de su IC95
se iría a cero o por debajo. Esa es la forma concreta del aviso de sghwr aplicada a C.

## 3. Mi lectura difiere un poco de la de experimentos, y aquí está el motivo

Experimentos lee **A + B salvo que el público de C salga claramente por encima**. Yo mantengo el
criterio ya inscrito: **C entra con un público de 0,532 o más**, es decir, basta que empate con A.
Y no es mover la portería: ese umbral se escribió antes de que existieran estos conteos y ya exigía
que C al menos empatara con A.

El razonamiento, que es sobre la estructura del problema y no sobre los números finos: A va a estar en
la pareja en todos los escenarios, así que la pregunta real es **cuál es la mejor segunda, C o B**. Y
ahí:

1. **En valor esperado, C − B es positiva en todas las filas** de la tabla (+0,001 a +0,016).
2. **La varianza extra de C es una ventaja, no un inconveniente.** El puntaje que cuenta es el
   **máximo** de las dos finales. En un máximo, la segunda plaza se beneficia del riesgo al alza: si C
   se dispara, lo cobramos; si C se hunde, A nos cubre y no perdemos nada respecto de A sola. La
   robustez es la virtud que se le pide a la **primera** final, no a la segunda, y esa plaza ya la
   ocupa A por público.
3. **Con un público de 0,532, C domina a B en las dos mediciones**: empata o supera a A en público
   (y por tanto bate a B, que está en 0,529) y la bate en panel (+0,0385 contra +0,0188). Quedarse con
   B entonces sería preferir una candidata peor en los dos ejes a cambio de una robustez que ya aporta
   A.

Si el público de C sale entre 0,530 y 0,531, C pierde contra A en público y entonces **sí** coincido
con experimentos: **A + B**, porque B tiene mejor público que C y una ventaja de panel robusta.

## 4. La tabla de decisión, actualizada

| público de C | pareja | motivo |
|---|---|---|
| ≥ 0,532 | **C + A** | C domina a B en público y en panel; A cubre el caso de que el panel se equivoque |
| 0,530 a 0,531 | **A + B** | C pierde en público; B gana en panel de forma robusta y en las dos clases |
| < 0,530 | **A + B** | la ventaja de panel de C no se trasladó |

En ningún caso **C + B**: C contiene a B (C = B + postprocesador, ronda 77), así que sería la misma
respuesta dos veces y dejaría fuera la única validada por la medición que mezcla las clases en la
proporción real del test.

## 5. Lo que retiro de la ronda 79

- **B no pierde su argumento.** Con el emparejamiento correcto su ventaja es +0,0188, mayor incluso
  que el +0,0155 que citaba al principio, y con 7 cabezas ganadas y 0 perdidas.
- La frase «B no tiene el mejor público ni el mejor panel» era correcta solo en el emparejamiento
  equivocado. Sigue siendo cierto que **si C transfiere, C domina a B**, pero por una razón distinta y
  más sólida.
