# Ronda 48 — ¿Puede un prior de clase química ganar el puesto 2? Medido: casi no
2026-12-12 · hilo de investigación · medición propia

## Hipótesis

El bloque de las 69 listas con la verdad en el puesto 2 (+0,057 de techo) es donde se han
estrellado todas las señales de esta semana: las internas, SpecBridge y los cuatro intentos
con fragmentos. La familia de ideas que quedaba sin probar es un **prior de clase química**:
predecir la clase del compuesto desde el espectro y favorecer a los candidatos de esa
clase. Herramientas de esa familia: Spec2Class (43 superclases de NPClassifier, pesos en
Hugging Face, entrenado con 7.973 patrones de metabolitos secundarios de planta más 13.689
espectros de MoNA, sin NIST, top-1 73 % en su test sin InChIKeys de entrenamiento, 93 %
filtrando por confianza), y CANOPUS.

**Antes de implementar nada hay una comprobación que la mata o la deja viva, y es gratis:**
¿la verdad y la rival del puesto 1 son de clases distintas? Si comparten clase, ningún
prior de clase puede separarlas, por bueno que sea el clasificador.

## Medición

Rypar 43, `exp03/panel/labels.json` contra `exp03/base531/results/baseline_submission.csv`.
Canonicalización de tautómeros, estereoquímica fuera, InChIKey14. 1 m 05 s de CPU.

Reparto: **8 en el puesto 1, 13 recuperables en los puestos 2-25, 22 ausentes.**
Puestos de las 13: 2, 2, 3, 3, 3, 5, 6, 6, 10, 11, 13, 13, 25.

Comparando la verdad contra el candidato del puesto 1, en esas 13:

| Comparación | Resultado |
|---|---|
| Esqueleto de Murcko **distinto** | **10 de 13** |
| Marco genérico distinto (átomos → C, enlaces → simples) | **10 de 13** |
| **Mismo número de anillos** | **9 de 13** |

## Resultado: el prior de clase queda cerrado para 9 de 13

Los esqueletos difieren, pero con el mismo número de anillos: son **isómeros de posición o
de fusión de anillo**. Ejemplo literal, *6-deoxyisojacareubin*:

```
puesto 1:  O=c1c2ccccc2oc2cc3c(cc12)C=CCO3
verdad:    O=c1c2ccccc2oc2c3c(ccc12)OCC=C3
```

Es la misma pirano-xantona con el pirano fusionado en otra posición. Cualquier clasificador
de clase les asigna la **misma** superclase. Lo mismo con *angustone B* (ambas
pirano-flavonoides, 4 anillos), *morusinol* y *gerontoxanthone A*. En esos casos el prior
de clase no aporta información y la vía se cierra con dato.

Añadido: Spec2Class bina la entrada en 5.000 valores de **50 a 550 Da**. Nuestro test tiene
mediana 348 Da y llega a 1159 Da, así que una parte de las consultas queda además fuera de
su rango de entrada. Y su artículo no declara licencia ni para el código ni para los pesos,
lo que es un riesgo propio en una *code competition*.

## Lo que sí queda vivo: el número de anillos

En **4 de 13** el número de anillos **sí** difiere, y uno es un error grosero:

| Molécula | Anillos del puesto 1 | Anillos de la verdad | Puesto |
|---|---|---|---|
| 3'-O-methyl-5'-methoxydiplacone | **0** | 3 | 2 |
| albanol B | 4 | 8 | 6 |
| paulownione C | 3 | 4 | 3 |
| gerontoxanthone C | 3 | 4 | 13 |

Un candidato **acíclico** liderando contra una flavanona de tres anillos es un fallo que
cualquier predicción razonable del número de anillos desde el espectro atraparía. Y R34 ya
entrenó una cabeza de **105 propiedades** desde el espectro. Pregunta entregada al hilo de
experimentos: ¿está el número de anillos (o de anillos aromáticos) entre esas 105, y se usa
para penalizar candidatos en la fusión, o sólo se entrenó? Si se predice y no se usa, esos
4 de 13 son alcanzables **sin modelo nuevo**.

## Caveats propios, explícitos

13 casos es una muestra diminuta: el 4/13 tiene intervalo de Wilson al 95 % de **13 % a
61 %**. Rypar es además el panel más saturado de flavonoides del lote, es decir el peor
sitio posible para medir diversidad de esqueletos, y el sesgo va en la dirección de
*subestimar* cuántas parejas difieren de clase. El mismo conteo sobre las 187 recuperables
del replay de 607 vale mucho más que este, y está pedido.
