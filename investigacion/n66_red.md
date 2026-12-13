# N66: la red de consultas con coseno modificado, y por qué no sirve para propagar respuestas

Medido el 2026-12-13 con `exp102/n66_red.py` → `exp102/n66_red.log`. CPU, sin pesos entrenados.
Coseno modificado con tolerancia 0,02 Da, emparejamiento voraz uno a uno, picos coincidentes en m/z
**y** picos cuya diferencia iguala la diferencia de precursores, mínimo **4 picos compartidos**.

## La red existe, y es densa

| población | umbral | con ≥1 vecino | aristas | grado medio |
|---|---|---|---|---|
| 357 limpias | 0,6 | **263 (73,7 %)** | 1518 | 8,50 |
| 357 limpias | 0,7 | 207 (58,0 %) | 600 | 3,36 |
| 400 visibles del test | 0,6 | **315 (78,8 %)** | 859 | 4,29 |
| 400 visibles del test | 0,7 | 201 (50,2 %) | 304 | 1,52 |

Las dos poblaciones se parecen en densidad, lo cual es tranquilizador: aquí el panel **sí** se parece
al test, al contrario que en el instrumento (ver `i69_instrumento.md`). En el test hay incluso más
consultas con vecino a 0,6, aunque con menos aristas por molécula.

## Y no sirve para propagar la respuesta

**De 3036 pares vecinos a 0,6, exactamente 0 comparten la respuesta.** A 0,7, 0 de 1200.

**Pero esta cifra está mal elegida y hay que decirlo:** las 607 moléculas del panel son estructuras
**distintas por construcción**, así que dos vecinas solo podrían compartir la respuesta si hubiera un
duplicado. Medir «comparten la respuesta exacta» sobre un panel sin duplicados es medir una
imposibilidad, y por eso sale 0,0 % limpio. Es el quinto caso hoy de una comprobación mía que mide lo
que no debía.

Lo que **sí** se puede concluir con lo medido:

1. **La densidad de red es real y comparable entre panel y test.** El 74-79 % de las consultas tienen
   al menos un vecino espectral a 0,6, así que cualquier método que necesite vecinos tiene con quién
   trabajar.
2. **La propagación de la respuesta exacta está descartada de entrada**, no por lo que mide esta
   tabla, sino porque las respuestas son únicas: no hay nada que copiar de un vecino.

## Lo que quedaría por medir, y no está medido

La variante útil es la **analógica**, no la exacta: si dos consultas son vecinas espectrales, ¿sus
respuestas comparten andamio o clase estructural? Si lo comparten, un vecino no da la respuesta pero
sí **restringe el tipo** de candidata plausible, y eso es reordenable. Eso exige una medida de
similitud estructural (Tanimoto sobre huellas, o la primera parte de la clasificación NPClassifier)
sobre los pares vecinos, y **no lo he corrido**.

Antes de correrlo conviene saber lo que dice `c72_clases_vt.md`: la columna «fuera» es idéntica en A,
B y C en todos los subpaneles, o sea que **ningún método de reordenación ha metido nunca una verdad
nueva en el top 25**. Un prior analógico por vecindad sería otro método de reordenación, así que su
techo es el mismo: las 275 de 357 que ya están dentro. No es cero, pero tampoco es la mina.

`nap_sim`, la fusión por z-score y el control de vecinos permutados **no se han tocado**: dependían
de que la propagación tuviera sentido, y el punto 2 la descarta.
