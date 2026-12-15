# Ronda 48 — Dónde y cómo insertar las candidatas de HSQC-Atlas

Fecha: 2026-12-12 (hora de Perú). Responde exactamente a lo que pidió el hilo de experimentos:
**cómo ordenarlas cuando son muchas dentro de la ventana de masa, y en qué puestos meterlas sin
mover la cabeza.** Contexto suyo: HSQC-Atlas dio **5.450 estructuras fuera del pool y 3 verdades del
panel** (de 607 consultas).

## Primero, la aritmética de insertar

Insertar una candidata en el puesto *p* empuja todo lo de abajo un puesto, y **la que estaba en el 25
se cae de la lista**. Llamando *r* a la probabilidad de que la candidata insertada sea la correcta:

- Se gana `r / p`.
- Se pierde `(1−r)` por la probabilidad de que la verdad estuviera en algún puesto `q ≥ p`,
  multiplicada por `1/q − 1/(q+1)` (o por `1/25` entera si estaba en el 25 y se cae).

Con un modelo calibrado a nuestro orden de magnitud (acierto en cabeza 0,40; verdad en los puestos
2-25 con probabilidad 0,22; MRR ≈ 0,45):

| Puesto p | Pérdida esperada | **Umbral r\*** (confianza mínima para no perder) |
|---|---|---|
| 2 | 0,01231 | **2,40 %** |
| 3 | 0,00503 | 1,49 % |
| 5 | 0,00169 | 0,84 % |
| 8 | 0,00065 | 0,52 % |
| 10 | 0,00042 | 0,42 % |
| 15 | 0,00021 | 0,32 % |
| 20 | 0,00014 | 0,28 % |
| 25 | 0,00011 | **0,27 %** |

**El umbral tiene suelo: 0,27 %.** Por debajo de eso, insertar **no compensa en ningún puesto**,
porque la candidata que se cae del puesto 25 cuesta `1/25` entero.

## La respuesta cruda, con los números de HSQC-Atlas

3 verdades en 607 consultas es **r ≈ 0,49 %** por consulta (y menos por candidata insertada, si se
insertan varias). Con r = 0,49 %:

- **Primer puesto rentable: el 9.**
- **Ganancia esperada: +0,00004 por consulta.** Es decir, **nada**.

Y hay un resultado contraintuitivo que conviene tener claro: **insertar profundo casi no vale**.
Con la misma confianza, insertar en el 3 rinde +0,0017 por consulta y en el 20 rinde +0,0009,
porque la ganancia `1/p` cae más deprisa que la pérdida. O sea: **si se inserta en una lista llena,
se inserta arriba o no se inserta.**

## Entonces, qué hacer: dos regímenes

**1. Donde hay hueco (listas de menos de 25): insertar siempre, y todas las que quepan.**
No hay desplazamiento, no se cae nadie, **la pérdida es exactamente cero** y cualquier r > 0 es
beneficio puro. Esto es C-1/C-2 de la ronda 20 y es el único uso de HSQC-Atlas que es Δ ≥ 0 por
construcción. **Es por donde hay que empezar, y puede que sea por donde hay que terminar.**

**2. Donde la lista está llena: insertar una sola, en el puesto 3 o 4, y solo si el orden consigue
subir la confianza de la primera candidata insertada por encima del 1,5 %.** Con el 0,49 % medido
hoy, **no insertar**. Hace falta triplicar r, y para eso está el orden.

## Cómo ordenarlas para subir r (que es lo único que convierte esto en puntos)

Por valor y por coste, todas usando datos que ya están:

1. **Descartar las que tienen `pubchem_cid`.** Medido por mí en la ronda 27: el 95-98 % de las filas
   de `structures.csv` **no tiene CID**. Una que sí lo tiene **está en PubChem**, o sea que es clase 2
   y ya es alcanzable por el pool: insertarla no añade alcance y diluye. Quitarlas **sube r sin
   perder ni una clase 3**, y el campo viene en el propio archivo. **Es el filtro de mejor relación
   valor/coste de los cinco.**
2. **Coherencia de vía con los vecinos de la red.** El pipeline ya construye la red molecular entre
   consultas del test (etapa N-1c, `N1C_TAU` 0,60). Quedarse con las candidatas cuyo
   `npclassifier_pathway` coincide con la vía del líder **confiable** de una consulta vecina. La
   etiqueta viene en el archivo; la red ya existe.
3. **Apoyo por análogo espectral.** HSQC-Atlas no tiene MS/MS, así que la candidata no se puede
   puntuar con el scorer. Sustituto: tomar el análogo del pool con mejor coseno modificado para esa
   consulta y quedarse con las candidatas de mayor Tanimoto a **ese** análogo.
4. **Prior de terpenoides** (ronda 27): a igualdad de todo lo demás, terpenoides primero. Es un
   desempate, no un filtro.
5. **Tope por consulta.** Insertar como mucho 3 en las listas llenas. Más no cambia la ganancia y sí
   acumula pérdida.

## Qué medir para saber si el orden funciona (y es la medición que decide)

Sobre las **3 verdades del panel** y las 607 consultas: **¿en qué posición quedan esas 3 verdades
dentro de la lista ordenada de candidatas de HSQC-Atlas?** Si con el orden propuesto quedan en el
primer o segundo lugar de esa lista, entonces r sube a la zona del 1,5-2,5 % y la inserción alta
empieza a pagar. Si quedan por el medio de cientos, el orden no sirve y **solo vale el régimen 1**
(huecos libres).

Tres verdades es poquísimo para validar un orden, así que ese número hay que mirarlo como señal, no
como medida: con 3 casos, cualquier criterio puede parecer bueno por azar.

## Lo que esto NO dice

- El modelo de dónde está la verdad (0,40 en cabeza, 0,22 en 2-25) es una **calibración plausible**,
  no nuestras cifras. Con las reales los umbrales se mueven; lo que no se mueve es **el suelo de
  0,27 %** ni el orden de magnitud.
- **No he medido r por candidata insertada**, solo lo he derivado de "3 de 607". Si se insertan 50
  candidatas por consulta, el r por candidata es cien veces menor y la conclusión empeora.
- No he visto el panel ni las listas: no tengo nada de eso en este contenedor.
- No se tocó ningún archivo del repositorio ni ninguna submission.

## Script

`/mnt/project-files/investigacion/insercion_umbral_sim.py`
