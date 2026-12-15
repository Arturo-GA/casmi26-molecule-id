# Ronda 28 — El colapso estereoquímico y la economía de los 25 puestos

Fecha: 2026-12-12 (hora de Perú). Hilo: "Averiguar cómo es el test oculto".
Continúa la ronda 27 (clase 3 dominada por terpenoides) y las rondas 20-21 (huecos y puestos muertos).

## Lo que se midió

Con **RDKit 2026.03.3**, la versión exacta que fija el scorer, y con el orden oficial de la métrica
(`MolFromSmiles` → `RemoveStereochemistry` → `TautomerEnumerator().Canonicalize` → `MolToInchiKey[:14]`).

Las cinco SMILES de entrada **no son inventadas**: son filas reales leídas de `structures.csv` de
HSQC-Atlas (Zenodo 24566286), la colección que la ronda 27 identificó como la mejor aproximación
pública a la química de la clase 3.

| Vía NPClassifier | Fórmula | Centros estereogénicos | Estereoisómeros posibles | Clave de la métrica |
|---|---|---|---|---|
| Terpenoides | C10H14O2 | 2 | 4 | AKASWINDKIEEBO |
| Alcaloides | C18H27NO4 | 7 | **128** | AKCWSFCMVXYCNL |
| Terpenoides | C20H26O3 | 4 | 16 | AJWZYWVFBRXNOF |
| Alcaloides | C15H15NO3 | 0 | 1 | ANYJCTVCTJVTKX |
| Terpenoides | C9H14O3 | 0 | 1 | APNDJLAIYXGCGZ |

Enumerando los estereoisómeros con `EnumerateStereoisomers` y pasando cada uno por la clave:

| Molécula | Isómeros generados | Claves distintas |
|---|---|---|
| Terpenoide C10H14O2 | 4 | **1** |
| Alcaloide C18H27NO4 | 64 (tope del enumerador) | **1** |
| Terpenoide C20H26O3 | 16 | **1** |

**Resultado: todos los estereoisómeros de una misma molécula dan exactamente la misma clave.**
Esto ya se sabía de la ronda 26 (la métrica borra el estereo); lo nuevo es el **tamaño** del efecto
en la química que parece dominar la clase 3.

## Por qué importa, y por qué importa más ahora

Dos consecuencias, una buena y una mala.

**La buena.** No hace falta acertar el estereoisómero. Para un terpenoide con 4 centros, hay
16 formas de escribirlo y las 16 puntúan igual. Todo lo que genere estructuras (el bloque VT, la
inserción de candidatas de HSQC-Atlas, cualquier cosa que escriba SMILES) **puede emitir SMILES
planas** y no pierde nada. Gastar esfuerzo en asignar estereoquímica es trabajo tirado bajo esta
métrica.

**La mala.** Los catálogos **sí** guardan los estereoisómeros por separado. COCONUT, PubChemLite y
las estructuras de train traen entradas distintas con la misma clave. Si la lista de 25 se trunca
**antes** de deduplicar por la clave de la métrica, los puestos se llenan con copias de la misma
respuesta. Un alcaloide con 7 centros puede, en el peor caso, ocupar los 25 puestos con una sola
molécula.

Y esto se agrava justo donde más duele: la ronda 27 midió que la clase 3 está **dominada por
terpenoides (47 % frente al 16 % de los ejemplos públicos de Enveda)**, y los terpenoides son
precisamente la familia con más centros estereogénicos por molécula.

## La economía de los puestos (aritmética exacta, no simulación)

Ganancia de MRR al subir la respuesta correcta `d` puestos desde la posición `p`:

| p | d=1 | d=2 | d=3 | d=5 |
|---|---|---|---|---|
| 2 | +0,5000 | +0,5000 | +0,5000 | +0,5000 |
| 3 | +0,1667 | +0,6667 | +0,6667 | +0,6667 |
| 4 | +0,0833 | +0,2500 | +0,7500 | +0,7500 |
| 5 | +0,0500 | +0,1333 | +0,3000 | +0,8000 |
| 6 | +0,0333 | +0,0833 | +0,1667 | +0,8333 |
| 8 | +0,0179 | +0,0417 | +0,0750 | +0,2083 |
| 10 | +0,0111 | +0,0250 | +0,0429 | +0,1000 |
| 16 | +0,0042 | +0,0089 | +0,0144 | +0,0284 |
| 25 | +0,0017 | +0,0035 | +0,0055 | +0,0100 |

Valor absoluto de cada puesto (1/p): 1 → 1,0000; 2 → 0,5000; 3 → 0,3333; 5 → 0,2000;
10 → 0,1000; 20 → 0,0500; 25 → 0,0400.

Lectura: **deduplicar solo paga si los duplicados están por encima de la respuesta y la respuesta
está arriba.** Quitar 2 duplicados cuando la respuesta estaba en el puesto 3 vale +0,67 de MRR en
esa consulta; quitarlos cuando estaba en el 20 vale +0,0056. No es una mejora uniforme: es una
lotería concentrada en las consultas que ya iban bien.

## Lo que hay que medir (para el hilo de experimentos)

No puedo medirlo aquí: el catálogo y las submissions están en la máquina de Arturo, no en este
contenedor. Lo que hay que correr es barato:

1. Sobre el `submission.csv` del envío de 0,532, para cada fila: contar cuántos de los 25
   candidatos **colapsan** bajo la clave de la métrica. Sacar la distribución de duplicados por
   fila y, si se puede, cruzarla con la vía NPClassifier de la molécula.
2. Donde haya duplicados, mirar si estaban **por encima o por debajo** de la posición donde el
   ranker puso su mejor apuesta. Solo los de arriba cuestan.
3. El arreglo es de una línea y es **Δ ≥ 0 por construcción**, igual que C-1/C-2 de la ronda 20:
   deduplicar por clave **antes** de truncar a 25, y rellenar los huecos que queden con la cola
   (`FILL_25=False` los deja vacíos hoy). Nunca deduplicar después de truncar, que es gastar el
   puesto y además perderlo.

## Lo que esto NO dice

- Las cinco SMILES son **cinco filas de 8.815**, y son las primeras del fragmento que el servicio
  de lectura devolvió, no una muestra aleatoria. Los recuentos de centros estereogénicos son
  exactos para esas cinco moléculas y no son un promedio de la clase 3.
- La tabla de ganancias es **aritmética de la métrica**, no una mejora medida. Cuánto gana el envío
  depende por completo de cuántos duplicados haya realmente por encima de la respuesta, que es
  exactamente el punto 1 de la lista de arriba y está sin medir.
- El tope de 64 isómeros del alcaloide es el límite del enumerador, no de la molécula: con 7
  centros son 128. La conclusión (una sola clave) no cambia.
- No se tocó ningún archivo del repositorio ni ninguna submission.

## Script

`/mnt/project-files/investigacion/colapso_estereo_prueba.py` — reproduce la tabla con
`PYTHONPATH=/tmp/rd0303 python3 -I`.
