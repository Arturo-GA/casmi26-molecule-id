# Ronda 28 — Z-3: comparar solo las masas que distinguen (iones diagnósticos)

Fecha: 2026-12-12. Mediciones hechas en este contenedor, CPU, sin red; búsqueda de literatura
aparte. Scripts en `/mnt/project-files/investigacion/r28_diferencial/`.

## 1. De dónde sale la idea

La ronda 27 dejó 14 consultas recuperables del panel Rypar, todas de la misma fórmula que el
top-1 equivocado. Al mirar los 3 casos que parecían degenerados vi el problema real: no es que
no haya diferencia, es que la diferencia está **diluida**. Dos candidatos de la misma fórmula
comparten casi toda su firma de fragmentos; Z-1 puntúa las ~120 masas de cada uno, de las
cuales ~100 son idénticas y por tanto no informan nada, y el 15 % que sí distingue queda
ahogado en la normalización.

Z-3 es el cambio: **no puntuar cada candidato por separado, sino comparar solo las masas
exclusivas de cada uno.**

## 2. Qué dice la literatura (2026)

El trabajo de diferenciación de isómeros de disacáridos por *diagnostic-ion-weighted spectral
library searching* (RSC *Analyst* 2026, d6an00268d) hace exactamente esto con bibliotecas
reales: selecciona para cada isómero los iones que están presentes en él y ausentes o mucho más
débiles en los demás, y les da peso extra en un producto escalar normalizado, con umbral de
decisión 0.9 elegido empíricamente.

Resultado medido en 53 pares binarios: los falsos positivos bajan de **74 a 21** y los
negativos verdaderos suben de 555 a 608, pero los positivos verdaderos bajan de **67 a 55**.
La propia página lo describe como "manteniendo los positivos verdaderos", y el recuento dice
que no: pierde 12.

**Lectura para nosotros**: el pesado por iones diagnósticos es un mecanismo de **precisión**,
no de cobertura. Arregla casos y rompe otros. Eso encaja con cómo está nuestro tablero: A es
mercancía (1035 equipos en 0.532) y la segunda final es un max() cuyo valor crece con las
consultas movidas (ronda 22). Un mecanismo que acierta más de lo que falla es exactamente lo
que debe ir en B, no en A.

Diferencia honesta con su montaje: ellos comparan con espectros reales de todos los isómeros;
nosotros solo tenemos fragmentación in silico, así que nuestros "iones diagnósticos" son masas
predichas exclusivas, evidencia más débil.

## 3. Medición: ¿hay masas exclusivas donde hagan falta?

Sobre las 14 consultas recuperables, contando masas ionizadas exclusivas de cada lado en la
ventana útil `60 ≤ m/z ≤ precursor − 5`:

| Medición | Valor |
|---|---|
| Casos con ≥1 masa exclusiva **por cada lado** | **14 de 14** |
| Exclusivas de la verdad | mediana 21, mínimo 1 |
| Exclusivas del top-1 | mediana 26, mínimo 2 |
| Casos con 0 exclusivas en algún lado | **0 de 14** |

Incluidos los 3 que la ronda 27 llamó casi degenerados: tienen 1–2 por lado, no 0. Por ejemplo
`BT_2bfc9093d` (C26H30O7, verdad en el puesto 3) distingue en 57.03 y 401.2 frente a 71.05 y
387.18 del top-1. Es decir: la evidencia existe en los tres, pero cae en las zonas que Z-1
maltrata, masas bajas (el peso `(mz/prec)^1.84` de MetFrag las deja casi sin voz) y masas
cercanas al precursor.

### Profundidad de corte: 1 enlace no alcanza

| Profundidad | Firma mediana | Exclusivas verdad | Exclusivas top-1 | Casos sin discriminador en un lado |
|---|---|---|---|---|
| 1 corte | 22 masas | 2 | 2 | **5 de 14** |
| 2 cortes | 121 masas | 21 | 26 | **0 de 14** |

Con un solo corte se pierde el discriminador en 5 de 14 casos. Hay que usar 2 cortes y
compensar el ruido con el coste de ruptura, no recortando la profundidad.

## 4. Fórmula de Z-3

Para un par de candidatas `(i, j)` de la **misma fórmula** (nunca entre fórmulas distintas):

1. `E_i = {masa + pol·1.00727646 : masa ∈ firma(i) \ firma(j), 60 ≤ masa_ion ≤ precursor − 5}`,
   y `E_j` igual al revés. Se guarda el coste de ruptura mínimo `c(m)` de cada masa.
2. Para cada espectro seleccionado, cada masa `m ∈ E_i` se busca entre los picos con
   `tol = max(mz·10e−6, 0.005)` y desplazamientos de H `k ∈ {−2…+2}`, como en Z-1.
3. Evidencia a favor de `i`:
   `ev_i = Σ_{m ∈ E_i observada} it(m)^0.59 · exp(−c(m)/C)`
   con `C = 150` kcal/mol, de modo que una ruptura de 83 pesa 0.57 y una de 300 pesa 0.14.
   **No** se usa el factor `(mz/prec)^1.84`: en esta comparación las masas bajas son
   justamente donde está el discriminador en 2 de los 3 casos difíciles.
4. `Z3(i,j) = (ev_i − ev_j) / (ev_i + ev_j + 0.05)`, en `[−1, +1]`, promediado por espectros, y
   además un voto: fracción de espectros con el signo a favor de `i`.

### Por qué esto es mucho más limpio que Z-1

La ronda 26 midió que un m/z aleatorio queda explicado por azar el **0.7 %** de las veces. Con
una mediana de 21 masas exclusivas por lado, el número esperado de coincidencias por azar es
~0.15 por lado. Así que **un solo pico exclusivo observado ya es evidencia fuerte**, mientras
que en Z-1 el mismo pico es 1 de ~40 picos explicados y mueve el puntaje en milésimas.

Asimetría importante: la presencia de una masa exclusiva es informativa; su **ausencia casi no
lo es**, porque un fragmento predicho puede simplemente no formarse. Z-3 debe premiar presencia,
no castigar ausencia; el `+0.05` del denominador y la normalización por suma hacen eso.

## 5. Puertas y riesgos

- **Solo misma fórmula.** Entre fórmulas distintas no hay masas compartidas y el término de
  masa ya decide.
- **Solo pares adyacentes del top-6**, como ya hace `cell_09`. No reordenar la cola.
- **Mantener los guardas del stack**: `library_max ≥ .87/.90` protege al líder, y la protección
  de slots de entrenamiento intacta.
- **Es un mecanismo de precisión, con coste en cobertura** (74→21 falsos positivos, 67→55
  verdaderos en el trabajo de 2026). Por eso va en B, con A sin tocar.
- **Umbral**: ellos usan 0.9 sobre un producto escalar. Aquí hay que calibrarlo en los paneles
  294/357 con IC95, no copiarlo.

## 6. Lo que pido a experimentos, barato y decisivo

1. Sobre las 14 consultas de la ronda 27, con los espectros reales de `train.parquet`: ¿en
   cuántas se **observa** al menos una masa exclusiva de la verdad, y en cuántas el signo de Z-3
   favorece a la verdad? Son 14 consultas, segundos de CPU. Si el signo acierta en ≥9, Z-3 entra;
   si acierta en 7 o menos, no vale el riesgo a dos días del cierre.
2. Sobre el test completo, sin etiquetas: ¿en cuántas de las 400 consultas dispararía la puerta
   (top-1 y puesto 2 de la misma fórmula, con ≥1 exclusiva observada a favor del puesto 2)? Ese
   número es `m` y con él se calcula el valor esperado de la segunda final con la aritmética de
   la ronda 22.

## 7. Lo que no está medido

- No pude puntuar Z-3 contra espectros reales: `train.parquet` y `test.parquet` no están en este
  contenedor. Todo lo de la sección 3 es estructural: dice que la diferencia **existe**, no que
  se **observe**.
- `C = 150`, la ventana `60 … precursor − 5` y el `+0.05` son elecciones mías razonadas, no
  calibradas.
- La extrapolación del panel Rypar al test es inferencia, no dato. Rypar es clase 3 dura.

Fuentes consultadas en esta ronda:
- [Differentiation of disaccharide isomers via diagnostic-ion-weighted spectral library searching, *Analyst* 2026](https://pubs.rsc.org/en/content/articlehtml/2026/an/d6an00268d)
- [Crotti et al., Tandem mass spectrometry approaches for recognition of isomeric compounds mixtures, *Mass Spectrom. Rev.* 2023](https://analyticalsciencejournals.onlinelibrary.wiley.com/doi/10.1002/mas.21757)
