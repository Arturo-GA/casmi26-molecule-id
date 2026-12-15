# CASMI 2026, ronda 27: qué química tiene un producto natural que no está en PubChem (12-dic-2026, ~13:50 UTC / 08:50 Perú)

Siguiendo con la lectura de `structures.csv` de HSQC-Atlas sin descargarlo, el archivo trae las etiquetas de **NPClassifier** por estructura. Como el 95-98 % de esas 8.815 estructuras no tiene CID de PubChem (ronda 16, actualización), su distribución química es la mejor estimación pública que tenemos de **cómo es la química de la clase 3**.

**[dato]** = leído por mí en el archivo; **[inferencia]** = razonamiento propio.

---

## 1. La medida

**[dato]** Sobre las **primeras 60 filas de datos**, la columna `npclassifier_pathway`:

| Vía | Filas |
|---|---|
| **Terpenoides** | **28** |
| Shikimatos y fenilpropanoides | 16 |
| Policétidos | 5 |
| Alcaloides | **3** |
| Policétidos \| Terpenoides | 2 |
| Aminoácidos y péptidos, ácidos grasos, carbohidratos | 1 cada uno |
| Vacío | 3 |

Y las superclases más frecuentes: flavonoides 7, sesquiterpenoides 7, diterpenoides 6, triterpenoides 6, monoterpenoides 4.

## 2. La comparación que importa

| Vía | `enveda-np-examples` (250, clase 1) | HSQC-Atlas (60 filas, sin CID de PubChem) |
|---|---|---|
| Terpenoides | 16 % | **47 %** |
| Shikimatos y fenilpropanoides | 25 % | 27 % |
| Alcaloides | **24 %** | **5 %** |
| Policétidos | 7 % | 8 % |

**[inferencia]** La diferencia es grande y va en una dirección concreta: **los productos naturales que son nuevos en la literatura y no están en PubChem son abrumadoramente terpenoides, y casi no son alcaloides.** Los ejemplos públicos de Enveda, que son todos de clase 1 por construcción, dan la imagen contraria en alcaloides.

Esto concuerda con dos cosas que ya sabíamos por separado:
- las tres series que Enveda patenta son terpenoides (witanólidos, labdanos, sesquiterpenos);
- el informe del 9-dic ya proponía subir el peso de terpenoides para el privado, pero lo marcaba como inferencia sin apoyo. **Ahora tiene un apoyo medido**, aunque sea pequeño.

**[inferencia]** La lectura química es razonable: un terpenoide nuevo suele ser una decoración más de un esqueleto conocido, y hay decenas de miles de combinaciones posibles, así que la literatura produce terpenoides nuevos sin parar. Los alcaloides nuevos son más raros porque sus esqueletos son más escasos y están más explorados.

## 3. Qué hacer con esto

1. **Para P-1**, si hay que limitar cuántas candidatas de HSQC-Atlas se insertan: **priorizar por `npclassifier_pathway = Terpenoids`**, que además viene en el archivo y no hay que calcularlo.
2. **Para el perfil del test** (`perfil_test_privado_pesos.json`): en el **estrato de clase 3**, subir terpenoides y bajar alcaloides. No en el resto de los estratos: en clase 1 y 2 los ejemplos de Enveda siguen siendo la mejor referencia.
3. **Para la ronda 2 (hueco C, alcaloides)**: aquella ronda concluyó "aceptar el empate en alcaloides" tras no encontrar ninguna señal que valiera los días restantes. Este dato la refuerza desde otro ángulo: si los alcaloides son el 5 % de la clase 3, el premio por resolverlos ahí es aún menor de lo que parecía.
4. **Para T-3 (ronda 18)**: al medir la distancia al catálogo conviene **informarla por vía**, porque si los terpenoides dominan la clase 3 y resultan estar a una edición del catálogo, el VT tiene más techo del que sugiere el promedio.

## 4. Límites, que son serios

- **60 filas de 8.815.** Es un 0,7 %, y además son las primeras del archivo, no una muestra aleatoria. Si el archivo está ordenado por algo correlacionado con la química, el sesgo puede ser grande. Esto hay que rehacerlo sobre el archivo completo en cuanto se descargue; es una línea de código.
- **Sesgo de selección de la fuente.** HSQC-Atlas solo toma artículos que publican datos de HSQC, y los artículos de elucidación de terpenoides nuevos dependen mucho de la RMN. Eso infla los terpenoides. Pero los alcaloides también se elucidan por RMN, así que la caída de los alcaloides del 24 % al 5 % no se explica solo por el sesgo del método.
- No es el test. Es la literatura reciente de productos naturales de plantas, que es el mejor retrato público disponible de la clase 3, no la clase 3 del test.
