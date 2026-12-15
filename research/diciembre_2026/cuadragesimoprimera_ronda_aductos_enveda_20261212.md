# Ronda 41 — El código de Enveda contesta dos preguntas abiertas y corrige mi ronda 33

Fecha: 2026-12-12. Lectura del repositorio `enveda/enveda-180` por `raw.githubusercontent.com`,
licencia MIT. Es el código con el que Enveda produjo la biblioteca Enveda-180, el mismo timsTOF del
test, así que define la convención de nombres y el procesado que llega a `train.parquet` y a
`test.parquet`.

## 1. La energía de colisión es un escalar en múltiplos de 5 eV (cierra la puerta G0)

En `data_processing/extraction/load.py`:

```python
if "collision_energy" in msms_df.columns:
    msms_df["collision_energy"] = msms_df["collision_energy"].apply(round_to_nearest_5)

def round_to_nearest_5(number):
    return round(number / 5) * 5
```

**La energía de colisión se redondea al múltiplo de 5 más cercano y es un escalar.** No es una
rampa ni un array. Eso contesta la puerta G0 que pedí en la ronda 26: la premisa de Z-2 (energías
distintas comparables) es viable en principio, y el `np.nanmean` de nuestro `cell_05.py` es solo
código defensivo, no indicio de rampa.

Sigue abierta la puerta G1, que es un recuento: **cuántas moléculas del test tienen ≥3 energías
distintas con el mismo aducto.** Pero ahora sabemos que los valores son limpios: 10, 20, 30, 40…

## 2. La lista de aductos de Enveda, y la corrección a mi ronda 33

`COMMON_ADDUCTS` en el mismo fichero, literal:

```
[M+Br]-      [M+Hac-H]-   [2M-H]-      [2M+FA-H]-   [2M+Hac-H]-
[M-H]-       [M+Cl]-      [M+FA-H]-    [M+H]+       [M+Na]+
[M+NH4]+     [M+K]+       [2M+Na]+     [2M+H]+      [M-H2O+H]+
[M-H2O-H]-   [M-H4O2+H]+
```
más `CATION_ADDUCTS = ["[M]+"]`.

Esto cambia mi conclusión de la ronda 33 en un punto y la refuerza en otro:

| Aducto, nombre de Enveda | ¿Clave literal en ms-pred? | Qué cambia |
|---|---|---|
| **`[M-H4O2+H]+`** | **SÍ**, índice 6 | **Me corrijo**: en la ronda 33 lo escribí como `[M-2H2O+H]+` tomándolo de nuestro `COMPETITION.md`, que parece ser una paráfrasis nuestra. Con el nombre de Enveda **no hay problema de alias** |
| **`[M+FA-H]-`** | **NO** | **El hueco es real**, pero con otro nombre del que dije. ms-pred lo tiene como `[M+CHO2]-`, índice 9. Enveda lo escribe `[M+FA-H]-` (FA = ácido fórmico). Son el mismo aducto de formiato |

Así que de los dos huecos que anuncié, **uno se cae y el otro se confirma**, y además ahora sé el
nombre exacto que hay que mapear: `[M+FA-H]-` → `[M+CHO2]-`.

## 3. Lo que además aparece y conviene tener en cuenta

El pipeline de Enveda busca aductos que **ms-pred no soporta en absoluto**:

- **Acetato**: `[M+Hac-H]-`.
- **Bromuro**: `[M+Br]-`.
- **Cinco aductos de dímero**: `[2M-H]-`, `[2M+FA-H]-`, `[2M+Hac-H]-`, `[2M+Na]+`, `[2M+H]+`.

Los dímeros son un caso aparte y peligroso: el precursor es 2M, así que **cualquier simulador que
asuma un precursor de una sola molécula fragmenta mal**, no solo deja de puntuar. Nuestro
`COMPETITION.md` dice que el test tiene 10 aductos y ninguno es dímero ni acetato ni bromuro, así
que probablemente no nos toca. Pero si apareciera uno, sería un error silencioso y grave, no una
abstención.

## 4. La comprobación de una línea que lo cierra todo

Mi error de la ronda 33 viene de haber tomado los nombres de aducto de nuestro propio resumen en
vez de del fichero. La forma de no volver a equivocarse:

```python
print(sorted(pd.read_parquet(COMP/'test.parquet', columns=['adduct']).adduct.unique()))
```

Con esa lista literal se comprueba, uno por uno, qué nombres existen como clave en el diccionario
del canal de simuladores. Y de paso contesta la puerta G1 si se añade:

```python
te.groupby(['molecule_id','adduct']).collision_energy_ev.nunique().ge(3).groupby('molecule_id').any().mean()
```

Dos líneas, cero cómputo, cero cupo. Es lo que vengo pidiendo desde la ronda 26 y ahora está
mejor dirigido.

## 5. Lo que no sé

- **No sé qué nombres usa literalmente `test.parquet`.** Puede usar los de `COMMON_ADDUCTS`, o una
  normalización posterior distinta. Por eso la comprobación de una línea.
- No sé si el canal de simuladores del stack normaliza nombres antes de buscar; si lo hace, puede
  que ya cubra `[M+FA-H]-`.
- El repositorio es el del procesado de Enveda-180 (química sintética tipo fármaco). El test son
  productos naturales medidos por el mismo grupo en el mismo instrumento, así que asumo la misma
  convención, pero es una inferencia, no un dato.
- `COMPETITION.md` es un resumen nuestro. Conviene corregir allí los nombres de aducto cuando se
  tenga la lista literal, para que nadie más se apoye en la paráfrasis.

Fuentes:
- [`enveda/enveda-180`, `data_processing/extraction/load.py`](https://raw.githubusercontent.com/enveda/enveda-180/main/data_processing/extraction/load.py)
- [`enveda/enveda-180`, README (licencia MIT)](https://raw.githubusercontent.com/enveda/enveda-180/main/README.md)
