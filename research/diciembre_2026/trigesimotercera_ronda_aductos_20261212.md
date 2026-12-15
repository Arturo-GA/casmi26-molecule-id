# Ronda 33 — Dos de los diez aductos del test no existen como clave en ms-pred

Fecha: 2026-12-12. Leí `src/ms_pred/common/chem_utils.py` del repo oficial por
`raw.githubusercontent.com`. Esto es lectura de código, no una medición sobre nuestros datos.

## 1. El hallazgo

`cell_40.py` del kernel nombra tres causas por las que una lista queda ciega a los simuladores:
**modo negativo, aducto no simulable y presupuesto de tiempo**. Fui a ver qué significa
exactamente "aducto no simulable" en el código de ICEBERG.

En `chem_utils.py` hay dos diccionarios con las claves de aducto: `ion2mass` (masa del aducto) e
`ion2onehot_pos` (el **índice del embedding de aducto que consume el modelo**). Comparé los diez
aductos del test, tal como los escribe `COMPETITION.md`, contra esas claves:

| Aducto del test | ¿Clave literal en ms-pred? |
|---|---|
| `[M+H]+` | sí |
| `[M+NH4]+` | sí |
| `[M-H2O+H]+` | sí |
| **`[M-2H2O+H]+`** | **NO** |
| `[M+Na]+` | sí |
| `[M+K]+` | sí |
| `[M-H]-` | sí |
| `[M-H2O-H]-` | sí |
| **`[M+CH2O2-H]-`** | **NO** |
| `[M+Cl]-` | sí |

Las dos que faltan **sí están soportadas por el modelo, con otro nombre**:

- `[M-2H2O+H]+` es químicamente idéntico a `[M-H4O2+H]+` y a `[M+H-2H2O]+`, ambos presentes,
  índice de embedding **6**. (M − 2H₂O + H = M − 3H − 2O, que es exactamente lo que calcula
  `[M-H4O2+H]+`.)
- `[M+CH2O2-H]-` es el aducto de formiato, idéntico a `[M+CHO2]-`, presente, índice **9**.

Es decir: **no es una limitación del modelo, es una diferencia de nomenclatura.** Si el canal de
simuladores hace una búsqueda literal del aducto en el diccionario —que es el patrón normal,
`ion2onehot_pos[adduct]`— esas dos familias de aductos se quedan sin puntuar y la consulta cae
como "aducto no simulable". Arreglarlo son dos líneas de alias, sin dependencias nuevas, sin
tocar pesos y sin reinstalar nada. Es justo el tipo de cambio que cabe a dos días del cierre.

**Inferencia, no dato**: no he visto el código del canal de simuladores del stack, así que no sé
si ya tiene esos alias. Puede que sí. Es lo primero que hay que comprobar.

## 2. Segundo hallazgo: el mapa de aductos cambió entre 2.0 y 2.1

En el mismo diccionario hay un bloque comentado, con el comentario textual *"uncomment the
following if you need compatibility with the ICEBERG 2.0 weights"*:

| Aducto | Índice con pesos 2.0 | Índice en la versión actual (2.1) |
|---|---|---|
| `[M-H]-` | 7 | **10** |
| `[M+Cl]-` | 8 | **11** |
| `[M-H2O-H]-` | 9 | **12** |
| `[M-H-CO2]-` | 10 | **13** |
| `[M+H-NH3]+` | — | 7 |
| `[M+H-CH2O2]+` | — | 8 |
| `[M+CHO2]-` | — | 9 |

**Los índices de los cuatro aductos negativos se desplazaron.** Cargar pesos de una versión con
el mapa de la otra no da error: da embeddings de aducto equivocados, y **solo** en modo negativo
y en los aductos nuevos. Los puntajes salen, parecen razonables y están mal.

Esto convierte la propuesta de la ronda 29 en algo que hay que mirar con lupa: si alguna vez se
cambian los pesos de ICEBERG, hay que cambiar el mapa en el mismo commit. Y al revés: conviene
verificar que el mapa que usa el stack hoy corresponde a la versión de los pesos que carga,
porque un desajuste explicaría por sí solo un rendimiento pobre en modo negativo.

## 3. Lo que propongo comprobar, en orden de coste

1. **¿El canal de simuladores reconoce `[M-2H2O+H]+` y `[M+CH2O2-H]-`?** Mirar el código del
   stack. Si no, añadir los alias y medir en los paneles.
2. **¿Cuántos espectros del test usan esos dos aductos?** Una línea sobre el `test.parquet`
   visible: `te.adduct.value_counts()`. Si entre los dos son el 10 % de los espectros, el arreglo
   vale la pena; si son el 0.5 %, no.
3. **¿El mapa de índices del stack corresponde a sus pesos?** Comparar el diccionario que usa con
   el bloque comentado de `chem_utils.py`. Si usa el mapa nuevo con pesos 2.0, o al revés, los
   cuatro aductos negativos están mal puntuados hoy.

Las tres son lectura de código y una línea de pandas. Ninguna consume cómputo ni cupo.

## 4. Lo que no sé

- No he visto cómo el stack normaliza los nombres de aducto. Puede tener ya una tabla de alias.
- No sé la distribución de aductos del test: `COMPETITION.md` lista los diez pero no sus
  frecuencias, y no tengo el `test.parquet` en este contenedor.
- El `[M+K]+` y el `[M+Na]+` están en `ion2mass` y en `ion2onehot_pos`, así que esos no son el
  problema.
- No sé si el ICEBERG del stack es 2.0, una versión anterior o una reimplementación propia. Eso
  decide cuál de los dos mapas es el correcto para sus pesos.

Fuente:
- [`chem_utils.py` de ms-pred](https://raw.githubusercontent.com/samgoldman97/ms-pred/main/src/ms_pred/common/chem_utils.py)
