# Ronda 46 — Hallazgo: en moléculas muy tautomerizables **la clave de la métrica no converge**

Fecha: 2026-12-12 (hora de Perú). Hilo: "Averiguar cómo es el test oculto".
Medido con **RDKit 2026.03.3**, la versión exacta que fija el scorer, y con su orden oficial.

## Lo que se probó, y por qué

La ronda 30 dejó claro que el scorer canonicaliza tautómeros con
`rdMolStandardize.TautomerEnumerator().Canonicalize(mol)`, con los parámetros por defecto. Ese
enumerador tiene un **tope interno de transformaciones**. La pregunta: en las moléculas grandes y
muy tautomerizables de la cola alta del test (polifenoles, glicósidos, taninos), **¿se alcanza el
tope, y si se alcanza, la canonicalización sigue siendo única?**

Prueba directa: enumerar con el propio RDKit los tautómeros de una molécula y **canonicalizar cada
uno**. Si la canonicalización es un punto fijo de verdad, **todos** deben dar la misma clave.

## El resultado

| Molécula | Fórmula | Tautómeros | Estado del enumerador | Claves distintas |
|---|---|---|---|---|
| Glicósido tipo rutina | C27H30O17 (626,1483) | 162 | **MaxTransformsReached** | **1** (los 162) |
| Trisacárido de flavona | C33H40O21 (772,2062) | 57 | Completed | **1** (los 57) |
| **Tanino poligaloílo** | C21H14O15 (506,0333) | 857 | **MaxTransformsReached** | **5** entre los 200 probados |

En el tanino, los 200 tautómeros probados se reparten así: **151 dan HEUJCYWSYODULX** (la misma que
la forma original), 17 dan LQLQPTVBABCNAY, 13 dan MLXDKVRDAOOBFG, 2 dan RSRHRBYDAKVCPC, y hay una
quinta clave.

**O sea: cuando el enumerador se queda corto, la forma canónica depende de por dónde se empezó.**

## Qué significa para el envío

**El riesgo concreto:** para una molécula muy tautomerizable, una candidata **químicamente correcta
pero escrita como otro tautómero** que el de la solución **no casa**. No es un fallo del pipeline ni
de la química: es el tope del enumerador.

Y es un **fallo silencioso**: en nuestras métricas locales se ve como un acierto si comparamos con
nuestra propia forma, y en Kaggle se ve como un fallo, sin más explicación.

**Lo que acota el riesgo:**

- **No pasa siempre.** De tres moléculas grandes, dos convergen, y una de ellas incluso alcanzando el
  tope. Alcanzar el tope **no implica** divergencia.
- **La forma mayoritaria gana.** En el tanino, el 75 % de los tautómeros canonicalizan a la misma
  clave que la forma escrita de manera convencional. Si nuestra candidata y la solución del anfitrión
  vienen **del mismo catálogo** (COCONUT, PubChemLite), las dos parten de la misma escritura y la
  clave coincide.
- **Por eso el riesgo está concentrado en las candidatas que GENERAMOS**, no en las que recuperamos:
  las ediciones del bloque VT, las reconstrucciones por reglicosilación (ronda 33), y cualquier SMILES
  que escribamos nosotros. Esas parten de una escritura nuestra, no de la del catálogo.

## Las dos acciones que se siguen

1. **Preferir siempre la cadena SMILES del catálogo.** Si una candidata generada corresponde a una
   identidad que **ya está en el pool**, escribir en el `submission.csv` **la SMILES del catálogo**, no
   la nuestra. Es gratis, no cambia qué molécula se propone, y elimina el riesgo de tautómero para
   esa candidata.
2. **Medir cuántas candidatas tienen la clave inestable.** Para cada candidata del top-25: enumerar
   sus tautómeros (tope por defecto), canonicalizar hasta N de ellos y contar claves distintas.
   Las que den más de una son las moléculas donde **la escritura importa**. Si son cuatro gatos, se
   cierra el tema; si son muchas y están en la cola alta, la acción 1 pasa a ser obligatoria.
   El script de abajo hace justo esa prueba.

## Lo que esto NO dice

- **Son tres moléculas**, dos de ellas escritas a mano por mí (el glicósido tipo rutina y el tanino
  son construcciones mías con la conectividad correcta, no las estructuras reales con su
  estereoquímica). Lo que se mide es el **comportamiento del canonicalizador**, no la química de
  ningún compuesto concreto del test.
- **No sé con qué escritura está la solución del anfitrión.** El código oficial pasa su propia SMILES
  por la misma función, así que el riesgo existe solo si nuestra escritura y la suya **difieren en el
  tautómero de partida**. No puedo medir eso sin la solución.
- **No he medido ninguna candidata real**: no tengo el pool ni las submissions aquí.
- El recuento del tanino se detuvo en 200 de 857 tautómeros por tiempo de cálculo (la prueba completa
  tardaba más de dos minutos). Las proporciones son de esos 200.
- No se tocó ningún archivo del repositorio ni ninguna submission.

## Script

`/mnt/project-files/investigacion/tautomeros_inestables_prueba.py`

---

## CIERRE (2026-12-12, ronda 52)

Medí la prevalencia en 24 estructuras de 9 clases y el reparto de claves en los casos
sospechosos. Dos correcciones a esta ronda:

1. **`MaxTransformsReached` no es señal de riesgo.** 6 de 24 alcanzan el cap y solo 1 es
   inestable: quercetina, antocianidina, rutina y tetraciclina lo alcanzan y dan 1 sola clave.
2. **En los dos casos inestables, la clave de la forma original ES la mayoritaria** (cuota 0,76 y
   0,81). No hay que reservar puestos para formas alternativas.

No existe detector barato: el test de 3 puntos no los flaguea y detectar de verdad cuesta 0,7-2,2 s
por candidata (5-9 h sobre el envío completo). Asunto **cerrado, no reabrir**. Lo único que queda
es la regla de no reescribir los SMILES del pool. Detalle en
`quincuagesimosegunda_ronda_clave_mayoria_20261212.md`.
