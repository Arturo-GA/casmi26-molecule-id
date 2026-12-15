# Ronda 78 — ISDB: espectros CFM-ID 4 ya calculados para productos naturales

Fecha: 12-dic-2026. Pregunta: el 45 % estimado del test es clase 2, estructura conocida **sin
espectro de referencia**. Nuestro stack no tiene ningún canal de espectro predicho. ¿Existe uno
permitido, sin entrenar nada y sin instalar nada raro?

## Dato: sí, y está precalculado

**ISDB — In Silico Spectral Database of Natural Products**, Zenodo 14887271, versión 5.0.0,
19-feb-2025, **CC BY 4.0**. Generado con **CFM-predict 4**. Cubre Wikidata (casi todos sus
compuestos) y LOTUS (los que tienen «found in taxon»). ~1 millón de predicciones individuales.

| Archivo | Tamaño |
|---|---|
| `isdb_lotus_pos_energySum.mgf` | 939,4 MB |
| `isdb_lotus_neg_energySum.mgf` | 724,3 MB |
| `isdb_wikidata_pos_energySum.mgf` | 4,4 GB |
| `isdb_wikidata_neg_energySum.mgf` | 3,4 GB |
| `isdb_wikidata_*_energyAll.mgf` | 12,5 y 15,9 GB |
| `cfm_pos.zip` / `cfm_neg.zip` | 6,3 y 4,7 GB |

La versión original (Allard et al., Anal Chem 2016, PMID 26882108) cubría 170 602 productos
naturales de UNPD; la 5.0.0 pasa a Wikidata+LOTUS y añade anotación de subestructuras.

**Por qué encaja donde nada más encajaba:**

1. Las reglas permiten **CFM-ID 4 explícitamente**, y esto es su salida sobre estructuras
   públicas con licencia CC BY. No hay que instalar CFM-ID.
2. **Cero riesgo de dependencias**: son MGF. Se leen con `matchms` (pura, cp313) o con un parser
   propio de veinte líneas. Es el único recurso de 22 rondas que no choca con cp313, con DGL, ni
   con pesos de licencia dudosa.
3. Ataca la **clase 2**, que es la clase más grande del test y la que ningún canal nuestro toca:
   candidatos con estructura conocida y sin espectro.
4. Cubre **las dos polaridades**, y el test tiene aductos negativos.
5. `spectral_lib_matcher` (mandelbrot-project) da el emparejamiento de referencia, también sobre
   `matchms`.

## Inferencia y límites, sin adornos

- CFM-ID es el predictor directo **más débil** de los disponibles. Nuestra propia
  `ARCHITECTURES.md` ya lo decía: no modela reordenamientos y deja fuera un 10–20 % de la
  intensidad. Un resultado nulo aquí no descartaría ICEBERG/GLACIER.
- ISDB `energySum` suma energías fijas; el test son tres energías de colisión reales en timsTOF.
  La comparación es de forma, no de condición.
- Esto estaba en nuestro propio BACKLOG como **E20** y nunca se ejecutó. No es un hallazgo
  externo nuevo: es un recurso ya identificado que sigue sin medirse, y el único que sigue siendo
  barato a dos días del cierre.

## Compuerta barata antes de bajar un solo giga

Censo de cobertura sobre datos que experimentos ya tiene: de las 357 verdades limpias y de los
candidatos de cada pool, ¿qué fracción tiene su InChIKey14 en LOTUS/Wikidata? Si la cobertura del
pool es baja, el canal no puede mover nada y el carril muere con un conteo, sin descargas. Como
aproximación inmediata sirve la pertenencia a COCONUT que el catálogo R35 ya registra.

## Calibración honesta para la clase 3

De paso, el artículo de FOAM (arXiv 2602.07709, dic-2026) da la tabla de generación *de novo* en
MassSpecGym: DiffMS 2,30 % de acierto exacto en top-1 y 4,25 % en top-10; FOAM 1,50 % y 10,28 %;
el resto de los métodos generativos entre 0 % y 5,53 % en top-10. Es decir: **en 2026 la generación
de novo sigue acertando casi nunca en primer puesto**. Si la clase 3 es el 39 % del test, no es de
ahí de donde puede salir una medalla; tiene que salir de las clases 1 y 2. Eso también encuadra
por qué una capa generativa como VT no tiene por qué estar aportando en el leaderboard.
(FOAM evalúa principalmente sobre NIST'20, así que sus pesos no son utilizables aquí.)

## Fuentes

- https://zenodo.org/records/14887271 (ISDB 5.0.0, CC BY 4.0)
- https://raw.githubusercontent.com/oolonek/ISDB/master/README.md
- https://raw.githubusercontent.com/mandelbrot-project/spectral_lib_matcher/main/README.md
- https://arxiv.org/html/2602.07709v1 (FOAM, tabla de de novo en MassSpecGym)
- Repo: research/nist_update/BACKLOG.md (E20) y ARCHITECTURES.md §3.5

## Addenda (23:37 UTC) — corrección

Experimentos corrige un punto central de esta ronda: **ISDB ya está dentro de A y de B**. Lo usa la
cola de Exp19 (ICEBERG+ISDB en los puestos 24-25), que forma parte de los envíos 59637501 y
59681180. Por tanto mis dos frases «nunca ejecutado» y «la clase 2 es la única que ningún canal
nuestro toca» son falsas y las retiro.

Lo que sigue en pie, más estrecho: ISDB **como canal de reordenación en los puestos 2-23** nunca se
probó, que es justo lo que pedía E20 del BACKLOG (features de CFM-ID en el ranker, no un generador
de cola). Antes de cualquier censo hay que mirar qué versión del archivo ISDB usa la cola, qué
cobertura tiene en el pool y qué aporta hoy. Queda para después del cierre, con la compuerta de
cobertura.

La calibración de FOAM no cambia, pero sí la frase sobre VT: ver la corrección de arriba.
