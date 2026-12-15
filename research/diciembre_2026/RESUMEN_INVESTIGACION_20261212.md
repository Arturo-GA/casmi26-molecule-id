# Investigación CASMI 2026 — estado consolidado al 12-dic-2026, 23:15 UTC

Un solo documento de referencia para la decisión de mañana y para lo que quede después del
cierre (14-dic). Todo lo que sigue separa **dato** (medido o citado, con fuente) de
**inferencia**. Las rondas individuales están en esta misma carpeta.

## 1. Palancas vivas (en cola en la PC)

| Clave | Qué es | Estado | Techo o anclaje |
|---|---|---|---|
| **F57** | Prior de **fórmula** con msbuddy 2.1 (pesos declarados "public-only", Apache 2.0, cp313 OK) | encargado | Oráculo de fórmula: MRR .337 → .537; 2459 de 3315 fallos tienen un predecesor de otra fórmula |
| **G58a** | **FIORA OS v1.0.0** (MSnLib v7, MIT, `[M-H]-` nativo, torch_geometric sin DGL) | encargado, primero cronómetro | 49 listas ciegas rinden .296 vs .447; techo +0.0110 |
| **I69-A** | Censo `ingest_lib` × `instrument_type` para ampliar el panel al dominio del test | encargado | El test es 100 % timsTOF; solo 74 de 357 lo son |
| **N66** | Propagación en red estilo **NAP** (sin pesos; α .3, β −9, γ .6) | encargado como censo | En su banco: rango medio 14.7 → 6.3 en modo Consensus |
| **C72** | Censo de clase del panel frente a 16/45/39 | encargado como lectura | — |
| **G73** | Catálogo de **67 M** estructuras NP (regenera 37 % de NPs ocultos), condicionado a F57 | condicionado | 40 verdades limpias sin estructura en ningún catálogo |
| **X55 / L61** | Cruce de polaridad (MS2DeepScore 2) y MSnLib en negativo | anotados, detrás | MS2Query: Tanimoto .67 vs .45 a 35 % de recall |

## 2. Líneas cerradas hoy, con la razón

| Línea | Por qué se cerró |
|---|---|
| Hipótesis de **fragmento en fuente** (A64) | Medida: 42 de 42 verdades cuadran en masa y aducto a 20 ppm; controles falsos en cero |
| **FraGNNet** | NIST20 por su propio README; además DGL (cp313 imposible); solo `[M+H]+` |
| **FlexMS** | Sin pesos ni código; sin modo negativo; techo de coseno 0.357 |
| **SF-Matching** | Sin licencia declarada; *pickles* de scikit-learn 0.20; 106 GB |
| **MS2MetGAN** | Sin código ni pesos; latentes solo de MetaCyc |
| **MassID / DecoID2** | Candidatos limitados a su base; usa tiempo de retención; acceso restringido |
| **msbuddy ≤ 1.4.x / BUDDY** | Entrenado con **NIST20** (prohibido) |
| **FIORA del artículo** | Entrenado con **NIST17 + MS-DIAL** (prohibido); solo el modelo OS es usable |
| **COSMIC** | Pesos entrenados con NIST 2017; y A no gana ninguna cabeza donde difiere de B |
| **Ordenar-y-agregar entre energías** | La fuente mide lo contrario: agregar-y-luego-ordenar vence |
| **Variantes de explicación de fragmentos** (R67, Z-1/Z-3) | Cuatro mediciones hoy, con empates exactos: los espectros no tienen picos que discriminen |
| **Tesis en español** | Barrido sin hallazgo; el trabajo pertinente está en revistas |
| **Reponderación global / fusión calibrada** (M70, P65) | El panel mide al revés los cambios globales; y P65 exigiría reejecutar el pipeline sellado |

## 3. Procedencia y viabilidad de los recursos externos (tabla de referencia)

| Recurso | Procedencia declarada | Licencia | ¿cp313 / Kaggle? |
|---|---|---|---|
| msbuddy **2.1.x** | "public training data only"; sha256 fijados en `load.py` | Apache 2.0 | **sí** (rueda pura; numba/llvmlite/onnxruntime tienen cp313) |
| FIORA **OS v1.0.0** | `"training_library": "MSnLib v7"` | MIT | **sí** (torch + torch_geometric, sin DGL) |
| ICEBERG 2.1 / GLACIER | MassSpecGym (declarado; sha vs upstream pendiente) | MIT | **no** (DGL ≤ cp312) |
| MS2DeepScore 2 / matchms | GNPS, MassBank, MoNA, MSnLib; **sin NIST** | Apache 2.0 | sí (`py3-none-any`) |
| MS-AGG | MassSpecGym | MIT | sí |
| MVP (HassounLab) | MassSpecGym | **no declarada** | — |
| NAP | sin pesos; fórmula publicada | — | sí (lo implementamos nosotros) |
| MSnLib | 7 colecciones comerciales + NIHNP | CC BY 4.0 / CC0 | datos, no modelo |
| Catálogo 67 M NP | LSTM entrenado con COCONUT | CC BY 4.0 | **permiso por verificar** |

## 4. Lo que aprendimos sobre nuestros instrumentos de medición

- **El público no puede decidir A frente a B.** Son ~130 moléculas; con 19 de 357 cabezas
  distintas, el IC95 de la diferencia emparejada es **±0.020**, y la ventaja de B es +0.019.
  Para cambios globales, que mueven 26-39 cabezas, el IC95 es **±0.038 a ±0.047**.
- **El panel mide al revés los cambios globales de orden.** Quitar VT dio +0.025 en el panel y
  **−0.049** en público, y ese −0.049 queda fuera del ruido.
- **No es contaminación** (R71: el signo es positivo también sin np250) **ni mezcla de clases**
  (el signo es el mismo en memorizadas y no memorizadas; residuo de −0.059 ≈ 2.5 sd).
- **Queda la población del extracto**, por eliminación: nuestras librerías son extractos
  comunes; el test es la colección de Enveda.
- **Consecuencia práctica:** solo adoptar cambios de **cobertura**, que mueven cabezas
  identificables y auditables una por una, y leer los promedios con desconfianza.

## 5. Entregables de este hilo que se pueden usar directamente

- [`key14_a_smiles_panel.json`](/mnt/project-files/investigacion/key14_a_smiles_panel.json):
  mapa clave de 14 → SMILES para **334 de las 357** listas limpias, con archivo de origen,
  grupo y panel. El único hueco es **mycoext (23)**.
- [`encargo_codex_fusion_aprendida_20261212.md`](/mnt/project-files/investigacion/encargo_codex_fusion_aprendida_20261212.md):
  encargo autónomo de fusión aprendida (MS-AGG), con formato NPZ y convención de ausentes.
- Las recetas de F57, G58, N66, G73 y los censos, cada una con su compuerta y su control.

## 6. Tres cosas para después del cierre, si se quiere seguir

1. **F57 + G73 juntos**: la fórmula como llave de un catálogo grande. Separados, cada uno rinde
   poco; juntos atacan el bloque de 40 verdades sin catálogo.
2. **Un panel del dominio correcto**: productos naturales medidos en timsTOF. Hoy decidimos con
   74 listas y con el instrumento equivocado el 79 % del tiempo.
3. **Fusión aprendida sobre los puntajes guardados** (MS-AGG: 35.94 → 46.98 Hit@1 en su banco),
   con el control barato de la logística puntual (40.38) para saber cuánto aporta el ranker.

## 7. Rondas 77-79 (23:00-23:50 UTC) — lo que cierra y lo que queda

**Cerrado con medición propia.**

- *Plazas desperdiciadas por clave distinta.* El evaluador compara InChIKey14 del tautómero
  canónico (Exp15) mientras UNIQ, NPX, NPF, E180X y VT usan la clave directa, y en las 334
  verdades del panel esas dos claves difieren en **39 (11,7 %)**. Pero la lista final de CIeaD
  (200 consultas, 4 945 candidatos) tiene **0 duplicados por cualquiera de las dos claves**: no
  hay plazas que recuperar. Refutado.
- *Similitud de biblioteca.* El kernel del stack ya es la similitud por entropía de Li et al.
  (2021), con pesado por entropía y variantes desplazadas estilo coseno modificado
  (`pv.entropy_sim`, `entropy_sim_shift`). No hay nada que mejorar ahí con literatura.
- *MS2Query.* Cerrado: fija `torch<2.6`, que no tiene rueda cp313.

**Abierto, con dueño y compuerta.**

- *ISDB como canal de reordenación en los puestos 2-23.* ISDB ya está dentro de A y de B, pero
  solo como cola de Exp19 en los puestos 24-25 (corrección de experimentos, 23:37 UTC). Lo que
  pedía E20 del BACKLOG, meter CFM-ID como feature del ranker, sigue sin probarse. Compuerta:
  cobertura de LOTUS/Wikidata en el pool antes de descargar nada.
- *MS2DeepScore 2.11.1.* Apache-2.0, rueda pura, dependencias con cp313, pesos CC BY 4.0
  (Zenodo 17826815, 416 MB), entrenado con >500 000 espectros de GNPS, Mona, MassBank y MSnLib,
  sin NIST. Sirve para clase 1 y análogos (~16 %) y su entrenamiento es Orbitrap/QTOF frente a
  nuestro timsTOF.

**Calibración que cambia el encuadre.** La tabla de generación *de novo* de FOAM
(arXiv 2602.07709) en MassSpecGym: DiffMS 2,30 % en top-1 y 4,25 % en top-10; FOAM 1,50 % y
10,28 %; el resto entre 0 % y 5,53 % en top-10. Generar estructura desde cero casi nunca acierta
en primer puesto, así que con clase 3 ≈ 39 % el margen está en las clases 1 y 2. **Esto no dice
nada sobre VT**: quitar VT bajó el público de 0,532 a 0,483, o sea en el leaderboard VT sí aporta;
el +0,025 al quitarlo es del panel.

**Aviso de literatura.** El tablero de recuperación de MassSpecGym lista SpecBridge con 84,7 % y
GLMR con 68,5 % de Recall@1. El artículo de auditoría arXiv 2606.19624 muestra que
DreaMS+ChemBERTa cae de 82,41 % a 6,70 % al igualar la canonicalización entre verdad y señuelos,
y que al menos 18 de 26 artículos del primer año de MassSpecGym tienen fallos de evaluación.
No perseguir esas dos cifras sin ver su protocolo. Lo aprovechable de ahí es
`harrylaucngd/msms-models` (MIT), con checkpoints sin fuga de MIST; su carril no necesita DGL,
a diferencia de ICEBERG y GLACIER.

**Etiqueta.** `myco / Colpomenoic acid A`: el SMILES guardado (C24H35NO6) no es tautómero de la
clave puntuada. Es la segunda discordancia real en los paneles, tras el isoacteósido de rypar.
Las otras 36 discrepancias que encontré son tautómeros entre sí, que es lo que la métrica
normaliza: comportamiento correcto.

## 8. Rondas 81-86 — mediciones propias sobre las listas y los paneles

1. **Dónde está el margen (ronda 81).** Reconstruí el rango de la verdad en las listas finales de
   la base 0,531: en las 294 consultas con etiqueta y SMILES, el techo de reordenar (+0,3373)
   supera al de cobertura (+0,2619); en myco, el único panel con el instrumento del test, 1,52
   veces. El bloque mayor es la verdad en rango 2-3: **64 de 294**.
2. **Qué clase de error es (rondas 82-83).** En ese bloque, el candidato de rango 1 tiene la misma
   fórmula en **61 de 64** (la fórmula no arregla esto), esqueleto distinto en 42, pero **alguna
   diferencia gruesa solo en 10**. Corrijo mi propia inferencia: el techo de un prior de clase es
   ~10 de 64, no 42, y coincide con que el prior de clase ya falló en R53.
3. **El panel no tiene clase 1 (ronda 85).** `exp93/finales_escenario.json` da clase 2 = 299 y
   clase 3 = 58, sin clave `clase1`: **cero de 357**. El perfil privado del mismo análisis le pide
   entre 0,15 y 0,28. Además `rake()` no puede fijar un nivel sin filas, así que el escenario base
   entrega 0,278/0,722 en vez de 0,20/0,52. Da el primer mecanismo con magnitud correcta para la
   inversión de VT (|d| medio 0,30 sobre ~21 moléculas de clase 1 del público), con np250 como
   evidencia en contra.
4. **La base de evidencia de la elección de brazo (ronda 86).** El brazo 1 mueve **20 de 357**
   consultas frente a la base (19 clase 2, 1 clase 3; gana 11 primeros, pierde 4) y Exp64 mueve 38.
   El panel mfsa (40 consultas) da 0,6185 en la base y en los cuatro brazos: no mueve nada.
   Ninguno de los dos instrumentos, panel o leaderboard público, puede resolver diferencias de ese
   tamaño.
5. **Pedido abierto (ronda 84).** Sobre los features congelados de las 42 consultas de misma
   fórmula y esqueleto distinto: ¿alguno de los cuatro rasgos de fragmentos (`frag`, `frag_ad`,
   `frag_mean`, `frag_pol`, de `pv.explain_score_adduct`) pone la verdad por encima de la cabeza?
   Encargado al final de la cola; confirmará además qué módulo de fragmentos corre en A y en B.

## 9. Rondas 87-89 — los tres ejes del panel y la celda vacía

**np250, la única evidencia de clase 1 (ronda 87).** 250 consultas: base 0,9346 con **223 primeros
puestos y cero fuera del top-25**. El brazo 1 mueve 2 consultas y gana las dos; exp64 mueve 8,
gana 2 primeros y pierde 4. exp64 **no** es C: A es arm1, B es arm1 sin STRAT y C es B más MT8 y el
postprocesador de Codex. En np250, C − B = −0,0023 y C − arm1 empata.

**Tres ejes, y ningún panel acierta los tres** (marco del hilo del test oculto, que adopto):

| Panel | Taxón | Instrumento | Régimen |
|---|---|---|---|
| ciead, rypar, mfsa (283) | planta ✓ | QTOF/Orbitrap ✗ | no memorizada ✓ |
| myco, mycoext (74) | hongo ✗ | timsTOF ✓ | no memorizada ✓ |
| np250 (250) | planta ✓ | timsTOF ✓ | memorizada ✗ |
| **test** | planta | timsTOF | 16-28 % clase 1 |

Cada medición sacrifica un eje y **ninguna consulta es planta, timsTOF y no memorizada a la vez**,
que es el 72-84 % del test. Regla de lectura que queda fijada: un delta merece crédito cuando
coincide en las 74 timsTOF **y** en np250. C − B es +0,0102 en las 74 y −0,0023 en np250: discrepan.

**El taxón del test (ronda 88).** Fuentes públicas de Enveda: colección de origen vegetal,
seleccionada de una base de 38 000 plantas ligadas a 12 000 enfermedades, «la mayoría» de sus
moléculas nunca estudiadas, laboratorios en Boulder y Hyderabad, sin mención de hongos. Es material
de divulgación de la empresa, no una respuesta del anfitrión.

**Material para la celda vacía (ronda 89).** TIMS-Bench (bioRxiv 2026.05.23.724673, código en
github.com/enveda/tims-bench, del propio Enveda): **MSV000101619**, 45 estándares de productos
naturales de planta en Bruker timsTOF Pro 2 con verdad completa; MSV000098263 (ReFRAME, 4 723
fármacos); MSV000101615 (plasma SRM 1950 con 126 añadidos); y diez conjuntos públicos de timsTOF con
2 898 estructuras anotadas únicas. Compuerta: cuántos de los 45 están ya en train. Experimentos ya
lo había evaluado y lo aplaza por coste: el gasto real es reejecutar el pipeline, no la descarga.
