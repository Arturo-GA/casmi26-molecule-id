# Encargo para Codex — Fusión aprendida (MS-AGG / LambdaMART) como candidata a final B

2026-12-12 · escrito por el hilo de investigación · destinatario: Codex, en la PC de Arturo
(CPU, paneles y réplicas) · cierre de la competencia: 14-dic-2026

---

## 0. Qué es esto y qué NO es

Es un encargo autocontenido para construir y **medir** un reordenador aprendido sobre los
puntajes por candidato que el stack del 0.532 ya produce, como candidato a **final B**.
Hoy la fusión del stack (Z-RRF, linaje cosmorin Iter17) tiene los pesos **puestos a mano**.
La hipótesis es que aprenderlos sobre nuestros propios paneles gana primeros puestos.

**No es** un pedido de entrenar nada en Kaggle, ni de subir nada, ni de cambiar el final A.
A se queda como está (base 0.532 = «0,532 + FRNet + cola»). Esto sólo puede ocupar el hueco
de B, y sólo si pasa los criterios de la sección 7. Si no los pasa, B sigue siendo
«sin STRAT» y este trabajo queda archivado como descarte con número.

**Autorizaciones:** este documento no autoriza `kernel-push`, `submit`, crear o actualizar
datasets, usar GPU, ni borrar o sobrescribir resultados existentes. Todo eso sigue
necesitando pedido explícito de Arturo. Lo que sí cubre: trabajo local en CPU, lectura de
réplicas y paneles, y escritura de artefactos nuevos en una carpeta nueva.

**Regla dura del proyecto:** nada entrenado con NIST. Este trabajo no introduce datos
externos de ningún tipo: aprende pesos sobre nuestros propios paneles etiquetados.

---

## 1. Por qué esta línea y no otra (contexto que no hace falta re-derivar)

- **Evidencia externa.** MS-AGG (arXiv 2611.40614, código MIT en `HassounLab/MS-AGG`)
  aprende a agregar puntajes de anotación ya existentes, con los modelos de anotación
  congelados. En MassSpecGym con pools por fórmula, LambdaMART alcanza **46,98 % de Hit@1**
  frente a **35,94 %** de ICEBERG, la mejor herramienta individual. Una regresión logística
  **puntual** llega a **40,38 %**, es decir: incluso lo más simple supera a la mejor
  herramienta sola.
- **Reserva honesta.** Su línea base son herramientas individuales **sin fusionar**; la
  nuestra ya es una fusión afinada. **La transferencia del salto no está demostrada.** Por
  eso el entregable es una medición, no una adopción.
- **Camino técnico despejado.** Kaggle corre CPython 3.13. `lightgbm` 4.7.0 publica rueda
  `py3-none` (universal), `catboost` 1.2.10 tiene cp313 y `scikit-learn` 1.10.0 tiene
  cp313. Frente a esto, DGL llega hasta cp312, que es lo que impide usar ICEBERG 2.1 o
  GLACIER dentro del notebook. De las líneas abiertas, ésta es la única que no tropieza con
  el entorno.
- **Dónde está el techo.** Replay de 607 listas: 335 verdades en el puesto 1; 69 en el
  puesto 2 (+0,057 de techo); 59 en los puestos 3-5 (+0,071); 59 en los 6-25 (+0,087); 85
  fuera de lista (+0,140). Un reordenador sólo puede cobrar los tres bloques del medio:
  **+0,215 como máximo absoluto**, y en la práctica una fracción pequeña de eso.

---

## 2. La matriz de puntajes: qué exportar

El formato objetivo es el de MS-AGG (`docs/DATA_FORMAT.md`), un NPZ leído con
`allow_pickle=False`:

| Campo | Forma | Contenido |
|---|---|---|
| `X` | `(N, F)` | Rasgos por candidato. `NaN` = ausente. Infinito prohibido. |
| `offsets` | `(Q+1,)` | Fronteras de consulta, de 0 a N. Ningún grupo vacío. |
| `query_ids` | `(Q,)` | `molecule_id`, únicos y no vacíos. |
| `candidate_keys` | `(N,)` | **InChIKey14** del candidato (tautómero canonicalizado, estéreo fuera). |
| `reference_keys` | `(Q,)` | InChIKey14 de la verdad del panel. Vacío = sin etiqueta. |
| `feature_names` | `(F,)` | Nombres únicos, en el orden de las columnas de `X`. |

Ese esquema basta: **no pide espectros, ni modelo preentrenado, ni GPU.** Se puede usar
`msagg` directamente, o reimplementarlo en 200 líneas; el formato es lo que importa, porque
es lo que permite comparar contra sus fusiones fijas (sección 6).

### 2.1 Aviso: `exp100/out/` no existe en mi copia; esto es lo que SÍ localicé

`exp100/out/` no está en mi contenedor, así que **no sé qué columnas emite**. Especifico el
contrato, no los nombres de archivo. Lo que sí encontré y sirve de punto de partida:

- **La fusión real está en `experiments/sesion_20261208/20261209/exp98/iter17_cell.py`**,
  función `_zscore_dict_for_cands` (línea 819) y `run_neon17_e160_12arch_fdb_fusion`. Ése es
  el linaje cosmorin Iter17. Es el archivo del que hay que leer los nombres de los canales.
- **`exp100/pod2/labels607.json`** son las etiquetas de las 607 listas del replay. Ésa es la
  fuente de `reference_keys`.
- `exp100/g1_rows.csv` (1.074 filas,
  `set,group,truth,k1,k2,ice_gap,mid,arm,n_nb,g1,g2,used1,used2,sec`) son comparaciones por
  pares de misma fórmula, no la matriz por candidato. No sirve como `X`, pero sí como
  ejemplo del formato de volcado.
- `exp74/rypar_blind.json` ya volca `arms.<arm>.scores` como lista de 2 × 31 (dos
  puntuadores por 31 candidatos: 25 base + 6 extras). **Es exactamente la forma que hace
  falta, con dos columnas en vez de veinte.** Ampliar ese volcado es la vía más corta.
- `research_wide/leaders_1208/above_0531/fr62/harmonized_fr_blend.py` tiene `_zscore`,
  `_dedup_cap` y `blend_apex_with_frnet`, con `DEFAULT_W=.75`, `MAX_W=1.`,
  `MAX_CANDIDATES=25` y **`FRNET_MAX_PROMOTE_RANK=3`**. Ese último es ya una guarda de
  promoción: conviene heredar la idea en la sección 5 en vez de inventar otra.

Lo que verifiqué que **no** sirve: `replay_ranked.csv` y los `submission_*.csv` por etapa
llevan **sólo** `molecule_id,smiles` con los SMILES en orden, sin puntajes; y
`analog_audit.csv` lleva unos pocos escalares por consulta
(`direct,n_nb,n_cands,top_pred,top_smiles,top_sc`), no una matriz.

**Primera tarea, por tanto:** comprobar si la réplica ya materializa puntajes por candidato.
Si sólo emite listas ordenadas, hay que **instrumentar la réplica para que los volque**, y
eso es un cambio en el arnés de la réplica, **no** en el pipeline. El pipeline no se toca:
si cambia, A y B dejan de ser comparables con lo ya medido.

### 2.2 Rasgos a exportar, y el filtro que decide cuáles valen

**Filtro duro: sólo rasgos que el notebook pueda calcular sobre el test OCULTO.** Kaggle
reejecuta el notebook sobre un test que no vemos. Cualquier rasgo que dependa de etiquetas,
de un cálculo hecho sólo en el panel, o de algo precomputado contra el test visible, está
prohibido: funcionaría en la medición y valdría 0 en el envío.

Candidatos, por familias (los nombres son del linaje del stack; usar los reales):

1. **Neural / huella**: puntaje de FPNet (`f · logits`), puntaje de FRNet, `top_sc` del
   canal de análogos, similitud de huella predicha.
2. **Biblioteca y referencia**: `lib_max` (el máximo de similitud contra la biblioteca de
   espectros), puntajes de APEX_EXTLIB, del canal de análogos (cell 33), de VT (cell 35).
3. **Masa**: el ppm con signo del candidato contra la masa neutra de la consulta, tal cual
   (**no** la penalización ya transformada), y `abs(ppm - MASS_CENTER)`. Dejar que el
   modelo aprenda la forma, en vez de heredar `MASS_FREE=3`/`MASS_FULL=8`/`MASS_W=0.15`.
4. **Simuladores**: puntaje de ICEBERG, de GLACIER, de MetFrag-lite. **`NaN` cuando el
   candidato no fue simulado**, nunca 0 (ver 2.3).
5. **Priores**: popularidad/documentación, NP-likeness, los canales NPX y NPF, APRIOR.
6. **Estructurales del candidato**, baratos y legales porque no usan etiquetas: número de
   anillos, número de anillos aromáticos, peso molecular exacto, cuenta de heteroátomos.
   No son señal por sí mismos, pero permiten que el modelo module los demás canales.
7. **De contexto de la consulta**, repetidos en todas sus filas: número de candidatos en la
   lista, número de espectros de la molécula, si tiene algún espectro positivo,
   si la lista es ciega para el simulador. Estos son los que dejan al modelo aprender
   *cuándo* confiar en cada canal, que es el mecanismo por el que MS-AGG gana.

Exportar **todas** las que estén disponibles y dejar que la regularización las pode. Lo que
no se puede hacer es elegirlas mirando el panel de validación.

### 2.3 Convención de valores ausentes: declararla y no cambiarla

MS-AGG lo dice así, y conviene copiarlo: *«RRF y Borda ordenan sólo las entradas finitas de
una columna y no asignan contribución a las ausentes; las columnas enteramente ausentes se
omiten»*, y *«[en la fusión Z] un candidato enteramente ausente recibe cero»*.

Regla para este trabajo: **ausente = `NaN`, nunca 0.** LightGBM trata `NaN` nativamente; un
modelo lineal necesita además una columna indicadora `is_missing_<canal>` por cada canal que
pueda faltar. La misma convención en el ajuste y en la predicción, y escrita en el
`MANIFEST.json` del artefacto.

Esto no es cosmético. Hay **49 listas ciegas** en el panel (33 por modo negativo, 16 por
`[M+NH4]+`), con MRR 0,296 contra 0,447 de las cubiertas. Si un simulador ausente entra hoy
como 0 y **sólo algunos** candidatos de la lista están ausentes, esos candidatos se hunden
frente a los que sí tienen puntaje: eso es sesgo, no falta de información. **Ya comprobé qué hace hoy la Z-RRF, y la respuesta es tranquilizadora.** En
`exp98/iter17_cell.py`, `_zscore_dict_for_cands` termina así, literal:

```python
ok = np.isfinite(vals)
if int(ok.sum()) < 2:
    return None
sd = float(np.std(vals[ok]))
if sd < 1e-9:
    return None
return np.where(ok, (vals - float(np.mean(vals[ok]))) / sd, 0.0)
```

Es decir: la media y la desviación se calculan **sólo sobre los valores finitos**, la columna
se **descarta entera** si hay menos de dos finitos o si no tiene varianza, y un candidato
ausente recibe **0,0, que tras estandarizar es la media de la columna**. O sea **neutro, no
el peor**. Mi sospecha fuerte de la ronda 50 queda retirada: no hay un «ausente = 0 = peor».

Queda un matiz real, menor, que Codex debe tener presente al construir `X`: un candidato
ausente queda clavado en la media exacta, así que **empata con todos los demás ausentes** y
queda por encima de cualquier candidato que el simulador sí puntuó **por debajo** de la
media. En una lista parcialmente cubierta eso eleva a los no puntuados sobre los que el
simulador rechazó. Si la verdad es uno de los rechazados por error del simulador, pierde.
No es «no contribución» como en RRF, es «contribución neutra», y conviene que el modelo
aprendido reciba además una columna indicadora `is_missing_<canal>` para poder distinguir
las dos situaciones en vez de heredar la convención a ciegas.

Nota de inconsistencia entre rutas de código, que vale la pena anotar: `exp74/score.py`
usa otra convención en su función `top()` — `if len(pairs) != len(keys) or not pairs:
return` — es decir **se abstiene por completo** si a cualquier candidato le falta el
puntaje. Dos rutas del mismo proyecto tratan los ausentes de forma distinta. No es
necesariamente un error (son decisiones distintas), pero hay que declarar cuál se usa.

---

## 3. La partición: mitades por esqueleto, no por molécula

Universo: las **357 listas limpias** del panel. De ahí:

- **Mitad de ajuste** y **mitad de validación**, aproximadamente 178 / 179.
- **Partir por esqueleto, no por molécula.** Agrupar por esqueleto de Murcko con estéreo
  quitado (`MurckoScaffold.GetScaffoldForMol` tras `RemoveStereochemistry`), hash estable, y
  asignar **esqueletos enteros** a una mitad u otra. Molécula a molécula hay fuga: dos
  flavonoides del mismo esqueleto en mitades distintas convierten la validación en
  memorización. Esto replica el criterio de R36 (A2095 / B2001 por hash de esqueleto) y el
  de R34; mantenerlo.
- Equilibrar las mitades por número de listas y por número de verdades en el puesto 2, con
  una búsqueda de asignación simple sobre los grupos de esqueleto. Fijar la semilla y
  guardar el manifiesto de la partición **antes** de ajustar nada.
- **El panel de hongos (Myco, 51, timsTOF) se reporta aparte** y no entra en el ajuste. Es
  el único panel con el instrumento del test, así que es la lectura más parecida al envío y
  no se puede gastar como datos de entrenamiento.
- **Prohibidos: np250 y los ésteres de liquen.** np250 está contaminado (248 de 250 en
  train). Los ésteres de liquen están contaminados por completo: censé los 313 y **los 313
  están en train**, 5 con referencias. Cualquier número sobre ellos es memorización.

Guardar `split_manifest.json` con: semilla, lista de esqueletos por mitad, lista de
`molecule_id` por mitad, conteos, y el sha256 de la matriz de la que se partió.

---

## 4. Regularización para ~300 consultas

Con ~178 consultas de ajuste y del orden de 15-30 rasgos, **el sobreajuste es el riesgo
dominante**, no la falta de capacidad. El diseño tiene que estar sesgado a no aprender nada
antes que a aprender ruido.

### 4.1 Modelo preferido: lineal con coeficientes no negativos

Empezar por lo mínimo que puede ganar, que es también lo que se embebe en el notebook sin
ninguna dependencia:

- Z-estandarizar cada columna **dentro de cada consulta** (igual que la fusión Z de
  MS-AGG), lo que elimina la escala entre canales.
- Ajustar un modelo **puntual** (positivo = el candidato es la verdad) o **por pares**
  (verdad contra cada rival de la misma lista), con **coeficientes restringidos a ser
  no negativos** y penalización L2.
- La no negatividad es el regularizador clave: le quita al modelo la libertad de **invertir**
  un canal, que es exactamente la forma en que un ajuste de 178 consultas se rompe. Un canal
  inútil recibe coeficiente 0 y desaparece; ninguno puede volverse perjudicial por
  casualidad.
- Es, literalmente, «aprender los pesos de la Z-RRF en vez de ponerlos a mano». Es la
  versión más defendible y la más fácil de auditar: el resultado son ~20 números.

### 4.2 Si y sólo si el lineal gana, probar LambdaMART

Con `lightgbm`, `objective='lambdarank'`, y:

- `lambdarank_truncation_level=25`, que coincide con MRR@25;
- `num_leaves` 4-8, `max_depth` 3, `min_data_in_leaf` >= 30;
- `learning_rate` 0,02-0,05 con parada temprana **en la mitad de validación**;
- `feature_fraction` 0,6, `bagging_fraction` 0,7 con `bagging_freq=1`;
- `lambda_l2` entre 10 y 50;
- **`monotone_constraints = +1` en toda columna que sea «más es mejor»**, y 0 en las de
  contexto. Igual que la no negatividad del lineal: el modelo puede decidir *cuánto* pesa un
  canal y *cuándo*, pero no puede decidir que un canal bueno es malo.
- Semilla fija, `deterministic=True`, `num_threads=1`. Repetir con 5 semillas y quedarse con
  la **mediana** del resultado, no con la mejor.

### 4.3 Lo que está prohibido en el ajuste

- Elegir rasgos, hiperparámetros o modelo mirando la mitad de **validación** más de una vez.
  La selección se hace **dentro** de la mitad de ajuste, con validación cruzada por grupos
  de esqueleto. La mitad de validación se lee **una sola vez**, al final, y ese número es el
  que cuenta.
- Mirar Myco antes de haber cerrado el modelo.
- Cualquier ajuste sobre np250 o ésteres de liquen.

---

## 5. Proteger al líder de alta confianza

El stack ya tiene esta idea y conviene heredarla en vez de inventar otra: `cell_12` usa
guardas `library_max >= 0.87 / 0.90`, y `cell_14` usa `MASS_LIB_TAU = 0.90` para decidir si
se permite tocar el puesto 1.

Diseño pedido, en dos capas:

1. **Guarda por biblioteca.** Si `lib_max` del candidato del puesto 1 supera un umbral
   `tau`, **el reordenador no toca el puesto 1**: se aplica sólo a los puestos 2-25. Elegir
   `tau` **dentro de la mitad de ajuste** (barrer 0,85 / 0,87 / 0,90 / 0,92 por validación
   cruzada de esqueletos), nunca en la de validación.
2. **Guarda por margen.** Si el margen del líder en la fusión original sobre el segundo
   supera un percentil fijado en la mitad de ajuste, tampoco se toca el puesto 1.

Y una tercera, de seguridad, que no cuesta nada: **aplicar el reordenador sólo dentro de los
25 que ya están**, como permutación. Así la **cobertura no puede empeorar**: ninguna verdad
que hoy esté en la lista puede salirse de ella. Eso convierte el riesgo del experimento en
«puede perder puestos», nunca en «puede perder la verdad».

Reportar también el arma sin guardas, para saber cuánto aporta cada capa.

---

## 6. Qué comparar, y contra qué

Tres órdenes sobre **exactamente la misma matriz, las mismas consultas y la misma métrica**:

1. **B actual** = base sin STRAT, el orden que hoy ocuparía el hueco de B.
2. **Fusiones fijas** de MS-AGG sobre la matriz: Z-score, RRF y Borda. Sirven de control:
   si la aprendida no le gana ni a RRF sobre las mismas columnas, el problema son las
   columnas y no los pesos.
3. **La aprendida**, con guardas.

Esta comparación de igual a igual es lo que nunca hemos tenido: el 46,98 % contra 35,94 %
del artículo no vale como promesa porque su línea base no está fusionada. Aquí sí vale.

Métricas, todas con **bootstrap agrupado por molécula** e IC95:

- MRR@25, Top-1, Top-3, Recall@25.
- Reparto del movimiento: listas cambiadas, primeros puestos ganados, primeros puestos
  perdidos, y **verdades que salen de los 25** (debe ser 0 por construcción, verificarlo).
- Desglose por panel: Rypar, CIeaD, y **Myco aparte**.
- Desglose por listas ciegas contra cubiertas, porque ahí se cruza con COV.

---

## 7. Criterio de éxito

B sólo se cambia si **las cuatro** se cumplen en la mitad de validación, leída una vez:

1. **Más primeros puestos ganados que perdidos** frente a B sin STRAT, y la diferencia neta
   positiva.
2. **ΔMRR con IC95 que no cruza el cero.**
3. **Cobertura intacta:** 0 verdades que salgan de los 25.
4. **Decorrelación suficiente con A:** reportar **cuántos primeros puestos de B difieren de
   los de A**. Es el punto de tener dos envíos: si B coincide con A en casi todos los
   primeros puestos, no es una segunda apuesta, es la misma con ruido, y entonces no vale
   aunque gane por poco. Dar el número y el porcentaje; que la decisión sea de Arturo con
   el número delante.

Y un informe aparte, obligatorio y sin criterio que cumplir: **el resultado en Myco**,
porque es el único panel en el instrumento del test. Si Myco va en contra, decirlo aunque
los cuatro criterios pasen.

Si falla cualquiera: escribir `RESULTS.txt` con los números, dejar B como «sin STRAT», y
archivar. Un descarte con número es un entregable válido.

---

## 8. Cómo llevarlo al notebook de Kaggle sin entrenar allí

**Nada se entrena en Kaggle.** Los pesos se ajustan en la PC y van fijos.

### Si el modelo final es lineal (preferido)

1. Volcar un `fusion_weights.json` con: `feature_names` en orden, el coeficiente de cada
   uno, el intercepto, la convención de ausentes, los umbrales `tau` de las guardas, la
   semilla y el sha256 de la matriz y de la partición.
2. **Embeber ese JSON como literal en la celda del notebook.** Son ~20 números: no hace
   falta dataset nuevo, ni dependencia nueva, ni `pip install`. Es la razón principal para
   preferir el lineal.
3. En el notebook: calcular las mismas columnas, Z-estandarizar **dentro de cada consulta**
   igual que en el ajuste, aplicar `NaN` donde falte el canal, puntuar, y **permutar sólo
   los puestos 2-25** cuando la guarda lo permita.

### Si el modelo final es LambdaMART

1. `booster.save_model('model.txt')`, y subirlo dentro del dataset privado existente junto
   con la rueda `lightgbm-4.7.0-py3-none-*.whl` (es universal, instala offline).
2. En el notebook, `pip install --no-index --find-links <ruta del dataset> lightgbm`, con
   `enable_internet: false` intacto.
3. Aceptar que esto añade una dependencia en la ruta crítica del envío a dos días del
   cierre. **Si el lineal pasa los criterios, usar el lineal**, aunque LambdaMART puntúe algo
   mejor. El riesgo de un `pip install` que falla en el envío final es peor que unos
   milipuntos.

### Aserciones de tiempo de ejecución, en los dos casos

Copiar la idea de MS-AGG («los modelos seleccionan y reordenan por nombre en la
predicción»):

```python
assert list(feat_names_runtime) == WEIGHTS['feature_names']   # mismo orden exacto
assert np.isfinite(X[~np.isnan(X)]).all()                     # nada de infinitos
assert n_out == n_in and set(keys_out) == set(keys_in)         # es una permutación
```

Si cualquiera falla, **el notebook debe caer al orden de A** y registrarlo, no improvisar.
Un envío que se degrada en silencio es peor que uno que no mejora.

### Metadata del notebook, sin cambios

`is_private: true`, `enable_internet: false`,
`competition_sources: ["enveda-CASMI26-molecule-id-mass-spectra"]`.

---

## 9. Presupuesto, carpeta y contratos

- **CPU, un hilo, GPU oculta.** El ajuste de un lineal sobre ~178 consultas son segundos;
  LambdaMART con 5 semillas, minutos. La exportación de la matriz es lo único que puede
  tardar, y depende de si la réplica ya tiene los puntajes.
- Carpeta nueva, sin tocar nada existente: `experiments/learned_fusion_b/`, con
  `PROTOCOL.txt` escrito **antes** de ejecutar (pregunta, datos, métrica, criterio,
  presupuesto), `export_matrix.py`, `fit.py`, `evaluate.py`, `check_contracts.py`,
  `results/`, `RESULTS.txt`.
- `check_contracts.py` debe verificar, como mínimo: `offsets` monótono y sin grupos vacíos;
  `query_ids` únicos; `candidate_keys` no vacíos; ninguna consulta de la mitad de ajuste
  compartiendo esqueleto con una de validación; cero `molecule_id` de np250 o de ésteres de
  liquen en el universo; `reference_keys` presentes en todas las consultas etiquetadas; y
  que el InChIKey14 se calcula con tautómero canonicalizado y estéreo quitado.
- **No borrar ni sobrescribir** resultados anteriores. Los intentos fallidos se conservan.
- Si algo bloquea, escribirlo en `RESULTS.txt` y parar; **sin reintentos automáticos**.

---

## 10. Orden de trabajo

1. Averiguar si `exp100/out/` ya trae puntajes por candidato. Si no, instrumentar la réplica
   para volcarlos (sin tocar el pipeline).
2. **De paso y como entregable propio:** anotar qué hace hoy la Z-RRF con un puntaje de
   simulador ausente, ¿`NaN` sin contribución, o 0? Es un dato gratis y toca a COV.
3. Exportar la matriz NPZ con el esquema de la sección 2. Correr `check_contracts.py`.
4. Construir la partición por esqueleto y congelar `split_manifest.json`.
5. Ajustar el lineal no negativo dentro de la mitad de ajuste, con validación cruzada por
   grupos. Elegir ahí los umbrales de las guardas.
6. Leer la mitad de validación **una vez**. Comparar contra B sin STRAT y contra Z/RRF/Borda.
7. Reportar Myco aparte.
8. Escribir `RESULTS.txt` con los cuatro criterios resueltos, el número de primeros puestos
   distintos de A, y los desgloses por panel y por listas ciegas.
9. Sólo si pasa, preparar `fusion_weights.json` y la celda del notebook, y **pedir
   autorización a Arturo** antes de cualquier `kernel-push` o `submit`.

---

## 11. Lo que este encargo no promete

No promete ganancia. La evidencia externa es sobre una línea base sin fusionar y la nuestra
ya está fusionada a mano, así que el salto puede ser pequeño o nulo. Con ~178 consultas de
ajuste, el resultado más probable es «IC95 que cruza el cero», y eso es un desenlace
aceptable y publicable internamente. El techo absoluto de cualquier reordenador sobre los 25
ya presentes son **+0,215** sobre el panel, y la fracción realista es mucho menor. Un
resultado negativo aquí **cierra** la última línea abierta de reordenamiento con un número,
que es exactamente lo que hace falta para decidir el final con evidencia y no con esperanza.
