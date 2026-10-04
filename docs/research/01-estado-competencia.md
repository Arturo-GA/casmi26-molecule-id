# 01 · Estado de la competencia al 4-oct-2026

`docs/RESEARCH.md` y `docs/STRATEGY.md` describen la competencia al 17/18-sep. Desde
entonces cambiaron el leaderboard, la receta pública y varias reglas. Esto es lo nuevo.

Fuentes: leaderboard y foro de Kaggle leídos el 4-oct-2026; notebooks públicos de
wangpenghua (v29) y Dmitrii Gluzdov. Los números son de sus autores, no mediciones
nuestras.

## 1. Leaderboard

2 463 equipos. El LB público usa **~33 % del test** (≈130 moléculas); el resultado
final sale del otro 67 %.

| Puesto | Score público | Qué marca |
|---|---|---|
| 1 | 0.471 | |
| 2 | 0.466 | |
| 3–5 | 0.441 – 0.435 | |
| 14 | 0.426 | corte de oro (top 10 + 0.2 %) |
| 50 | 0.418 | |
| 123 | 0.416 | corte de plata (top 5 %) |
| 246 | 0.411 | corte de bronce (top 10 %) |
| 400 | 0.406 | |
| 1 627 | 0.230 | nosotros (exp_000) |

Entre el puesto 20 (0.423) y el 400 (0.406) hay 0.017, que es lo mismo que el error
estándar de la diferencia entre dos envíos en un LB de ~130 moléculas (≈0.016, hilo
[743254]). Cientos de equipos son forks del mismo notebook: **el orden entre ellos es
ruido y la tabla privada los va a barajar**.

## 2. La receta pública de 0.415

Notebook `wangpenghua/casmi26-v29-fusion-pop-glmh`. Cada paso fue medido en el LB por
su autor:

| Paso | LB público |
|---|---|
| pipeline v4g de Ahmed Berat Özer (FPNet + pool 711k + ranker LightGBM) | 0.366 |
| + prior de popularidad en la lista solo-PubChem | 0.370 |
| + reordenar la lista principal por popularidad | 0.380 |
| base v4i + GLACIER + búsqueda más profunda en PubChem | 0.384 |
| GLACIER solo en espectros `[M+H]+` | 0.390 |
| base v4n + segundo motor + fusión por rangos recíprocos | 0.413 |
| todo junto (v29) | 0.415 |

Piezas, en el orden en que se ejecutan:

- **Motor 1** (Ahmed Berat Özer, v4n): transformer espectro→huella (FPNet, lee hasta
  16 espectros de la molécula a la vez), pool train + COCONUT (~711k), generador de
  clase 3 que modifica análogos espectrales, 160 features y 4 LightGBM.
- **Canal solo-PubChem** (~105 M de estructuras fuera del pool): se puntúa con
  `z(f·z) + 0.25·(log(1+nº sustancias PubChem) + log(1+nº artículos PubMed))`. Los 200
  más documentados de la ventana de masa entran siempre a la lista corta.
- **Reordenar la lista principal** (top 60) con `z(ranker) + 0.15·pop`. Solo
  estructuras del pool; las generadas conservan su puesto.
- **Simuladores de espectro** (ICEBERG y GLACIER, pesos entrenados con MassSpecGym):
  predicen el espectro de cada candidato y reordenan **dentro de cada grupo de la
  misma fórmula** con `z(score) + 1.0·z(ICEBERG) + 1.0·z(GLACIER)`.
- **Mezcla con PubChem con compuerta**: solo si no hay match fuerte en librería
  (`lib_max < 0.9`). Si el mejor PubChem supera por mucho al pool entra en los puestos
  2, 4, 6, 8, 10; si no, en 4, 8, 12, 16, 20.
- **Motor 2** (linaje prvsiyan: propagación de análogos + MetFrag-lite + dos GBDT) y
  **fusión por rangos recíprocos**: `1/(3 + r_principal) + 0.6/(3 + r_motor2)`.

Lo que **no** ayudó, medido en el LB por el mismo autor:

| Cambio | Efecto |
|---|---|
| apagar ICEBERG en la lista principal | −0.013 |
| duplicar el peso de ICEBERG | −0.002 |
| añadir otro modelo de huellas (fpnet_full1) | −0.002 |
| generador de clase 3 mucho más amplio | −0.024 |
| un "router" aprendido que pone primero a los candidatos de PubChem | −0.069 |

Advertencias sobre esa receta:

- Dmitrii Gluzdov copió la configuración v29 con arrays de popularidad reconstruidos
  por él y obtuvo **0.393**, no 0.415; sus variantes de una sola perilla caen todas
  entre 0.395 y 0.410. La receta no es reproducible al milésimo y el LB no distingue
  esas variantes.
- Los datasets de Ahmed Berat Özer están publicados como "Other (non-commercial)".
  Para premios no sirven sin aclaración del host; si afecta medallas no está
  respondido (hilos [745072], [745615]).

## 3. Lo que otros midieron y nos ahorra envíos

| Hallazgo | Número | Quién |
|---|---|---|
| El error dominante es de **isómeros**: el ganador equivocado tiene la misma fórmula que la verdad | ~98 % de las veces | [743254] |
| Separar perfectamente los candidatos de la misma fórmula cerraría casi todo el hueco de clase 2 | MRR 0.7315 → 0.9869 (95.1 % del gap); el resto, recall incluido, vale 0.013 | [742055], alex chilton |
| En una ventana de masa casi todos comparten fórmula | ~66 de ~83 candidatos | [742055] |
| El bloqueador no es un análogo cercano de la verdad | Tanimoto mediano 0.48–0.49; 69 % tiene otro esqueleto de Murcko | [742055] |
| Ranking vs recall en clase 2 simulada | 17 : 1 en MRR disponible (+0.274 vs +0.016) | [742055], DancingLumberjack |
| El ancho de ventana casi no importa en timsTOF | 99 % de los precursores dentro de ~5 ppm; 8.5 vs 10 ppm no cambia los conteos | [743254] |
| Bases curadas extra no añaden cobertura | ChEBI, LIPID MAPS, NPAtlas: 0 respuestas nuevas; LOTUS: 97.5 % ya contenido | [743254], [742055] |
| Flags de pertenencia a bases curadas | suben en holdout público, bajan en LB | [743254] |
| PubChem entero como pool | +0.002 / +0.001 (ruido) para un equipo; catastrófico sin un ranker de isómeros para otros | [742088], [743254] |
| Simular "moléculas nuevas" borrando la verdad del pool | sobreestima el alcance ~3× | [743254] |
| Candidatos generados | no han pagado en LB, ni insertados solo en moléculas predichas como nuevas | [743254], [742055] |
| Semilla del ranker GBDT | ±0.006–0.007 de MRR | [742088], [743254] |
| Ganancias offline por debajo de ~0.03 | invisibles en el LB público | [743254] |
| Ajustar hiperparámetros en el mismo panel donde se mide | infla el efecto 2.8× (+0.065 → +0.023 fuera de muestra) | [743254], NeckBeard |
| Techo del top-25 de la receta de 4 canales | la respuesta está en el top-25 en ~40 % de las moléculas | [742088] |
| DreaMS para separar la verdad de su bloqueador | acierta 20 de 42 pares (peor que el azar) | [742055] |
| Ajustar FPNet con timsTOF (enveda-180) | sube la métrica offline y baja el LB (0.337 → 0.328) | [742055] |
| `enveda-np-examples` como validación | no ordena configuraciones como el LB; sus 250 estructuras están también en otras librerías | [741597], v29 |

Composición del test (estimada sondeando el LB, no oficial): ~16 % clase 1, ~45 %
clase 2, ~39 % clase 3 ([741597]). Lo único oficial: **la clase 3 no está ni en
PubChem ni en COCONUT** ([742274]).

## 4. Lo que dijo el host sobre datos externos

| Recurso | Veredicto | Hilo |
|---|---|---|
| **NIST** (datos o cualquier modelo entrenado con NIST) | **prohibido: descalifica** | [744470], [742193] |
| METLIN y librerías de fabricantes (Thermo, Bruker, SCIEX) | evitar | [742193] |
| CFM-ID 4 (sus modelos se entrenaron con METLIN) | permitido | [743774] |
| Espectros simulados con CFM-ID sobre estructuras de COCONUT | permitido | [741912] |
| MassSpecGym y modelos entrenados con él bajo licencia permisiva | permitido | [742991] |
| GLACIER e ICEBERG con pesos de MassSpecGym | permitido | [744338] |
| Modelos entrenados con `train.parquet` | permitido | [742265] |
| Estructuras de PubChem para recuperación | permitido | [741857] |
| Release de Enveda-180 en Zenodo | permitido | [743569] |
| Dependencias LGPL en tiempo de ejecución | permitido | [741912] |
| Atlas de espectros ICEBERG sobre PubChem (modelo entrenado con NIST'23) | sin respuesta | [745134] |
| DreaMS | sin respuesta | [745604] |
| Versiones nuevas de GNPS / MassBank / MoNA | sin respuesta | [745228] |
| Recursos no comerciales: ¿afectan medallas o solo premios? | sin respuesta | [745615] |

El detalle por modelo está en [09-modelos-y-licencias.md](09-modelos-y-licencias.md).

## 5. Alertas

- **Fuga por `molecule_id`** ([745715]). Un notebook público (0.417) fija en el primer
  puesto las 400 parejas `molecule_id → SMILES` del test visible; su versión anterior
  daba 0.402. Solo funciona si el re-run reutiliza esos ids. Varios equipos pidieron
  al host remapearlos. No construir nada sobre esto: puede desaparecer en la
  evaluación final, y los ~0.015 que da son la diferencia entre el puesto 20 y el 400.
- **Desfase de un electrón en modo positivo** ([743395]). El código de calibración de
  Enveda-180 usa la masa del átomo neutro de Na en vez de la de Na⁺ para los clusters
  de formiato sódico; los fragmentos en `[M+H]+` salen ~0.49 mDa más altos que en
  `[M−H]−`. El host está revisando qué espectros del test pasaron por esa versión.
  Irrelevante con tolerancia de 0.01 Da; importa para asignar fórmulas a fragmentos.
- **Relleno con SMILES inválidos** ([742088]). Un equipo rellenó filas con cadenas
  basura y el envío dio 0.000. El host dice que el scorer en producción es idéntico al
  publicado (v13), donde un SMILES no parseable solo consume un puesto ([742265]), y
  que investiga. Mientras tanto: solo candidatos reales.
- **El test visible no se parece al oculto**. Es un marcador de formato hecho con
  espectros de train: masas 246–439 Da (el oculto va de 157 a 1 159), 7 de los 10
  aductos. Cualquier artefacto precalculado con las masas del visible queda vacío en el
  re-run y el pipeline cae en silencio a su baseline ([744172]).
- **Sin movilidad iónica**: el test no trae CCS ni 1/K0, a propósito ([743368]).
- Las entradas vacías dentro de la lista se descartan antes de asignar rangos
  (`A;;B` deja a B en el puesto 2) ([742274]).
- Las P100 ya no se aceptan; solo T4 ([742265]).

## 6. Qué cambia respecto a STRATEGY.md

- "Paridad" ya no es 0.29: el corte de bronce está en 0.411 y la receta pública da
  0.39–0.415 según quién la corra.
- El diagnóstico de STRATEGY.md ("hay que mover el recall") no coincide con lo que
  midieron tres equipos independientes: dentro de lo alcanzable, casi todo el hueco es
  de **ordenar isómeros**, y las dos palancas que sí movieron el LB son simuladores de
  espectro (≈ +0.013) y prior de popularidad (≈ +0.014).
- La Capa 2 (generar derivados) ya la probaron varios sin ganancia, y un generador
  amplio resta 0.024. Sigue siendo la única vía a la clase 3, pero solo con inserción
  protegida (ver [07-ranking-priors-fusion.md](07-ranking-priors-fusion.md)).
- El canal 4 dejó de ser una decisión pendiente: todas las recetas públicas por encima
  de ~0.30 llevan un modelo espectro→huella, y el corte de bronce está en 0.411.

[741597]: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/741597
[741857]: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/741857
[741912]: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/741912
[742055]: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/742055
[742088]: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/742088
[742193]: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/742193
[742265]: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/742265
[742274]: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/742274
[742991]: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/742991
[743254]: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/743254
[743368]: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/743368
[743395]: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/743395
[743569]: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/743569
[743774]: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/743774
[744172]: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/744172
[744338]: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/744338
[744470]: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/744470
[745072]: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745072
[745134]: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745134
[745228]: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745228
[745604]: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745604
[745615]: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745615
[745715]: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745715
