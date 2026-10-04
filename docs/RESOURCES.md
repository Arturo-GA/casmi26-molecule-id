# Recursos externos y elegibilidad (corte: 4-oct-2026)

Qué datos, modelos y herramientas existen, dónde están y si se pueden usar en una solución
que aspire a premio. "Permitido" significa que el anfitrión lo dijo en el foro (hilo entre
paréntesis, ver `FORUM.md` §5). No es asesoría legal, y el propio anfitrión lo aclara.

Criterio del anfitrión: datos públicos y gratuitos; para pesos de modelos, que la licencia
de los datos de entrenamiento permita redistribuir derivados. La solución ganadora se
licencia con una licencia de código abierto que no limite el uso comercial; no hace falta
relicenciar datos o modelos de terceros con licencia incompatible, pero el anfitrión
advierte que una solución basada en recursos no licenciables comercialmente no puede
ganar. Los equipos que no optan a premio no tienen que revelar su solución.

## Estructuras (candidatos)

| Recurso | Tamaño | Licencia | Estado |
|---|---|---|---|
| COCONUT 2.0 (<https://coconut.naturalproducts.net/download>) | 695k estructuras (462k tras filtrar a 100–1 300 Da, sin cargas) | CC BY / CC0 | permitido (743234) |
| PubChem | > 100 M | mixta por registro | permitido como candidatos (741857) |
| PubChemLite | +386k sobre COCONUT | CC0 | sin pregunta específica; cae bajo PubChem |
| ChEBI + LIPID MAPS | +63k sobre COCONUT ∪ train | los espejos en Kaggle figuran como no comerciales | riesgo para premio (745615, sin respuesta) |
| LOTUS (vía ISDB) | ~300k productos naturales | ver ISDB | usado por ISDB |
| 67M tipo producto natural (<https://pmc.ncbi.nlm.nih.gov/articles/PMC10199072/>) | 67 M generadas | CC BY 4.0 | no preguntado; generado a partir de COCONUT |

## Espectros

| Recurso | Qué es | Licencia | Estado |
|---|---|---|---|
| `train.parquet` | 2.5 M espectros, 276k estructuras | CC BY-NC 4.0 (competencia) | base; los modelos entrenados con él son válidos (742265) |
| Enveda-180, Zenodo 21346580 | timsTOF, 184k moléculas, con CCS | CC BY 4.0 | permitido (743569); trae 816 estructuras que no están en train (745148, sin respuesta) |
| MassSpecGym (<https://arxiv.org/abs/2410.23326>) | 231k espectros, 29k moléculas, solo positivo | MIT declarada | permitido (742991) |
| MSnLib (<https://zenodo.org/records/21105617>) | Orbitrap, 30k compuestos, MSn | CC BY 4.0 | ya está en train como `pluskal_ms2` |
| Spectraverse (<https://doi.org/10.5281/zenodo.17870921>) | 489k espectros curados | abierta | ya está en train |
| ISDB (<https://zenodo.org/records/14887271>) | espectros de CFM-ID 4 para ~300k productos naturales, + y − | CC BY 4.0 según el foro | CFM-ID 4 y sus espectros simulados están permitidos (743774, 741912) |
| GeMS / DreaMS Atlas | millones de espectros sin etiqueta | ver el repo de DreaMS | para preentrenamiento auto-supervisado; el anfitrión lo sugiere en la página de datos |
| Releases nuevas de GNPS, MassBank, MoNA | espectros que no están en train | por registro | sin respuesta (745228) |
| NIST, METLIN, librerías de fabricantes | | comercial | **prohibido** (744470, 742193) |
| Atlas de ICEBERG sobre PubChem (iceberg-ms.mit.edu) | espectros predichos de 91 M de estructuras por un modelo entrenado con NIST'23 | sin licencia declarada | sin respuesta (745134); no usar |

## Modelos y pesos

| Modelo | Pesos | Entrenado con | Estado |
|---|---|---|---|
| ICEBERG 2.1 (<https://github.com/coleygroup/ms-pred>, código MIT) | `msg_all`, `msg_simulation` (Dropbox desde el README) | MassSpecGym | permitido (742991); los pesos de NIST del mismo repo, no |
| GLACIER (mismo repo) | checkpoint de MassSpecGym | MassSpecGym | permitido (744338); según los notebooks públicos solo sirve para `[M+H]+` |
| MARASON, SCARF (mismo repo) | el README no anuncia pesos de MassSpecGym | sin confirmar | revisar caso por caso |
| FIORA-OS (<https://github.com/BAMeScience/fiora>, MIT) | en el repo | MSnLib | no preguntado; datos abiertos. La versión por defecto usa NIST'17: no |
| CFM-ID 4 | modelos incluidos (LGPL) | METLIN | permitido explícitamente (743774) |
| MIST `mist_msg.pt` (<https://zenodo.org/records/19685145>, código Apache 2.0) | con FRIGID | MassSpecGym | permitido por 742991 |
| MIST `mist_canopus.pt` | con FRIGID | NPLIB1/CANOPUS | un hilo señala que NPLIB1 tiene parte derivada de NIST (742275); evitar |
| FRIGID base | `frigid_base.ckpt` | hasta 230 M de estructuras sin etiqueta | no preguntado; sin datos espectrales restringidos |
| DreaMS (<https://github.com/pluskal-lab/DreaMS>, MIT; pesos CC BY 4.0) | Zenodo | GeMS + afinado con MoNA; evaluado en NIST20 | sin respuesta (745604) |
| FLARE, MVP, JESTR | repos de los autores | MassSpecGym | caen bajo 742991 si la licencia es permisiva; verificar |
| FPNet públicos (`casmi26-fp-models-v2`, `fpnet_full1`) | datasets de Kaggle | `train.parquet` | permitido (742265); `fpnet_full1` vio todo train |
| GrAFF-MS (Enveda) | repo | NIST-20 | no |

Avisos:

- MassSpecGym es positivo y casi solo `[M+H]+`/`[M+Na]+`. Un modelo entrenado solo ahí
  no cubre modo negativo ni los demás aductos del test.
- Varios datasets públicos de Kaggle que usan los notebooks de arriba están marcados con
  licencia no comercial. Para optar a premio, reconstruir esos recursos desde la fuente.
- El MIST que acompaña a DiffMS tenía un bug de máscara en inferencia por lotes
  (`PAPERS.md` §0). Si se usa un MIST, comprobar la versión.

## Herramientas

| Herramienta | Para qué | Nota |
|---|---|---|
| RDKit 2026.03.3 | clave de la métrica | es la versión del scorer; los modelos directos públicos corren con otra (2025.03.6) en un subproceso |
| matchms | limpieza y similitud | recomendado en la página de datos |
| ms_entropy | similitud de entropía | ya reimplementada en numba en este repo |
| SIRIUS / CSI:FingerID | fórmula y huella | no verificado para esta competencia: es un servicio en línea con licencia académica, incompatible con una corrida sin internet |
| MAGMa | anotación de fragmentos | la usan ICEBERG, GLACIER, MIST y ModiFinder para generar etiquetas |
| spectral_denoising (<https://github.com/FanzhouKong/spectral_denoising>) | limpieza por fórmula | optimizado para Orbitrap |

## Cómputo: cifras de referencia

| Operación | Cifra | Fuente |
|---|---|---|
| Nuestro pipeline v1 completo en CPU | 47.7 min; 6.9 s por molécula | `experiments/exp_000` |
| Fragmentación in silico (1–2 enlaces) | ~14 ms por candidato | prvsiyan |
| FPNet: entrenamiento | ~2 h en T4 | prvsiyan |
| ICEBERG en T4 | 40.6 predicciones por segundo | log del notebook v44 |
| ICEBERG 2.0 / GLACIER en GPU de laboratorio | 10.8 ms / 1.3 ms por espectro | paper de GLACIER |
| ICEBERG: entrenamiento completo | 6.2 + 9.2 + 7.9 h de GPU (NIST'20) | paper de ICEBERG |
| Canal de PubChem en dos pasadas | ~7.4 s por molécula en T4 | log del notebook v44 |
| Pipeline público completo (0.405–0.417) | 2 h 15 min en T4 ×2 | Kaggle |
| FRIGID base / con refinamiento | 6.6 s / 86 s por espectro | paper (GPU de laboratorio) |
| DiffMS | 131–160 s por espectro | papers de FRIGID y MS-BART |
| CFM-ID 4 | 3.4 s por espectro en CPU | paper de FIORA |
| FIORA | 0.03 s por espectro en GPU | paper |
| Límite de la competencia | 9 h, sin internet; P100 retirada | reglas, hilo 742265 |
| GPU gratis de Kaggle | 30 h por semana | hilo 742082 |

Entrenar fuera de Kaggle y traer los pesos está permitido (741876).
