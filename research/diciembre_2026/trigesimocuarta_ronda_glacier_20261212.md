# Ronda 34 — GLACIER tampoco entra en Kaggle, y otros filtros silenciosos de ICEBERG

Fecha: 2026-12-12. Lectura de código del repo oficial por `raw.githubusercontent.com`. Los
archivos comprimidos de otros repos están cerrados para esta sesión, así que fui fichero a
fichero. No instalé ni ejecuté nada de ese repo.

## 1. La última esperanza de la ronda 31, cerrada

La ronda 31 cerró ICEBERG 2.1 en Kaggle porque `dgl` no publica rueda más allá de cp312 y
Kaggle es cp313. Quedaba una esperanza: **GLACIER es de una sola etapa**, sin grafo de
fragmentación, así que podría no necesitar `dgl` y volvería a abrir la vía.

No es así. En `src/ms_pred/glacier/predict_smis_joint.py` hay un comentario del propio autor que
lo dice:

> *ms_pred.GLACIER.joint_model / dataset pull in the heavy stack (pytorch_lightning, dgl,
> LinSATNet, pygmtools). They are imported lazily … so the spawn-based worker pool … does not
> pay that ~30s/worker import cost.*

Y comprobado en los dos ficheros:

| Fichero | Importa |
|---|---|
| `glacier/joint_model.py` | `pytorch_lightning`, `pygmtools`, `dgl.nn`, `torch_scatter`, `LinSATNet`, `dgl` |
| `glacier/dataset.py` | `dgl` |

**Conclusión: GLACIER arrastra `dgl`, `torch_scatter`, `pygmtools` y `LinSATNet`.** La ruta de
"pesos nuevos dentro del notebook de Kaggle" queda cerrada para las dos arquitecturas, no solo
para ICEBERG. Es un dato, no una suposición, y cierra del todo mi propuesta de la ronda 29.

Lo que queda vivo son las tres cosas de cobertura: los dos nombres de aducto (ronda 33), el
presupuesto de tiempo y la correspondencia del mapa de aductos negativos.

## 2. Filtros silenciosos que descartan candidatas

Leyendo `chem_utils.py` aparecen cuatro predicados que el pipeline de ICEBERG usa para rechazar
una estructura antes de simularla:

| Predicado | Rechaza |
|---|---|
| `is_charged` | carga neta distinta de cero |
| `has_separate_components` | **sales**, es decir cualquier SMILES con un punto |
| `has_isotopes` | isótopos marcados |
| `has_unsupported_elems` | elementos fuera de su lista |

Dos observaciones:

- **La lista de elementos no es el problema.** Admite C, N, P, O, S, Si, I, H, Cl, F, Br, B, Se,
  Fe, Co, As, Na, K y más. Nuestros elementos raros (P, B, Si, Se, I) están todos dentro.
  `MAX_ATOM_CT = 160` átomos, muy por encima de los ~80 que implica el máximo de 1 159 Da del
  test.
- **Las sales sí importan, por asimetría con el scorer.** El scorer oficial **no desala**, así
  que una candidata con un punto sigue valiendo como respuesta; pero el simulador la descarta.
  La auditoría de la ronda 20 encontró 0 sales en nuestras 1 075 candidatas, así que hoy no nos
  afecta. Si alguna vez se amplía el pool desde un catálogo externo, esa asimetría crea
  candidatas que nunca reciben voto del simulador.

## 3. Energía de colisión: confirma la puerta G0 de la ronda 26

`collision_energy_to_float` hace, para una cadena, `float(colli_eng.split()[0])`. Es decir toma
el primer número y nada más. Una rampa escrita como rango no se promedia: o se parte o se queda
con el extremo inferior. Y `get_collision_energy` devuelve la cadena `'nan'` cuando no encuentra
nada.

Esto refuerza lo que pedí en la ronda 26: antes de confiar en cualquier cosa que dependa de la
energía, hay que mirar qué forma tiene `collision_energy_ev` en el `test.parquet`. Nuestro propio
`cell_05.py` la promedia con `np.nanmean` sobre un array, lo que sugiere que al menos a veces
**no es un escalar**. Si el canal de simuladores le pasa al modelo el valor crudo y el modelo
espera un escalar en eV, hay un tercer sitio donde se pueden estar perdiendo consultas en
silencio.

## 4. Resumen de lo que queda abierto, todo sin cómputo ni cupo

1. **Alias de los dos aductos** `[M-2H2O+H]+` y `[M+CH2O2-H]-` (ronda 33). Dos líneas.
2. **Correspondencia del mapa de índices de aducto** con la versión de los pesos (ronda 33).
   Lectura de código.
3. **Presupuesto de tiempo del canal de simuladores**: cuántas de las 400 se caen por ahí.
4. **Forma de `collision_energy_ev`** y qué se le pasa al modelo.

Las cuatro son verificaciones, no ideas. Después de las rondas 24 a 32, en las que todo lo que
propuse de mecanismo nuevo se cerró con medición, creo que esto es lo honesto que queda a dos
días del cierre: buscar dónde el mecanismo que ya funciona no se está aplicando.

## 5. Lo que no sé

- No sé si `dgl` se puede evitar parcheando los imports; el modelo usa `dgl.nn` dentro de la
  arquitectura, así que lo dudo mucho, pero no lo he probado.
- No sé qué versión de ICEBERG usa el stack ni cómo resolvió sus dependencias dentro de Kaggle.
  Todo lo de esta ronda describe el repo oficial de hoy, no necesariamente lo que corre en
  nuestro notebook.
- No he visto el código del canal de simuladores del stack, así que las cuatro cosas abiertas son
  hipótesis a verificar, no defectos confirmados.

Fuentes (todas leídas directamente):
- [`glacier/predict_smis_joint.py`](https://raw.githubusercontent.com/samgoldman97/ms-pred/main/src/ms_pred/glacier/predict_smis_joint.py)
- [`glacier/joint_model.py`](https://raw.githubusercontent.com/samgoldman97/ms-pred/main/src/ms_pred/glacier/joint_model.py)
- [`common/chem_utils.py`](https://raw.githubusercontent.com/samgoldman97/ms-pred/main/src/ms_pred/common/chem_utils.py)
