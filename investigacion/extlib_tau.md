# ExtLib: control NIST y por qué el barrido de TAU no es medible

**Dos conclusiones. La de reglas es buena: estamos limpios. La de TAU es que el experimento no se puede
interpretar, y por una razón que lo cierra del todo: en las 357 limpias no hay ni una verdad alcanzable.**

## 1. Control NIST: el filtro existe y muerde

El código sellado (celda 18, `_apex_extlib_overlay`) filtra la fuente A así:

```python
if globals().get('EXTLIB_NIST_CLEAN', True) and 'source_library' in meta_df.columns:
    _nist = meta_df['source_library'].astype(str).str.contains('NIST', case=False, na=False)
    print(f'[apex-extlib] compliance (rule 750330): excluded_rows={int(_nist.sum())} ...')
    meta_df = meta_df[~_nist].copy()
```

El riesgo real de esa forma de escribirlo es que **la guarda se cortocircuita si falta la columna**: sin
`source_library`, pasarían todas las filas. Comprobado contra los datos en disco:

| Fuente | Archivo | Filas | `source_library` | Filas marcadas NIST |
|---|---|---:|---|---:|
| A, GNPS rebuild | `ext_meta.parquet` | 198.581 | **presente** | **117, descartadas** |
| B, MassBank harmonizado | `spectra.parquet` | 139.744 | **ausente** | — |

Las 117 son exactamente las GNPS-NIST14-MATCHES, y el filtro las quita. **De esas 117, solo 4 tocan
alguna verdad del panel, y las 4 son de NP250: ninguna de las 357 limpias.**

En la fuente B la columna no existe, así que ahí la guarda no actúa. **No es un agujero:** B trae su
propia procedencia y la revisé entera — `source` tiene **un único valor, «MassBank»**, y
`source_institution` tiene 60 valores (Eawag, BAFG, RIKEN, LCSB…) con **0 filas que mencionen NIST**.

**Veredicto de reglas: cumplimos.** Nada derivado de NIST entra en el overlay por ninguna de las dos vías.

## 2. El barrido de TAU 0,80 → 0,70 no es medible, y además no puede ganar nada

Antes de interpretar precisión alguna hice el control de fuga que pedía el plan: ¿están los espectros y
las identidades del panel dentro de esas bibliotecas? La respuesta parte el panel en dos:

| Verdades presentes en la biblioteca | 607 | **limpias 357** | p294 | p63 | np250 |
|---|---:|---:|---:|---:|---:|
| A tras el filtro NIST | 72 | **0** | 0 | 0 | 72 (28,8 %) |
| B, MassBank harmonizado | 215 | **0** | 0 | 0 | 215 (86,0 %) |
| **A + B, lo que el overlay puede emparejar** | **216** | **0** | **0** | **0** | **216 (86,4 %)** |

**Cero de 357.** Ninguna verdad del subconjunto limpio está en la biblioteca externa, ni en p294 ni en
p63. Las 216 presentes son todas de NP250 — el cohorte que ya sabemos memorizado desde `train`.

De ahí salen las dos conclusiones, y la segunda es la que decide:

1. **No hay fuga que infle la precisión en lo limpio**, porque no hay nada que emparejar.
2. **Bajar TAU no puede ganar ni una cabeza en las 357.** El overlay solo puede ascender candidatas que
   estén en la biblioteca, y ninguna verdad limpia lo está. Con TAU más bajo, en lo limpio, el efecto
   posible es **cero o negativo**: disparos extra que solo pueden desplazar cabezas que ya eran
   correctas. Y lo que midiéramos en las 607 sería np250 emparejándose consigo mismo, que es justo el
   cohorte que no predice nada del público.

No es que el experimento salga mal: es que **su ganancia máxima en lo limpio es 0 por construcción**, y
eso se sabe sin gastar ni GPU ni envío. No preparo B3.

## Lo que esto deja en claro para el cierre

El overlay externo es, en el panel, **una máquina que solo toca NP250**. Eso explica que las ganancias de
panel de esta familia no se trasladen al público, y encaja con los dos precedentes ya pagados: el prior
de popularidad dio **0,528** y sin STRAT dio **0,529**, frente a **0,532**.
