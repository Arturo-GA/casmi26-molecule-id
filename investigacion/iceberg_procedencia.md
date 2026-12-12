# Procedencia de ICEBERG y GLACIER en el pipeline 0,532: limpia, con una laguna declarada

**Veredicto: ninguna mención de NIST en ninguna parte de la cadena. Los dos checkpoints son los pesos
públicos entrenados con MassSpecGym, bajo licencia MIT.** No hay motivo para detener nada.

El contexto que lo hace relevante: ms-pred publica **dos** familias de pesos, una entrenada con NIST y
otra con MassSpecGym. El artículo de ICEBERG 2.0 se refiere a la primera. **Nosotros usamos la segunda**,
que es exactamente el caso permitido.

## 1. Qué checkpoint usa el kernel 0,532

El notebook `casmi26-0532-iter17-frnet-exp19tail` monta 27 datasets. Los dos que importan:

### `ahmedberatozer/casmi26-iceberg`

| | |
|---|---|
| Archivos de pesos | `ckpt/gen.pt` 14.561.244 B · `ckpt/inten.pt` 13.793.037 B |
| sha256 (del MANIFEST del propio dataset) | `deef0451c1870d2125653bb212c9d95c5b5d9bf80156dfa9b22fedda7db49bea` · `c49e330e049d3a8b0095026ed694fcf70045c24305354853732aaa5f89d55068` |
| Modelo declarado | «ICEBERG 2.1 (ms-pred, **MassSpecGym `msg_all` checkpoint**)» |
| Procedencia en el aviso de licencia | «ICEBERG **msg_all (MassSpecGym-trained)** weights published with ms-pred, README "open-source MassSpecGym-trained weights"», re-guardados como `{hyper_parameters, state_dict}`, tensores bit-idénticos |
| Licencia | MIT, ms-pred commit `708148c2a8eb0c32120644436fefd2fe90cd2214`, copyright 2023 Samuel Goldman |
| Menciones de NIST en el MANIFEST | **0** |

### `ahmedberatozer/casmi26-glacier`

| | |
|---|---|
| Archivo de pesos | `ckpt/glacier.pt` 60.531.887 B, 264 tensores, 15.108.154 parámetros |
| sha256 del archivo servido | `9192e4c2eeafe83317d5a2c2641e1fc4d68934488757a4faafeb66f2ab397a12` |
| sha256 declarado del origen | `5a47cecca707d3abd5a49c7dbac99d100aa2a586d5d4f848f1e8e35140d7db11` (`GLACIER_checkpoint.zip → best.ckpt`) |
| Modelo declarado | «GLACIER (ms-pred `glacier.JointModel`, **MassSpecGym checkpoint**)» |
| Licencia | MIT de ms-pred; la descarga original no trae archivo de licencia propio |
| Menciones de NIST en el MANIFEST | **0** |

Un detalle que conviene saber: **el kernel no recalcula nada**. La celda 40 lo dice — «ICEBERG, GLACIER
per molecule and SMILES; nothing is recomputed» — y lee `_ice_out` / `_gl_out`, puntuaciones ya
calculadas. Los pesos están en el dataset para quien los quiera recomputar, pero en la corrida que
produjo el 0,532 solo entran como números por molécula y SMILES.

## 2. Exp19 y Exp57

Los dos **MassSpecGym**, no `canopus_public` ni NIST:

- **Exp19** (nuestra capa de cola): `adduct_feasibility.json` registra «ICEBERG 2.1 msg_all» y referencia
  el procesado de MassSpecGym de ms-pred y la tabla de Hugging Face `roman-bushuiev/MassSpecGym`.
  `protocol.json`: «Public **msg_all** generation and intensity weights with documented tensor and
  hyperparameter parity». El `pack_release.py` describe el dataset publicado como «Offline ICEBERG spectra
  from the **public MassSpecGym weights** … No measured spectra or test-derived selections are included».
- **Exp57**: `simulate.py` — «Generate independent **MassSpecGym** ICEBERG profiles for the calibration
  structures».

Y los activos locales de `exp69` son la misma familia: el `RESULTADOS.md` lo titula «ICEBERG y GLACIER de
**MassSpecGym 1.5**», y los recibos de descarga (`ice_msg_simulation_download.json`,
`glacier_msg_simulation_download.json`) apuntan a las carpetas Dropbox que publica ms-pred, con sha256
registrado y **0 menciones de NIST**.

La única aparición de «NIST» en todo `exp69` está en código de terceros ajeno a esto: la tabla de pesos
atómicos de `molmass` (que cita el NIST de constantes físicas, no la biblioteca espectral) y plantillas de
configuración de `molnetpack` para modelos NIST que **no usamos**.

## 3. La laguna, dicha sin adornos

Lo verificado es la **declaración** del autor del dataset y su coherencia interna (hashes de todos los
archivos en el MANIFEST, commit de ms-pred, licencia MIT incluida). Lo **no** verificado: que
`ckpt/glacier.pt` provenga realmente del `best.ckpt` con sha256 `5a47cecc…`. Ese hash no aparece en
nuestros recibos locales, porque nuestra copia de `exp69` es la variante `msg_simulation` (sha256
`59c8d1d7…`), no la `msg_all` del dataset. Comprobarlo exige descargar los 88 MB de checkpoints y
rehacer la cadena de hashes contra la publicación de ms-pred. **No cambia el veredicto** — las dos
familias documentadas son de MassSpecGym — pero es la diferencia entre «declarado y coherente» y
«verificado de origen», y queda a la vista.
