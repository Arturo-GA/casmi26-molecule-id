# Descarga reproducible del atlas público PubChem de ICEBERG

El programa solicita solo fórmula elemental y `[M-H]-` o `[M+H]+` al endpoint público `/download_mgf` de MIT. La respuesta contiene predicciones ICEBERG 2.1 para estructuras PubChem. La ruta WebDAV de lectura devuelve `401` sin cuenta aun bajo `/public`, por lo que el artefacto usa HTTP público anónimo por defecto. El permiso de Kaggle para estas predicciones requiere incluir el código de recuperación. [Guía técnica de Coley Group](https://raw.githubusercontent.com/coleygroup/msms-structure-elucidation.skills/main/docs/technical-guide.md) · [Atlas](https://iceberg-ms.mit.edu/) · [Confirmación de Marie Killian](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745134#3556263)

```powershell
python -B exp61/atlas/fetch_atlas.py --formula C6H6O2 --workers 2 --wire-mib 28 --budget-mib 56
python -B exp61/atlas/fetch_atlas.py --requests exp61/cohort.json --workers 2 --wire-mib 64 --budget-mib 800
python -B exp61/atlas/verify.py
```

`--requests` admite una lista de filas con `panel`, `formula`, `sign` o `adduct`, y un objeto con las filas agrupadas por panel. Los paneles se intercalan por ronda antes de deduplicar pares fórmula/aducto. La caché se verifica por hash y solo las ventanas completas se reutilizan. Se registran explícitamente el exceso de presupuesto, error HTTP, no cobertura y autenticación requerida. Los reintentos están acotados a errores transitorios.

En `cache/`, `FORMULA_neg.mgf` o `FORMULA_pos.mgf` conserva la respuesta MGF literal del servidor. Para un transporte comprimido la extensión correspondiente es `.mgf.gz` o `.zip`. Los archivos `FORMULA_{pos|neg}.rows.jsonl.gz` contienen todos los bloques en orden, con `row`, `formula`, `adduct`, `collision_energy_ev`, `smiles`, `cid`, `inchikey`, `inchi`, `precursor_mz`, listas `mz`, `intensity`, `fragment_ids` y cabeceras originales. Se mantienen las energías observadas y los m/z repetidos. El CID se conserva como texto si viene informado y queda `null` si no está en la fuente. La lectura comprueba que los bloques se cierran y corresponden a la fórmula y aducto pedidos. Cada `.receipt.json` incluye estado, URL, errores, tamaños, cuentas y hashes de los artefactos. El lote deja `batch.json` con el resumen de transferencia.

## Smoke de C6H6O2

| Aducto | Bloques | SMILES distintos | Picos | Bytes de respuesta | Filas con CID informado |
|---|---:|---:|---:|---:|---:|
| `[M-H]-` | 6.760 | 338 | 380.274 | 8.925.525 | 0 |
| `[M+H]+` | 6.760 | 338 | 405.381 | 9.407.053 | 0 |

Cada aducto tiene 20 energías distintas en la serie devuelta entre 1 y 22 eV. El atlas omite 5 y 15 eV en este smoke. Se respetan las energías devueltas; su combinación para un espectro experimental corresponde al ranker. [Recibo negativo](cache/C6H6O2_neg.receipt.json) · [Recibo positivo](cache/C6H6O2_pos.receipt.json) · [Verificación](verification.json)

## Cohorte ciega

El lote de 64 MiB por objeto completó 24 de 30 pares fórmula/aducto, que cubren 26 de las 32 consultas. Se verificaron los hashes de los MGF y JSONL y se contaron 160.980 bloques, 12.701.868 picos y 8.049 SMILES distintos sumados por ventana. El atlas dejó el CID vacío en todos los bloques. El volumen de datos fue 380.987.524 bytes. [Registro del lote](cache/batch.json)

| Panel | Consultas con ventana | Total |
|---|---:|---:|
| Rypar | 8 | 8 |
| CIeaD | 3 | 8 |
| Myco | 7 | 8 |
| MFSA | 8 | 8 |

La extensión se congeló antes de consultar etiquetas. En `extension/` se pidieron exclusivamente los seis pares cuyo tamaño declarado superaba los 64 MiB. Los tamaños declarados suman 1.310.366.036 bytes. Para leer una ventana, buscar primero un recibo completo en `cache/` y después en `extension/`. [Manifiesto congelado](extension/requests.json)

```powershell
python -B exp61/atlas/fetch_atlas.py --requests exp61/atlas/extension/requests.json --output exp61/atlas/extension --workers 2 --wire-mib 600 --expanded-mib 600 --budget-mib 1350
```

Los seis pares se completaron con el volumen anunciado. La extensión reúne 639.200 bloques, 51.573.839 picos y 31.960 SMILES distintos sumados por ventana. La mayor ventana, `C13H21NO2_pos`, contiene 282.620 bloques de 14.131 estructuras. Los 60 hashes de MGF y JSONL de ambos lotes coinciden con sus recibos. La cobertura final es de 30 pares y 32 consultas, ocho por panel. [Recibo de la extensión](extension/batch.json) · [Verificación de la cohorte](cohort_verification.json)

## Confirmación Exp62

La lista sellada de Exp62 contiene 47 pares fórmula/aducto nuevos. Las ventanas previamente completas se leen de las cachés de Exp61. Los nuevos archivos quedan en `confirmation/`, con el mismo esquema de recibos y picos.

```powershell
python -B exp61/atlas/fetch_atlas.py --requests exp62/requests.json --output exp61/atlas/confirmation --workers 2 --wire-mib 600 --expanded-mib 600 --budget-mib 3072
python -B exp61/atlas/confirmation/verify_windows.py
```

Se descargaron los 47 pares nuevos y se verificaron los 94 hashes de sus MGF y JSONL. Con cinco ventanas de Exp61 reutilizadas, las 52 consultas tienen cobertura. Se transfirieron 1.674.768.003 bytes. Los archivos contienen 755.480 bloques, 61.570.709 picos y 37.774 SMILES distintos sumados por ventana. El CID quedó vacío en todos los bloques. [Recibo de descarga](confirmation/batch.json) · [Verificación de cobertura](confirmation/verification.json)
