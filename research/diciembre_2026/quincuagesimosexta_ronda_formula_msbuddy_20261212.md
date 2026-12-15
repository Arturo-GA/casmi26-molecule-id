# Ronda 57 — El canal que nunca probamos: posterior de fórmula molecular (msbuddy 2.1)

Fecha: 2026-12-12. Autor: hilo de investigación. Todo lo que sigue separa **dato**
(verificado, con fuente) de **inferencia** (mía, por confirmar con medición).

## 1. Por qué esta línea y no otra

**Dato (nuestro, R35).** Con la fórmula verdadera dada como oráculo *a posteriori*, la
recuperación abierta sube de MRR .337024 / Top1 18.94 % a **MRR .536718 / Top1 38.49 %**.
De los 3315 casos fallidos, **2459 tienen un predecesor de otra fórmula** y solo 856
tienen exclusivamente rivales de la misma fórmula.

**Dato (nuestro, R36).** Nuestra propia cabeza de composición aportó **+0.003063** de MRR,
y frente a la permutación de metadatos su intervalo cruzaba el cero en la mitad B.
El control de distancia de masa aportó **+0.139886**; la composición, nada comparable.

**Inferencia.** El mayor desnivel medido del proyecto es la fórmula, y nuestro intento
propio de explotarlo fue el más débil de todos los componentes. Falta probar un motor de
fórmula **publicado y calibrado**, que use evidencia que el stack no usa: la consistencia
de cada fragmento del MS/MS como subfórmula del candidato.

## 2. Alerta de procedencia: BUDDY 1.x está prohibido

**Dato.** El artículo original (BUDDY, *Nature Methods* 2023, doi 10.1038/s41592-023-01850-x;
preprint biorxiv 2022.08.03.502704) dice que el modelo se entrenó con **NIST20**
("the high-resolution NIST20 database contains 1,026,717 MS/MS spectra for 27,613 unique
compounds"; tras curación 25,456 químicos en positivo y 11,583 en negativo). Los
*benchmarks* son MassBank, GNPS, Fiehn HILIC y VF-NPL; las 700 identificaciones de los
datos MassIVE también vienen de emparejar contra NIST20.

**Consecuencia directa.** Cualquier `msbuddy` ≤ 1.4.x, y el paquete opcional
`ml_compatibility_v1.3.0.joblib` (169.8 MB), quedan **prohibidos** por la regla del
proyecto. No instalarlos, no descargarlos.

## 3. Dato nuevo: msbuddy 2.x reemplazó los pesos por otros de bibliotecas públicas

Del `changelog.md` del repositorio (verbatim, fechas del propio archivo):

- **2.0.0 (2026-11-26)**: "the unified `msbuddy 2.0` four-stage CPU engine
  (`format_version=5`) with the **public-library default model bundle**
  (`ml_v2.0.0.joblib`, 21.4 MB, SHA-256 verified)".
- **2.0.1 (2026-11-26)**: "Rebuild the optional MS1-only, precursor mass-only,
  multiply-charged, and `use_spectral=False` compatibility bundle **from public
  libraries only** (`ml_compatibility_v2.0.1.joblib`, 3.23 MB), **replacing the 169.8 MB
  `ml_compatibility_v1.3.0.joblib`**".
- **2.1.0 (2026-11-29)**: "**public-only** `format_version=6` model bundle
  (`ml_v2.1.0.joblib`, 27.31 MB; 50.4 MB total default download, SHA-256 verified)";
  "Upgrade Stage 0–4 models (**public training data only**)".
- **2.1.2 (2026-12-06)**: mantenimiento, bases y modelo `v2.1.0` sin cambio, resultados
  "bit-for-bit identical" a 2.1.0/2.1.1.

**Límite del dato.** El changelog dice "public libraries only" pero **no nombra** las
bibliotecas. Es una declaración del autor, no una auditoría. Lo que sí es verificable
desde el propio código: `msbuddy/load.py` fija el **sha256** de los cuatro artefactos y
las URLs de descarga (GitHub Releases). Por tanto se puede anotar exactamente qué pesos
se usaron, igual que hicimos con ICEBERG/GLACIER en V54.

**Inferencia / regla que propongo.** Adoptar msbuddy solo en versión **≥ 2.1.0**, con el
bundle `ml_v2.1.0.joblib`, registrando su sha256 en el recibo; y declarar explícitamente
que la ruta de compatibilidad (`use_spectral=False`, MS1-only) no se usa, para no activar
por accidente un bundle antiguo.

## 4. Viabilidad técnica (verificada hoy en PyPI)

- `msbuddy` **2.1.2**, licencia **Apache 2.0**, rueda **`py3-none-any`**, `requires_python
  >=3.8`, **solo CPU** ("Runs on CPU only (no GPU required)").
- Dependencias con rueda **cp313 manylinux** (lo que exige Kaggle): `numba` 0.68.1,
  `llvmlite` 0.50.0, `onnxruntime` 1.32.0 (`>=1.19.2` para py≥3.9). `lightgbm` 4.7.0 es
  `py3-none` universal. `chemparse` y `gdown` son puro Python.
  → **A diferencia de ICEBERG 2.1/GLACIER (bloqueados por DGL cp312), esta línea sí es
  instalable en el notebook de Kaggle.**
- **Offline posible**: `MsbuddyConfig(data_dir=...)` y `msbuddy --download-data`; los
  cuatro archivos (~50 MB) se bajan una vez y se empaquetan como dataset privado.
- Preset de instrumento: `ms_instr="tof"` acepta el alias **`timstof`** y usa **10 ppm MS1 /
  20 ppm MS2** — la misma ventana que ya usamos.
- **Advertencia del propio changelog (1.4.1)**: "The frozen model uses its former QTOF
  indicator for all TOF inputs; **timsTOF predictions can change and the original
  validation does not cover this change**". Nuestro test es un único Bruker timsTOF.

## 5. Las cifras publicadas NO son transferibles

**Dato.** Las cifras conocidas (Top-1 **93.0 %** para m/z < 400 y **63.8 %** para m/z ≥ 400;
+30.1 % de media sobre SIRIUS, hasta +68.7 % en VF-NPL; AUC 0.985 de la probabilidad
calibrada en MassBank) pertenecen a la versión **entrenada con NIST20**.

**Inferencia.** No hay publicación que mida el bundle público 2.1.0. Por eso esta línea no
se puede adoptar por reputación: hay que medirla en nuestro panel. Y el 63.8 % sobre
400 Da importa: la mediana de nuestro test es 348 Da pero el rango llega a 1159 Da.

## 6. Propuesta F57 (enviada al hilo de experimentos)

Cabeza de **prior de fórmula**, nunca filtro:

1. Por consulta: `Msbuddy(MsbuddyConfig(ms_instr="tof", data_dir=<dataset local>))`,
   aducto tomado del metadato (no "auto", para no introducir una decisión nueva),
   `ms2` con los picos tal cual, sin MS1 (no lo tenemos).
2. Tomar la **probabilidad posterior calibrada por fórmula** y mapearla a cada candidato
   del pool por su fórmula.
3. Fusionar con la convención ya auditada de Iter17: z-estandarizar `log p` dentro de la
   lista sobre los valores finitos; el candidato cuya fórmula no aparece en el *shortlist*
   recibe la **media de la columna** (neutro), no el mínimo. Una sola λ.
4. λ elegida en una mitad estratificada y leída una vez en la otra. Sin filtrar el pool.
5. Criterio: ΔMRR con IC95 por encima de 0 en la mitad no usada para λ, en los **357
   limpios** (p294 + p63), no en los 607 contaminados por np250.

**Diagnóstico barato que vale aunque el punto 1 falle**: `assign_subformula` y
`mass_to_formula` son **combinatorios** (enumeración química, sin pesos entrenados). Si la
procedencia del bundle no convence, queda la variante libre de NIST: intensidad explicada
por subfórmulas de la fórmula del candidato, con pesos aprendidos por nosotros en nuestro
propio panel.

## 7. Lo que esta línea no es

No es un generador: no añade moléculas al pool, así que no toca las 85 listas donde la
verdad está fuera. Actúa sobre los otros bloques, exactamente donde R35 midió que 2459 de
3315 fallos tienen un predecesor de **otra** fórmula. Y como todos los isómeros comparten
fórmula, **no discrimina isómeros**: no es la respuesta al bloque de rango 2.

## Fuentes

- msbuddy README y changelog, repositorio `Philipbear/msbuddy` (rama main, leídos hoy).
- `msbuddy/load.py` (sha256 y URLs de los artefactos), `msbuddy/main_cmd.py` (`--data-dir`,
  `--download-data`).
- PyPI `msbuddy` 2.1.2, `numba` 0.68.1, `llvmlite` 0.50.0, `onnxruntime` 1.32.0,
  `lightgbm` 4.7.0.
- Documentación de configuración: https://msbuddy.readthedocs.io/en/latest/config.html
- BUDDY, *Nature Methods* 2023, doi 10.1038/s41592-023-01850-x; preprint
  https://www.biorxiv.org/content/10.1101/2022.08.03.502704v1.full
