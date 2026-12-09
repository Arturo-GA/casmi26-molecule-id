# 9 de diciembre de 2026: tablero, Exp19 solo cola y FRNet

## A) Tablero público (descargado a las 15:28 UTC)

Fuente: [leaderboard_20261209T1528Z.csv](leaderboard_20261209T1528Z.csv)

- Equipos: 7.205.
- Con exactamente 0,531: 1.207. Por encima de 0,531: 276.
- Puntaje en cada rango: 1 → 0,578 · 10 → 0,558 · 25 → 0,546 · 50 → 0,541 · 100 → 0,536 · 200 → 0,533 · 356 → 0,531 · 713 → 0,531.
- Nosotros: 0,531, rango oficial 1.176. Entre los empatados, Kaggle ordena por fecha. El mejor rango posible con 0,531 es 277.
- Top 3: Shehab Alshehabi 0,578, pjmathematician 0,575, Terry and democat 0,575.

Notebooks públicos ordenados por puntaje, páginas 1 y 2: [p1](kernels_score_p1.csv) · [p2](kernels_score_p2.csv).

- La CLI no muestra el puntaje de cada notebook.
- Por los títulos, ninguno de los 100 primeros declara más de 0,531. Encabezan las variantes "0.531 Neural Rank-1 Swap": mizeroluckygall six-model-fusion, ozertuu, sanpier y otras. Les siguen las familias de 0,527, 0,526 y 0,524.

## B) Exp19 solo cola (`jarturo/casmi26-0531-exp19-tail-only`)

Carpeta: `exp19/tail_only/`.

- Parte de `kernel_head_tail_v2` (sha 1ba09f…, el mismo de su recibo).
- Hay dos cambios. El `runtime.py` embebido recibe el flag `--no-head`, con el que `promote()` ignora las propuestas de cabeza. La celda pasa `--tail --no-head`.
- Mantiene las mismas fuentes de datos, imagen y GPU T4, en privado y sin internet.
- [build_tail_only.py](../exp19/tail_only/build_tail_only.py) · [recibo](../exp19/tail_only/build_receipt.json)

Verificación local con las listas 0,531 de los tres paneles: [verify_panel.json](../exp19/tail_only/verify_panel.json).

- La repetición con cabeza reproduce byte a byte la salida de paridad de v2.
- Solo cola cambia 11 de 43 listas en rypar, 36 de 200 en ciead y 9 de 51 en myco.
- Nunca cambia el primer puesto. Solo cambian los puestos 24 y 25.
- Todas las listas tienen 25 o menos, sin duplicados ni vacíos.

Estado: construido y verificado. **No se subió ni se envió.** Falta la confirmación de Arturo.

## C) FRNet protegido (exp53)

Se usaría el notebook `exp53/competition_candidate/kernel` tal cual.

- Su `kernel-metadata.json` declara `id` = `jarturo/casmi26-exp53-frnet-native`, pero Kaggle lo publicó como `jarturo/casmi26-0-531-native-frnet-head`. Para relanzarlo como versión 2 de ese slug hay que alinear el id.
- Según su RESULTADOS, la fase de puntuación termina a los 535 minutos. No dura unos 50.
- El 8-dic se canceló en cola por indicación de Arturo.

Estado: **no se relanzó.** Falta la confirmación de Arturo.

## Envíos

Hoy (UTC) van 0 de 5. Ningún envío nuevo.
