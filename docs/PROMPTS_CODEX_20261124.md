# Prompt para Codex — 24 de noviembre de 2026

Un encargo, independiente de lo que hace Claude en paralelo (réplica fuera de línea del arreglo de MassBank, en
`experiments/extlib_massbank_20261124/`). Se puede pasar tal cual.

---

## Prompt — A2(b): A/B de la vista fusionada de FPNet en los ejemplos NP (RunPod, tope 2 USD)

```text
Contexto. Competencia Kaggle Enveda CASMI 2026 (repo C:\Kaggle\CASMI 2026). Lee primero CLAUDE.md,
experiments/STATUS.txt (entradas del 24 de noviembre), docs/HOJA_DE_RUTA_SENALES_20261124.md (seccion 0, punto A2(b))
y experiments/a2_diez_aductos_20261124/RESULTS.txt (auditoria A2(a), terminada y verificada). La mejor base publica es
ishankarnick/casmi26-lb-0-509-47-7m-virtual-natural-products (0,509); su notebook esta en local en
research/external/public_bases_20261124/ishankarnick_casmi26-lb-0-509-47-7m-virtual-natural-products/ (ignorado por
git). Incrusta en base64 la tuberia 0.465 (celda "Pinned sources", FROZEN_B64) y el codigo de la capa virtual (celda
final, _VT_FILES); hay que decodificarlos para leerlos (son celdas de un .ipynb dentro de cadenas base64).

El defecto que se mide. Varias etapas de la base arman, por polaridad, un "item fusionado" para FPNet: picos de todos
los espectros de esa polaridad, precursor = mediana del precursor CRUDO y aducto = el mas frecuente (empate: primera
aparicion), con los primeros 16 espectros. Lo hacen la capa virtual (vt_core.molecule_logits), el canal PubChem
(CORE.molecule_logits), el motor 1 (casmi/engine.py, linea 356 parcheada) y el respaldo de UNIQ. Ese item pesa la mitad
del vector de logits: z = 1,5 * 0,5 * (media de items por espectro + media de items fusionados). Cuando una polaridad
mezcla aductos (por ejemplo [M+H]+ y [M+Na]+), el par (precursor, aducto) no corresponde a ningun ion real y los picos
del aducto mas pesado por encima de precursor + 2 Da se cortan. Pasa en 52 de los 250 ejemplos NP del organizador
(21 %) frente a 1,3 % de enveda-180, y el test oculto se parece a los ejemplos NP. El motor 2
(pv_fp.molecule_logits, embebido en ENG_FILES de la celda del motor 2 de la tuberia 0.465) es peor: arma UN solo item
con TODOS los espectros de ambas polaridades (mediana de todos los precursores, aducto de la primera fila, energia 25,
modo = media de las polaridades, picos de ambas polaridades juntos) y ese item pesa la mitad de sus logits: es
inconsistente en 111 de 250 y todas las 130 moleculas de polaridad mixta reciben un modo fraccionario. El efecto en el
orden no se puede saber sin cargar los pesos: eso es lo que mide este encargo. Los pesos de terceros se cargan solo en
un pod, nunca en esta PC.

Objetivo. Medir, solo con FPNet y con candidatos fijos, si otra construccion del item fusionado ordena mejor la
respuesta verdadera en los ejemplos NP, sobre todo en las moleculas afectadas.

Datos.
1. Consultas: data/train.parquet, ingest_lib == 'enveda-np-examples' (250 moleculas, 1.184 espectros). Extraelas en
   local a un parquet pequeno (inchikey14, normalized_smiles, adduct, ionization_mode, precursor_mz,
   collision_energy_ev, instrument_type, ms2_mzs, ms2_normalized_intensities, en el orden del archivo) y subelo al pod.
   Convencion principal "oculta": restar 0,00054858 Da al precursor_mz de los espectros positivos (el organizador aplica
   la correccion del electron solo al test oculto); repite con la convencion de train como sensibilidad.
2. Modelos sin fuga: dataset publico dmitriigluzdov/casmi26-fold-safe-fpnet (fpnet_fold0.pt ... fpnet_fold4.pt,
   entrenados SIN los 250 NP del panel; ver su README, MODEL_INPUTS.json y eval_ckpt.py, que tambien estan en
   research/external/fold_safe_fpnet_meta/). Arquitectura y preprocesado: casmi26-v3-models/code (casmi/fpnet.py,
   spectra.py, chem.py), la misma que usa la base (copias locales en research/b416/external/). Lectura principal: los
   cinco modelos promediados. Sensibilidad: el banco exacto de la base (fpnet_*.pt de casmi26-v3-models + fpnet_fold0),
   avisando que los modelos v3 vieron los ejemplos NP.
3. Candidatos: estructuras del pool publico (pool_meta.parquet con sus huellas, de los datasets que usa la base:
   dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets o ahmedberatozer/casmi26-v2-pool) dentro de +-10 ppm de la
   masa objetivo de la molecula = mediana de las masas neutras por espectro con la tabla chem.ADDUCTS (la auditoria
   mostro que esa ventana nunca excluye la respuesta). Si el panel de dmitriigluzdov/casmi26-natural-product-panel-benchmark
   ya trae esa misma definicion de candidatos (mediana 95 por molecula), puedes usarlo. Comprueba que la respuesta este
   en cada conjunto e informa la cobertura.
4. Motor 2: sus modelos (carpeta casmi26-fp-models-v2 dentro de dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets;
   los archivos con 'merged' en el nombre son los fusionados) y pv_fp.py decodificado del notebook. Probablemente
   entrenados con todo train: informa con ese aviso.

Brazos (puntuacion f.z de cada candidato, como en vt_core; para ordenar solo importa el orden).
- A0 actual: item fusionado por polaridad tal como lo arma la base (ver arriba).
- A1 solo el aducto mayoritario: el item fusionado de cada polaridad usa solo los espectros del aducto mas frecuente, con
  la mediana de sus precursores.
- A2 un item por aducto: un item fusionado por (polaridad, aducto), promediados.
- A3 sin item fusionado: z = 1,5 * media de los items por espectro.
- A4 estilo entrenamiento: revisa train_fpnet.py y train_fivefold.py del dataset fold-safe para ver como se armaron los
  items fusionados al entrenar ("hasta ocho espectros de una polaridad"). Si coincide con A0 o A1, dilo y no lo dupliques.
- Motor 2, con sus modelos: E0 actual (pv_fp.molecule_logits tal cual), E1 un item fusionado por polaridad (aducto
  mayoritario, modo +1/-1, sin mezclar picos de polaridades) y E2 sin item fusionado (solo los modelos single). Ordena
  por la salida de huella como lo hagan sus rasgos base; si no es directo, usa f.z con sus bits.

Metricas. Por brazo: MRR@25 del puesto de la respuesta entre los candidatos, top-1 y top-3, en las 250 moleculas y en
los subconjuntos afectados. Las listas estan en
experiments/a2_diez_aductos_20261124/runs/20261124T221306Z_oculto_np/molecules.csv (filas conv == 'hidden'): columna
MERGED_inconsistent (52-53 moleculas) para los brazos A, E2_MERGED_inconsistent (111) para los E, y polarity == 'mixed'
(130). Bootstrap pareado por molecula (10.000 remuestreos, semilla fija) para la diferencia de MRR y de top-1 frente al
brazo actual. Lectura secundaria: moleculas submuestreadas a la distribucion de espectros por molecula de data/test.parquet.

Criterio (fijalo en PROTOCOL.txt ANTES de correr). Un brazo pasa si la diferencia de MRR frente al actual tiene IC95 > 0
en las moleculas afectadas y la de top-1 es >= 0 en las 250, con los modelos fold-safe. Si pasan varios, informalos
todos; la eleccion la hacen Arturo y Claude.

Presupuesto y RunPod. Tope 2 USD. Basta un pod de CPU o la GPU mas barata (250 moleculas). Credencial cifrada en
%LOCALAPPDATA%\Runpod\kaggle-gpu.key: cargala solo con PowerShell de Windows, nunca la imprimas ni la pidas en el chat.
Usa tools/runpod/pod.ps1 y transport.ps1 y lee tools/runpod/GASTOS.md antes (deadman.sh dentro del pod, -MaxHourly,
terminar y verificar el cierre, traer los resultados pronto). Los datasets publicos de Kaggle se bajan en el pod sin
credenciales (https://www.kaggle.com/api/v1/datasets/download/<owner>/<slug>); las credenciales de Kaggle no van al pod.
Anota el gasto en tu libro.

Entregables. Carpeta nueva experiments/a2b_vista_fusionada_<fecha>/ con PROTOCOL.txt (antes de ejecutar), los scripts,
resultados pequenos (JSON/CSV, sin pesos ni codigo de terceros), RESULTS.txt con la tabla por brazo y subconjunto, el
coste del pod y la confirmacion de cierre. Una linea en docs/HISTORIAL_EXPERIMENTOS.md y una entrada al final de
experiments/STATUS.txt (fecha UTC).

Reglas. No enviar nada a la competencia, no hacer kernel-push, no hacer push ni PR sin que Arturo lo pida. Escribe solo
en tu carpeta nueva; no toques experiments/a2_diez_aductos_20261124/ ni experiments/extlib_massbank_20261124/ (solo
leerlas) ni otras carpetas de Claude. Informa los resultados tal cual, con fallos tecnicos incluidos.

Que devolver a Arturo al terminar: la tabla por brazo (MRR, top-1, top-3 e IC95 de las diferencias) en las 250 y en los
subconjuntos; que brazo pasa el criterio, si alguno; coste y cierre del pod. Si un brazo pasa, Claude arma el gancho
(fijado por sha256) para la base de 0,509 y el envio emparejado.
```
