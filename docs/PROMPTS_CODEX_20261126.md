# Encargo para Codex — 26-nov-2026

Lo pide el plan `docs/SIGUIENTES_EXPERIMENTOS_20261125.md` (E1, y de paso el chequeo del Motor 1 y la suma del checkpoint de FRIGID). Arturo autorizó el pod de Codex con tope de 5 USD («Sí, arranca», 26-nov). Copiar el bloque entero.

```text
Contexto. Competencia Kaggle Enveda CASMI 2026 (repo C:\Kaggle\CASMI 2026). Lee primero CLAUDE.md, el final de
experiments/STATUS.txt (entradas del 24 al 26 de noviembre), docs/SIGUIENTES_EXPERIMENTOS_20261125.md (seccion 2, E1) y tu
propio informe experiments/a2b_vista_fusionada_20261124/RESULTS.txt. Este encargo reutiliza tu arnes de A2(b) (arms_a.py,
prepare_data.py, evaluate.py, run.py, check_results.py, setup.sh, deadman, pod.ps1 y transport.ps1).

Por que. En A2(b), A1 (el item fusionado de cada polaridad construido solo con los espectros del aducto mayoritario y la
mediana de sus precursores) fue el mejor brazo: global +0,0077 [+0,0002; +0,0168], top1 +4/-0, pero en las 53 NP afectadas
+0,026 [-0,005; +0,062], asi que no paso. 250 moleculas no alcanzan. Este encargo mide A1 en un panel grande y sin fuga.

TAREA 1 (principal): A1 frente a A0 en moleculas de train, con la FPNet fold-safe que no las vio.
1. Modelos y folds. Dataset publico dmitriigluzdov/casmi26-fold-safe-fpnet (fpnet_fold0..4.pt; el modelo k se entreno sin
   las moleculas del fold k ni las 250 NP del panel) y la asignacion de folds del dataset publico
   dmitriigluzdov/casmi26-identity-disjoint-validation-folds (lee su README; usa la misma clave de identidad). Cada consulta se
   puntua SOLO con el modelo de su fold. Verifica la asignacion: cada molecula debe estar en el fold excluido de su modelo;
   las estructuras del panel NP (excluidas de todos) quedan fuera. Arquitectura y preprocesado: casmi26-v3-models/code, como en
   A2(b). Pesos solo en el pod.
2. Consultas. data/train.parquet, aductos de la lista de diez (la de
   research/senales_complementarias_20261124/ronda2/acquisition_and_compute/merged_view.py). Una consulta = (ingest_lib,
   inchikey14), con sus espectros en el orden del archivo y los primeros 16, como la capa virtual. Bibliotecas: enveda-180
   (timsTOF, el instrumento del test; panel PRINCIPAL), riken y una muestra de 20.000 claves de gnps (semilla 0), ambas
   secundarias. Molecula afectada = algun grupo de polaridad con item fusionado incoherente, con la definicion exacta de
   merged_view.py (|mediana de todos los precursores - mediana de los del aducto modal| > 0,5 Da). El censo da 2.188 en
   enveda-180, 2.747 en riken y 3.198 en la muestra de gnps. Conjunto completo de la tarea: todas las afectadas, mas una
   muestra de 3.000 moleculas por biblioteca con varios aductos en una polaridad pero item coherente (donde A1 tambien cambia
   algo) y 1.000 con un solo aducto por polaridad (control: A1 = A0 exacto). Fija el manifiesto de consultas ANTES de
   inferir. Convencion principal: la de train (precursores tal cual); sensibilidad: restar 0,00054858 Da a los precursores
   positivos. Aviso: riken y gnps tienen muchos precursores mal anotados (experiments/b0_e16_mass_window/RESULTS.txt: 26 % y
   7,5 % de filas a mas de 10 ppm); informa la cobertura y una lectura con solo las consultas cuya verdad esta en la ventana.
3. Candidatas: pool publico (pool_meta.parquet y huellas, como en A2(b)) dentro de +-10 ppm de la mediana de masas neutras
   de la consulta (chem.ADDUCTS); iguales para todos los brazos. Identidad por score_key(normalized_smiles). No anadas la
   verdad si falta (rank = inf, MRR 0) y da tambien la lectura condicional.
4. Brazos: A0 (actual: por polaridad, todos sus espectros entre los 16, mediana del precursor crudo, aducto modal con
   desempate por primera aparicion, z = 1,5 * 0,5 * (media singles + media fusionados)), A1 (solo el aducto modal) y A3
   (sin fusionado) como referencia. Paridad A0 con vt_core.molecule_logits en una muestra, como en A2(b).
5. Metricas: MRR@25, top1 y top3 por brazo y subconjunto (afectadas, varios aductos coherentes, control), por biblioteca
   y juntas. Bootstrap pareado por molecula, 10.000 remuestreos, semilla 20261126, para dMRR y dTop1 frente a A0.

CRITERIO (copialo al PROTOCOL.txt ANTES de inferir; no lo cambies despues). A1 pasa si, con la FPNet fold-safe, convencion
de train y panel principal enveda-180:
  (1) el limite inferior del IC95 de dMRR en las afectadas es > 0;
  (2) dTop1 puntual >= 0 en afectadas + varios aductos coherentes;
  (3) el signo de dMRR en afectadas es positivo en al menos dos de las tres bibliotecas.
En el control, A1 debe dar puestos identicos a A0 (si no, hay un error: para e informa antes de interpretar). Las
sensibilidades se informan y no rescatan una lectura principal que no pase.

TAREA 2 (secundaria, tope 2 USD dentro del total): sensibilidad del ranker del Motor 1 a la convencion del electron.
El ranker v4b usa mass_ppm y mass_ppm_rank (casmi/engine.py ~L444-445 del motor congelado en FROZEN_B64 de la base 0,509; se
entreno con las positivas de Enveda corridas +1,9 ppm, experiments/b0_e16_mass_window/RESULTS.txt). Primero la via barata:
si tienes filas de rasgos del Motor 1 en cache de tus corridas en RunPod (R10b, 0,501), recalcula esos dos rasgos con el
corrimiento de 0,00054858 Da en las consultas positivas, vuelve a puntuar con el ranker y cuenta cuantos lideres y cuantas
formulas del lider cambian. Si no hay cache util, corre el Motor 1 solo en las consultas positivas de los 250 NP, quitando de
su biblioteca las filas enveda-np-examples (si no, el lider es su propio espectro). Si el coste proyectado supera 2 USD,
para e informa la estimacion. Criterio fijado: menos del 1 % de lideres cambiados -> se cierra sin arreglo; 1 % o mas ->
informa cuales y Claude escribe un protocolo.

TAREA 3 (pequena): en el mismo pod, baja el dataset publico kvswim/frigidckpts-casmi26, calcula md5 y sha256 de DLM.ckpt
y comparalos con la suma del archivo en el registro de Zenodo 23543494 (API publica
https://zenodo.org/api/records/23543494, campo checksum). Informa coincide o no coincide, con tamanos. Ojo: la ficha del
dataset de kvswim cita OTRO registro, Zenodo 19685145 (md5 1059c193...; ver experiments/compliance_finals_20261126/
COMPLIANCE.txt): compara tambien con ese y di cual de los dos es el checkpoint oficial de FRIGID y cual coincide.

Presupuesto y RunPod. Tope TOTAL 5 USD. GPU barata como en A2(b). Credencial cifrada en
%LOCALAPPDATA%\Runpod\kaggle-gpu.key: solo PowerShell de Windows, nunca la imprimas ni la pidas. Usa copias de
tools/runpod/pod.ps1 y transport.ps1 en tu carpeta, lee tools/runpod/GASTOS.md, deadman.sh dentro del pod, -MaxHourly
explicito, trae los resultados pronto, termina el pod y verifica el cierre (404 o TERMINATED). Los datasets publicos de
Kaggle se bajan en el pod sin credenciales (https://www.kaggle.com/api/v1/datasets/download/<owner>/<slug>); las
credenciales de Kaggle no van al pod. Anota el gasto estimado en COST_LEDGER.json.

Entregables. Carpeta nueva experiments/a1_panel_grande_<fecha>/ con PROTOCOL.txt (antes de inferir, con su sha256 en el
libro de costes), scripts, manifiesto de consultas, resultados pequenos (CSV/JSON; sin pesos ni codigo de terceros; anade
un .gitignore como en A2(b)), RESULTS.txt con las tablas por brazo, biblioteca y subconjunto, la decision segun el criterio,
la Tarea 2 y la Tarea 3, el coste y la confirmacion de cierre. Una fila en docs/HISTORIAL_EXPERIMENTOS.md, DENTRO de la
tabla (sin linea en blanco antes), y una entrada al final de experiments/STATUS.txt con fecha UTC.

Reglas. No enviar nada a la competencia, no hacer kernel-push, no hacer git push ni PR. Escribe solo en tu carpeta nueva
(mas las dos lineas de registro); no toques las carpetas de Claude ni experiments/a2b_vista_fusionada_20261124 (solo
leerla). Informa los resultados tal cual, con fallos tecnicos incluidos.

Que devolver a Arturo al terminar: la tabla principal (A0, A1, A3 en enveda-180, afectadas y coherentes, con IC95), si A1
pasa el criterio, el resultado de las tareas 2 y 3, coste y cierre del pod.
```
