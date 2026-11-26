own_layers - E5: un unico cargador en el notebook para todas nuestras capas (26-nov-2026)

Que es
  Una celda de 2.006 bytes (loader_cell_v2.py) al final del notebook fija el sha256 de manifest.json de un dataset
  privado de codigo (jarturo/casmi26-own-layers, AUN NO CREADO). El manifiesto fija el sha256 del runner y de cada
  modulo. El runner corre los modulos en el orden del manifiesto (GEN, marcado "last", siempre el ultimo), cada uno en su
  propio proceso con tope de tiempo, copia submission.csv antes de cada uno (submission_pre_own_<modulo>.csv), lo
  restaura si el modulo falla, se pasa del tope o rompe las listas, y deja own_layers_report.json. Corrida de commit
  (smoke): un fallo hace lanzar la celda. Rerun de puntuacion: silencio, submission.csv restaurado.

Archivos
  loader_cell_v2.py             plantilla de la celda (__OL_MANIFEST_SHA__, __OL_RUN__ los rellena build.py)
  runner.py                     va al dataset como own_layers_runner.py (sin limite de tamano)
  build_dataset.py              arma la carpeta del dataset desde un spec JSON; manifiesto determinista; no sube nada
  spec_casmi26-own-layers.json  spec real: GEN v1 con los parametros de FIX3 (tau 0.7, 32 muestras, 8.25 h, restpos)
  dataset/casmi26-own-layers/   carpeta lista para subir (manifest sha256 0691ee5b94ac12b0...)
  make_build_patch.py           escribe build_py_own_layers.diff (opciones --own-layers y --own-layers-run de build.py)
  build_py_own_layers.diff      parche de ../build.py; NO aplicado
  test_own_layers.py            pruebas del cargador con datasets falsos (102 comprobaciones)
  check_gen_patch.py            paridad de GEN, parche, bytes del notebook, prueba de extremo a extremo con gen.py real
  runs/                         salidas de las corridas
  loader_cell.py                version del primer intento (todo dentro de la celda: 3.427 B, pasa de 2 KB); no se usa
  PROTOCOL.txt, RESULTS.txt     protocolo (escrito antes de probar) y resultados

Contrato de un modulo
  Script Python que corre en su propio proceso, cwd = directorio de trabajo, variable de entorno OL_WORK, y globals
  IS_RERUN, NB_T0 y OL_DEADLINE (segundo epoch de su tope). Lee y reescribe submission.csv; termina con codigo 0.
  Mismas columnas, mismos ids en el mismo orden; cada lista que cambie: 1-25 entradas distintas y no vacias, con el
  mismo lider salvo que el manifiesto diga "leader": true. Si no, se restaura.

Uso (cuando Arturo lo autorice; nada de esto sube ni envia por si solo)
  .venv\Scripts\python.exe -I submissions\hr_exactmass_0495\own_layers\build_dataset.py --spec submissions\hr_exactmass_0495\own_layers\spec_casmi26-own-layers.json --out <carpeta>
  git apply submissions\hr_exactmass_0495\own_layers\build_py_own_layers.diff
  .venv\Scripts\python.exe -I submissions\hr_exactmass_0495\build.py --base ishan_0509 --hr-weight 0 --commit-mode smoke --slug <slug> --fixes mass_prior,massbank,vt_lo --own-layers <carpeta> --out <salida>
    (sin --gen: GEN viene del manifiesto; --gen con un manifiesto que trae GEN se rechaza)
  Luego, cada uno con su propio permiso: dataset-create de la carpeta, kernel-push y validar la corrida de commit.

Pruebas
  .venv\Scripts\python.exe -I submissions\hr_exactmass_0495\own_layers\test_own_layers.py --tmp <carpeta nueva> --run-dir <carpeta de corrida>
  .venv\Scripts\python.exe -I submissions\hr_exactmass_0495\own_layers\check_gen_patch.py --dataset submissions\hr_exactmass_0495\own_layers\dataset\casmi26-own-layers --patched <build.py parcheado> --diff <RUTA ABSOLUTA del .diff> --tmp <carpeta nueva> --run-dir <carpeta de corrida>
