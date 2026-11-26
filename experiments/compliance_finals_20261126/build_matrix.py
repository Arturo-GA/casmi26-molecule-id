"""E4 (cumplimiento de los candidatos a final): genera matriz.csv a partir de la instantanea de solo lectura de la API
(results/api_snapshot.json, tomada por query_sources.py el 26-nov 01:59 UTC) y de la evaluacion escrita a mano abajo.

Uso (desde la raiz del repo):
    .venv\\Scripts\\python.exe -I -X utf8 experiments\\compliance_finals_20261126\\build_matrix.py
    ... build_matrix.py --snapshot OTRA.json --out matriz_OTRA.csv     (p. ej. con una instantanea nueva del 11-dic)

No consulta la red ni descarga nada. Los campos de version, fecha, licencia de Kaggle, numero de archivos y tamano salen
de la instantanea; el resto (uso, receta, NIST, anfitrion, estado, accion) es la evaluacion de este encargo, con su
evidencia. Si la instantanea nueva cambia la version de una fuente montada, el script lo marca en la columna `alerta`.
Criterio de estado: PROTOCOL.txt.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
META = ROOT / 'submissions' / 'hr_exactmass_0495' / 'kernel_v_0509_gen_fix3' / 'kernel-metadata.json'

# Version y fecha vistas el 26-nov 01:59 UTC para las fuentes montadas (referencia para detectar cambios).
VERSION_26NOV = {
    'samartalwar/casmi-2026-spectral-library-massbankharmonized': 1, 'sanpier/casmi-spectrum-model-v1': 1,
    'taeyangg4/casmi26-extlib-gnps-full': 1, 'dmitriigluzdov/casmi26-fold-safe-fpnet': 5,
    'taeyangg4/casmi26-fr3to25-clean': 1, 'dmitriigluzdov/casmi26-natural-product-knowledge-table': 10,
    'dmitriigluzdov/casmi26-natural-product-panel-benchmark': 10, 'dmitriigluzdov/casmi26-pubchem-popularity-prior': 13,
    'dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets': 9, 'bgunshui/casmi26-scorer-v2-model': 1,
    'ishankarnick/casmi-scorer-x1full': 1, 'ishankarnick/casmi26-vt0': 1, 'ishankarnick/casmi26-vtlp': 2,
    'sanpier/catalogue-experiment-saner': 1, 'metric/rdkit-2026-3-3-wheel': 1, 'jarturo/casmi26-mist-ft': 1,
    'kvswim/frigidckpts-casmi26': 1, 'jarturo/casmi26-gen-insert': 2,
}

VERSIONADO_OK = 'si: el envio 58860995 (25-nov, FIX3) paso el control de Kaggle con esta fuente montada'

D = {  # declaraciones del anfitrion, abreviadas (D/ = discusion de la competencia)
    'nist': 'NIST prohibido; quien lo use o entrene con el queda descalificado (D/744470, 29-sep; D/750330, 17-oct)',
    'gnps14': 'GNPS-NIST14-MATCHES permitido para biblioteca y entrenamiento (D/745832, 9-oct; D/749217 Q3, 14-oct)',
    'nc': 'datos abiertos no comerciales (CC BY-NC) permitidos desde el 17-oct; lo no abierto o propietario sigue prohibido (D/750330)',
    'libs': 'GNPS, MassBank y MoNA se pueden usar tal como se distribuyen (D/749217 Q4)',
    'receta': 'pesos de terceros: hay que poder dar el codigo de entrenamiento original y acceso a los datos (D/750252, 19-oct); un derivado sin receta publicada ni registro de entrenamiento no se admite (D/749217, 16-oct); basta un "reasonable delta" (D/756893, D/753900, D/760397 segun kaggle_intel)',
    'prebuilt': 'datasets pre-construidos validos si son gratuitos, abiertos y no entrenados ni construidos con datos propietarios (D/753900, respuesta del 30-oct citada en el hilo)',
    'msg': 'MassSpecGym y modelos entrenados con el permitidos; ICEBERG/GLACIER de MassSpecGym permitidos aunque la energia se imputara con NIST20 (COMPETITION.md; D/761105; D/749217 16-oct)',
    'frigid': 'checkpoints oficiales de FRIGID permitidos, con codigo y datos de entrenamiento (D/746430, 13-oct); espejos de terceros validos si cumplen licencia y se puede dar la receta (D/746430, 16-oct)',
    'fr': 'los pesos FR de taeyangg4 sirven tal cual porque traen su script (D/746430, ~23-nov, segun kaggle_intel)',
    'pubchem': 'estructuras de PubChem y COCONUT, conteos PMID/Patent/SID de PubChem, LOTUS y NPAtlas permitidos (COMPETITION.md; D/744470 segun kaggle_intel)',
    'dreams': 'solo DreaMS ssl_model.ckpt aprobado expresamente (D/749217 16-oct; D/760397)',
}

# ---------------------------------------------------------------------------------------------------------------
# Evaluacion por fuente. Campos: id, fuente, ref (para la instantanea), tipo, rol, contenido, pesos, lee, receta,
# datos, licencia, nist, anfitrion, estado, pendiente, accion, prioridad, evidencia, upstream (refs de la instantanea).
# ---------------------------------------------------------------------------------------------------------------
ROWS = [
    dict(id='01', ref='samartalwar/casmi-2026-spectral-library-massbankharmonized', tipo='dataset', rol='montado en FIX3',
         contenido='139.744 espectros de MassBank armonizados + huellas Morgan/MACCS (datos)', pesos='no',
         lee='si: biblioteca externa; el arreglo "massbank" de FIX3 actua sobre ella',
         receta='no aplica (datos); licencia por registro en la columna license; registros CC-ND excluidos',
         datos='MassBank-data (GitHub), 61 instituciones', licencia='CC BY-NC-SA 4.0 (compilacion); por registro CC0/BY/BY-SA/BY-NC/BY-NC-SA',
         nist='bajo: MassBank no contiene la biblioteca NIST; la ficha no la menciona', anfitrion=D['libs'] + '; ' + D['nc'],
         estado='ok', pendiente='', accion='ninguna; mantener la atribucion a MassBank en la ficha del final', prioridad=3,
         evidencia='api_snapshot (ficha y archivos); celdas 04/45 de la base'),
    dict(id='02', ref='sanpier/casmi-spectrum-model-v1', tipo='dataset', rol='montado en FIX3',
         contenido='kit de Saner: 3 checkpoints .pt + train.py, prepare.py, model.py, features.py, config, historiales, manifiesto de particion',
         pesos='si', lee='si: puntuador neuronal publico del pipeline; v80 y x1full se entrenaron con este mismo kit',
         receta='si: train.py + prepare.py + config + spectrum_split_manifest; la ficha avisa de que no garantiza reproduccion exacta',
         datos='train.parquet de la competencia (creditos de la base)', licencia='Apache 2.0 (ficha)',
         nist='ninguno declarado', anfitrion=D['receta'], estado='ok', pendiente='', accion='ninguna', prioridad=3,
         evidencia='api_snapshot (ficha: licencia Apache 2.0; 7 archivos de codigo); celdas 07/16/18 de la base'),
    dict(id='03', ref='taeyangg4/casmi26-extlib-gnps-full', tipo='dataset', rol='montado en FIX3',
         contenido='198.581 espectros de referencia (194.652 de GNPS MULTIPLEX-SYNTHESIS + 3.929 recuperados) con source_library, source_id y licencia por fila',
         pesos='no', lee='si: overlay ExtLib del puesto 1 (celda 29)',
         receta='no aplica (datos); BUILD.json y SHA256SUMS', datos='GNPS, MassBank, MoNA, MSnLib, MS2DeepScore, MassSpecGym',
         licencia='CC BY-NC-SA 4.0 (compilacion); GNPS CC0, MassBank por registro, MoNA CC BY 4.0',
         nist='117 filas de GNPS-NIST14-MATCHES (permitidas); la base 0,509 ya las quita (celda 29) y nuestro build mantiene nist_filter=true',
         anfitrion=D['gnps14'] + '; ' + D['nist'], estado='ok', pendiente='',
         accion='mantener el filtro NIST en los dos finales (BUILD.json nist_filter=true) y comprobar en el log de la corrida de prueba la linea "[apex-extlib] dropped 117 NIST-derived rows"',
         prioridad=2, evidencia='api_snapshot (ficha); celda 29 de la base; BUILD.json de kernel_v_0509_gen_fix3'),
    dict(id='04', ref='dmitriigluzdov/casmi26-fold-safe-fpnet', tipo='dataset', rol='montado en FIX3',
         contenido='5 FPNet (fpnet_fold0..4.pt) + train_fivefold.py, train_fpnet.py, make_split.py, log, historiales y auditorias de particion',
         pesos='si', lee='si: FPNet de UNIQ y de la VT (celdas 43/49; congelado)',
         receta='si: codigo de entrenamiento, particion, log y curvas; 82.855 pasos por modelo',
         datos='train.parquet sin un fold de identidad y sin las 250 NP del panel',
         licencia='Other: checkpoints bajo los terminos de datos de la competencia (NC, atribucion); scripts Apache-2.0',
         nist='ninguno declarado', anfitrion=D['receta'], estado='ok', pendiente='', accion='ninguna', prioridad=3,
         evidencia='api_snapshot (ficha y 10 archivos de codigo)'),
    dict(id='05', ref='taeyangg4/casmi26-fr3to25-clean', tipo='dataset', rol='montado en FIX3',
         contenido='fr_model.pt (767.942 parametros) + fr_train_clean_v1.py, model.py, fragfeat.py, train_provenance/result/log',
         pesos='si', lee='si: re-orden FR de los puestos 3-25 (celda 39)',
         receta='si: script incluido; train_provenance.json con sha256 de entradas, argumentos y versiones',
         datos='train de la competencia; negativas de COCONUT, LOTUS, PubChemLite, ChEBI, LIPID MAPS, NPAtlas y del pool',
         licencia='CC BY-NC-SA 4.0', nist='ninguno declarado', anfitrion=D['fr'], estado='ok', pendiente='', accion='ninguna',
         prioridad=3, evidencia='api_snapshot (ficha)'),
    dict(id='06', ref='dmitriigluzdov/casmi26-natural-product-knowledge-table', tipo='dataset', rol='montado en FIX3',
         contenido='tabla de 153.964 NP (clase, organismos, conteos PubChem) + 1.384 espectros publicos de referencia + tablas de azucares',
         pesos='no', lee='si: insumo del pipeline congelado 0,465',
         receta='no aplica; build_np.py y manifiestos incluidos', datos='LOTUS 2026-04-13, NPAtlas, PubChem, MassBank/MoNA/GNPS',
         licencia='Other: LOTUS CC BY 4.0, NPAtlas CC BY-NC 4.0, conteos PubChem (NLM); la compilacion sigue el termino mas restrictivo (NC)',
         nist='bajo: los espectros vienen de MassBank/MoNA/GNPS con licencia por registro', anfitrion=D['pubchem'] + '; ' + D['nc'],
         estado='ok', pendiente='', accion='ninguna', prioridad=3, evidencia='api_snapshot (ficha)'),
    dict(id='07', ref='dmitriigluzdov/casmi26-natural-product-panel-benchmark', tipo='dataset', rol='montado en FIX3',
         contenido='250 NP timsTOF con tablas de candidatas, folds de identidad y scripts de evaluacion', pesos='no',
         lee='si: montado y referenciado por el pipeline congelado', receta='no aplica; scripts de evaluacion incluidos',
         datos='enveda-np-examples de train; candidatas del pipeline publico',
         licencia='Other: terminos de la competencia; LOTUS CC BY 4.0; NPAtlas CC BY-NC 4.0; PubChemLite CC0; scripts Apache-2.0',
         nist='ninguno', anfitrion=D['nc'], estado='ok', pendiente='', accion='ninguna', prioridad=3,
         evidencia='api_snapshot (ficha)'),
    dict(id='08', ref='dmitriigluzdov/casmi26-pubchem-popularity-prior', tipo='dataset', rol='montado en FIX3',
         contenido='documentacion de PubChem (sustancias, PubMed, patentes, MeSH, sinonimos) para 106 M estructuras + pool; huellas RDKit (.bin); 80 GB',
         pesos='no (los .bin son huellas)', lee='si: prior de documentacion del pipeline',
         receta='no aplica; scripts/build_*.py y download_sources.py incluidos', datos='PubChem (NLM), LOTUS 2026-04-13, NPAtlas',
         licencia='Other: politica NCBI/NLM, LOTUS CC BY 4.0, NPAtlas CC BY-NC 4.0', nist='ninguno',
         anfitrion=D['pubchem'], estado='ok', pendiente='',
         accion='ninguna (el historial salta de la v13 a la v10: las v11 y v12 no aparecen; no afecta a la v13 montada)', prioridad=3,
         evidencia='api_snapshot (ficha e historial)'),
    dict(id='09', ref='dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets', tipo='dataset (coleccion)', rol='montado en FIX3',
         contenido='237 archivos, 20,1 GB: copias sin cambios de modelos y candidatas publicas (FPNet, LightGBM, ICEBERG, GLACIER, DreaMS, pools) + un modelo propio (spec2mol); MANIFEST.json con origen y sha256; ATTRIBUTION.md y SOURCE-LICENSES.md',
         pesos='si (ver 09a-09h)', lee='si: pipeline congelado 0,465 y motor 2', receta='parcial: depende del componente (09a-09h)',
         datos='ver componentes', licencia='CC BY-NC-SA 4.0 la coleccion; cada carpeta conserva la licencia de su fuente',
         nist='ver componentes; ICEBERG/GLACIER permitidos', anfitrion=D['receta'],
         estado='riesgo', pendiente='', accion='ver 09c (pesos leidos sin receta) y 09f (montado y no leido); el resto de componentes esta en ok', prioridad=2,
         evidencia='api_snapshot (ficha, 237 archivos); celda 09 del congelado (rol de cada carpeta)'),
    dict(id='09a', fuente='v4g/casmi26-fpnet-full1 (Ahmed Berat Ozer)', tipo='componente', rol='dentro de 09',
         contenido='fpnet_full1.pt', pesos='si', lee='si: motor principal (celdas 26/37 del congelado)',
         receta='si, fuera del dataset: ahmedberatozer/casmi26-training-code (tabla peso -> codigo)',
         datos='train de la competencia ("trained on all training data")', licencia='Other (fichas de Ahmed); codigo Apache-2.0',
         nist='ninguno declarado', anfitrion=D['receta'], estado='ok', pendiente='',
         accion='citar ahmedberatozer/casmi26-training-code (v2) como receta en el registro del final', prioridad=3,
         evidencia='api_snapshot', upstream=['ahmedberatozer/casmi26-fpnet-full1', 'ahmedberatozer/casmi26-training-code']),
    dict(id='09b', fuente='v4g/casmi26-v3-models + casmi26-v4b-models (Ahmed Berat Ozer)', tipo='componente', rol='dentro de 09',
         contenido='fpnet_0/1.pt, ranker_0.pkl (LightGBM), fe_A/B/D.pt, ranker_v4b.pkl, code/casmi y code/fe_v4',
         pesos='si', lee='ranker_0.pkl si (celdas 43/49 y congelado); fe_*.pt y ranker_v4b.pkl sin referencias en el codigo decodificado',
         receta='si: code/casmi/build.py, derive.py, traindata.py en las carpetas + ahmedberatozer/casmi26-training-code',
         datos='train de la competencia y simulaciones del propio motor', licencia='Other (fichas de Ahmed); codigo Apache-2.0',
         nist='ninguno declarado', anfitrion=D['receta'], estado='ok', pendiente='', accion='ninguna', prioridad=3,
         evidencia='api_snapshot', upstream=['ahmedberatozer/casmi26-v3-models', 'ahmedberatozer/casmi26-v4b-models']),
    dict(id='09c', fuente='v4g/casmi26-fp-models-v2 (prvsiyan)', tipo='componente', rol='dentro de 09',
         contenido='fp_merged_m1.pt, fp_single_s2.pt (sha256 fijados en el congelado: 261529c8..., c19aa290...)', pesos='si',
         lee='si: unicos modelos de huella del motor 2 (glob fp_*.pt filtrado a casmi26-fp-models-v2; frozen/cell_32.py)',
         receta='NO localizada: el dataset original solo trae los dos .pt; la copia local del notebook de prvsiyan es una version posterior sin entrenamiento',
         datos='presumiblemente train de la competencia (no verificado)', licencia='CC BY-NC-SA 4.0',
         nist='no declarado ni descartado',
         anfitrion=D['receta'] + '; Shishir pidio aclaracion justo para este dataset en D/753900 (31-oct; respuesta no archivada en local)',
         estado='riesgo', pendiente='',
         accion='leer la respuesta del anfitrion en D/753900 y buscar el entrenador en los notebooks publicos de prvsiyan; si no existe, dejarlo escrito (lo usan todas las bases publicas) y que Arturo decida si lo acepta',
         prioridad=2, evidencia='api_snapshot (2 archivos, sin codigo); research/review_20261120/public/prvsiyan_analog-propagation-casmi-2026-baseline',
         upstream=['prvsiyan/casmi26-fp-models-v2']),
    dict(id='09d', fuente='v4g/casmi26-simulated-ranker-rows (megayak) + casmi26-ranker-features (prvsiyan)', tipo='componente', rol='dentro de 09',
         contenido='par FPNet de megayak (ours_fpnet_merged_26k.pt, ours_fpnet_single_16k.pt) + filas de entrenamiento del ranker (sim_rank_rows_nofp.npz, rank_train.npz)',
         pesos='el par FPNet viene en la carpeta pero NO se carga; se leen solo filas (datos)',
         lee='solo filas: el motor 2 llama E.main(..., sim_rank_rows_nofp.npz, rank_train.npz, fp_models) y fp_models se filtra a la carpeta casmi26-fp-models-v2 (09c); el par ours_fpnet_* de megayak no se lee',
         receta='no aplica a lo que se lee (filas de rasgos pre-construidas); README de megayak y su notebook megayak/casmi26-two-rankers-one-engine (visible, ultima ejecucion 17-sep)',
         datos='simulaciones del motor publico sobre train', licencia='CC0 (megayak); CC BY-NC-SA 4.0 (prvsiyan)',
         nist='ninguno declarado', anfitrion=D['prebuilt'], estado='ok', pendiente='',
         accion='ninguna (el congelado fija los sha256: rank_train.npz 41ccec87..., sim_rank_rows_nofp.npz c19ae76f...)',
         prioridad=3, evidencia='eng2/eng_runner y frozen/cell_32.py de la base decodificada; config fijada en pinned/frozen_0465.ipynb',
         upstream=['megayak/casmi26-simulated-ranker-rows', 'prvsiyan/casmi26-ranker-features']),
    dict(id='09e', fuente='v4g/casmi26-iceberg + casmi26-glacier (ms-pred, grupo Coley; empaquetado de Ahmed)', tipo='componente', rol='dentro de 09',
         contenido='gen.pt, inten.pt, glacier.pt + src/ms_pred con LICENSE', pesos='si',
         lee='si: etapas "ice" y "glacier" del pipeline congelado (celda 48 exige status ok)',
         receta='si: codigo ms-pred incluido y publico; datos MassSpecGym publicos', datos='MassSpecGym',
         licencia='MIT (ms-pred; LICENSE-NOTICE.txt)', nist='permitido por el anfitrion (energia imputada con NIST20 aceptada)',
         anfitrion=D['msg'], estado='ok', pendiente='opcional: comparar los sha256 del MANIFEST.json de v4g con el release oficial de ms-pred',
         accion='ninguna obligatoria', prioridad=3, evidencia='api_snapshot (archivos y LICENSE); celdas 09/48 del congelado'),
    dict(id='09f', fuente='v4g/hengck23-dreams-enveda-casmi26 (DreaMS; 6,9 GB)', tipo='componente', rol='dentro de 09',
         contenido='embedding_model_state_dict.pt + embeddings precalculados de Enveda180 y MassSpecGym + metadatos', pesos='si',
         lee='no: sin referencias en la base decodificada ni en el notebook; la rama DreaMS del congelado busca dreams_np_mass.npy, que no esta en ninguna fuente',
         receta='no localizada para el modelo de embedding (es un fine-tune)', datos='desconocidos para el fine-tune (el preentrenamiento GeMS no usa NIST)',
         licencia='MIT (etiqueta)', nist='no verificable para el fine-tune', anfitrion=D['dreams'] + '; ' + D['receta'],
         estado='riesgo', pendiente='',
         accion='ninguna sobre el notebook (viene dentro de v4g y no se puede quitar sola); dejar constancia en el registro del final de que no se lee',
         prioridad=3, evidencia='grep de las celdas decodificadas (frozen/cell_48.py, cell_09.py)',
         upstream=['hengck23/hengck23-dreams-enveda-casmi26']),
    dict(id='09g', fuente='v4g/casmi26-spec2mol + casmi26-spec2mol-r (Gluzdov)', tipo='componente', rol='dentro de 09',
         contenido='spec2mol.pt, spec2mol_r.pt + TRAINING.md, prep.py, train.py, train_r.py', pesos='si',
         lee='no: 0 referencias en el codigo decodificado (lo usa el notebook de datos de Gluzdov)',
         receta='si (TRAINING.md + scripts + moleculas reservadas + historial)', datos='train de la competencia',
         licencia='CC BY-NC-SA 4.0; terminos de la competencia', nist='ninguno', anfitrion=D['receta'], estado='ok', pendiente='',
         accion='ninguna', prioridad=3, evidencia='api_snapshot (ficha y archivos)'),
    dict(id='09h', fuente='v4g/candidatas y pools (casmi26-v2-pool, COCONUT, ChEBI/LIPID MAPS, PubChemLite, pubchem_tier, rdkit wheels)', tipo='componente', rol='dentro de 09',
         contenido='estructuras con huellas y masas; bio_meta/coco_meta/pubchemlite_meta.pkl son metadatos, no pesos', pesos='no',
         lee='si: motor 2 y pipeline congelado', receta='no aplica (datos); MANIFEST.json con origen y sha256',
         datos='train, COCONUT, LOTUS, ChEBI, LIPID MAPS, PubChemLite, PubChem',
         licencia='segun SOURCE-LICENSES.md: ChEBI/LIPID MAPS CC BY 4.0 (sergiomalv), PubChemLite CC0, PubChem NLM, RDKit BSD',
         nist='ninguno (estructuras)', anfitrion=D['pubchem'], estado='ok', pendiente='', accion='ninguna', prioridad=3,
         evidencia='api_snapshot (ficha)', upstream=['ahmedberatozer/casmi26-v2-pool']),
    dict(id='10', ref='bgunshui/casmi26-scorer-v2-model', tipo='dataset', rol='montado en FIX3',
         contenido='final_model.pt (11,9 MB) + README.md, config_used.json, training_result.json', pesos='si',
         lee='si: re-ordena el top-40 de la VT con peso 0,125 (celda 49)',
         receta='parcial: config y resultado en el dataset; el entrenador bgunshui/casmi26-scorer-train-public ya no es accesible (API 403 el 26-nov; dejo de poder adjuntarse el 4-nov); hay copia local de una version que entrena el kit de Saner solo con train.parquet (external_paths=[])',
         datos='train.parquet segun el entrenador conocido (no verificado contra su config)', licencia='Unknown en Kaggle; ficha vacia',
         nist='bajo (el entrenador conocido usa solo train.parquet), sin verificar', anfitrion=D['nc'] + '; ' + D['receta'],
         estado='riesgo', pendiente='',
         accion='(1) comparar config_used.json con la copia local del entrenador (leerlo en la pagina del dataset o pedir permiso para bajar dos JSON pequenos); (2) que Arturo decida: aceptar; reentrenar una copia propia con el kit de Saner (Apache-2.0) y la misma config como dataset privado versionado (~2,3 h de T4 segun el notebook de 0,480); o variante sin v2 (peso 0) con corrida de prueba y un envio',
         prioridad=1, evidencia='api_snapshot (ficha vacia, licencia Unknown, 4 archivos; kernel entrenador 403); research/review_20261103/alexchilton_0480/bgunshui_casmi26-scorer-train-public.py; celdas 18/49 de la base'),
    dict(id='11', ref='ishankarnick/casmi-scorer-x1full', tipo='dataset', rol='montado en FIX3',
         contenido='final_model.pt + config_used.json, refit_history.json, training_result.json', pesos='si',
         lee='si: re-ordena el top-40 de la VT con peso 0,375 (celda 49)',
         receta='parcial: config e historial incluidos; codigo = entrenador publico de bgunshui (inaccesible desde ~4-nov; copia local), que es el kit de Saner (Apache-2.0, en 02); 210 epocas sobre todas las identidades',
         datos='train.parquet, sin espectros externos (ficha)', licencia='CC BY-NC-SA 4.0',
         nist='ninguno declarado ("None of them contains NIST data", celda VT)', anfitrion=D['receta'],
         estado='riesgo', pendiente='',
         accion='guardar con el final, como receta, la copia local del entrenador de bgunshui + el kit de Saner y anotar que el original ya no es publico',
         prioridad=2, evidencia='api_snapshot (ficha); celda 48 de la base; copia local del entrenador'),
    dict(id='12', ref='ishankarnick/casmi26-vt0', tipo='dataset', rol='montado en FIX3',
         contenido='47,7 M derivados de un paso del pool, ordenados por masa (6 .npy + json), 4,5 GB', pesos='no (estructuras)',
         lee='si: capa VT (celda 49, vt_core.py)',
         receta='si en lo esencial: los 45 transforms de derive.py (publico) sobre ahmedberatozer/casmi26-v2-pool; el script de construccion no esta publicado',
         datos='pool publico: train + COCONUT + LOTUS', licencia='CC BY-NC-SA 4.0 (archivos); Apache 2.0 (codigo de la celda)',
         nist='ninguno ("built from the pool only")', anfitrion=D['prebuilt'], estado='ok', pendiente='', accion='ninguna', prioridad=3,
         evidencia='api_snapshot (ficha)', upstream=['ahmedberatozer/casmi26-v2-pool', 'ahmedberatozer/casmi26-training-code']),
    dict(id='13', ref='ishankarnick/casmi26-vtlp', tipo='dataset', rol='montado en FIX3',
         contenido='logits del prior aprendido por estructura de la VT (vt_lp_e1.npy en uso; g1 y j1 anteriores), 0,29 GB',
         pesos='no son pesos, pero si la salida de un modelo aprendido (GBM + 3 MLP)', lee='si: celda 49 (vt_lp_e1)',
         receta='NO: la ficha describe el metodo (leave-one-out sobre el pool con transform, padre y descriptores) pero no publica codigo ni modelos',
         datos='pool publico', licencia='CC BY-NC-SA 4.0', nist='ninguno (aprendido del pool)',
         anfitrion='como dataset pre-construido desde datos publicos vale (D/753900); como derivado de modelo, sin receta no se admite (D/749217)',
         estado='riesgo', pendiente='',
         accion='que Arturo decida si se pide el codigo a ishankarnick en el foro (accion suya); quitarlo no es gratis: la VT sin prior cambia el orden y no hay lectura de ese brazo',
         prioridad=2, evidencia='api_snapshot (ficha; 3 .npy, sin codigo)'),
    dict(id='14', ref='sanpier/catalogue-experiment-saner', tipo='dataset', rol='montado en FIX3',
         contenido='combiner_all.pkl, combiner_no_neural.pkl (modelos en pickle), learned.py, ranking.py, csv/parquet/json; 26 MB',
         pesos='si (pickles)',
         lee='NO: sin referencias en el codigo del notebook ni en las celdas decodificadas (solo en los creditos, que dicen "this run does not read it"); los modulos auxiliares van embebidos en la celda 15',
         receta='no', datos='desconocidos', licencia='Unknown en Kaggle; ficha vacia', nist='desconocido', anfitrion=D['nc'],
         estado='riesgo', pendiente='',
         accion='quitarlo de dataset_sources en el proximo porte y comprobar en la corrida de prueba que el hash de submission_control_V2 no cambia',
         prioridad=1, evidencia='api_snapshot (ficha vacia, licencia Unknown); conteo de referencias en casmi26-v-gen-fix3-0509.ipynb'),
    dict(id='15', ref='metric/rdkit-2026-3-3-wheel', tipo='dataset', rol='montado en FIX3',
         contenido='4 wheels de RDKit 2026.03.3 publicados por el anfitrion (Kaggle Competition Metrics)', pesos='no',
         lee='si: RDKit y rasgos de APRIOR', receta='no aplica (software)', datos='no aplica',
         licencia='Unknown en Kaggle; RDKit es BSD-3', nist='no aplica', anfitrion='dataset del propio anfitrion para la metrica',
         estado='ok', pendiente='', accion='ninguna', prioridad=3, evidencia='api_snapshot'),
    dict(id='16', ref='jarturo/casmi26-mist-ft', tipo='dataset propio (privado)', rol='montado en FIX3',
         contenido='mist_ft.pt (M050, 72,3 M parametros) + codigo del modelo MIST (MIT, sin cambios) + mist_lite.py + NOTICE.txt',
         pesos='si', lee='si: lo carga GEN v1 desde gen_cell_body.py',
         receta='en el repo, NO en el dataset: experiments/mist_ft_20261123 (PROTOCOL.txt, prep_local.py, pod/featurize.py, pod/train_mist.py, pod/interp_eval.py --save 0.5, pod/export_clean.py; logs en results/)',
         datos='mist_msg_aug.ckpt (Zenodo 23303289, MIT, sha256 9f251d77...b177) + espectros timsTOF positivos de train.parquet + filas de entrenamiento de MassSpecGym del mismo registro',
         licencia='Other (ficha); base MIT; datos derivados de la competencia (NC)',
         nist='bajo segun la procedencia declarada de mist_msg_aug (MassSpecGym + espectros simulados); no se ha archivado la cita textual de como se simularon los ~4 M espectros',
         anfitrion=D['msg'] + '; ' + D['receta'], estado='riesgo', pendiente='',
         accion='versionar el dataset (o el cargador de E5) con la receta: los scripts citados, holdout_ik14.txt, sha256 de las entradas y la cita de procedencia de mist_msg_aug tomada de Zenodo',
         prioridad=2, evidencia='datasets/casmi26-mist-ft/NOTICE.txt y dataset-metadata.json; experiments/mist_ft_20261123/'),
    dict(id='17', ref='kvswim/frigidckpts-casmi26', tipo='dataset', rol='montado en FIX3',
         contenido='DLM.ckpt (2.676.432.167 bytes), mist_canopus.pt, mist_msg.pt', pesos='si',
         lee='si: DLM.ckpt en GEN v1; los dos MIST no se usan (GEN usa nuestro M050)',
         receta='la del release oficial de FRIGID (codigo publico coleygroup/FRIGID) SI el archivo es el oficial',
         datos='los del release oficial (por confirmar con el hash)',
         licencia='Unknown en Kaggle; la ficha cita Zenodo 19685145 (CC BY-NC 4.0 segun D/746430); nuestro NOTICE de gen-insert y el protocolo de GEN citan Zenodo 23543494: discrepancia',
         nist='el anfitrion aprobo los checkpoints oficiales de FRIGID', anfitrion=D['frigid'],
         estado='riesgo', pendiente='sha256 de DLM.ckpt frente a Zenodo (Codex); hoy solo coincide el tamano (experiments/gen_insert_20261123/RESULTS.txt)',
         accion='esperar el resultado de Codex; corregir en el NOTICE de gen-insert el registro de Zenodo que corresponda; si no coincide con el oficial, el final prudente usa la capa de respaldo sin GEN',
         prioridad=1, evidencia='api_snapshot (ficha: "Source: Zenodo 19685145, md5 1059c193..."); datasets/casmi26-gen-insert/NOTICE.txt'),
    dict(id='18', ref='jarturo/casmi26-gen-insert', tipo='dataset propio (privado)', rol='montado en FIX3',
         contenido='gen_cell_body.py (codigo propio; el notebook verifica su sha256) + wheels313.tar (95 wheels de PyPI), frigid_src.tar (codigo de FRIGID con licencias), safes.tar (tokenizador datamol-io/safe-gpt)',
         pesos='no (modelo de longitudes embebido: arboles de gradient boosting exportados a arreglos, ajustado por nosotros)',
         lee='si', receta='en el repo: experiments/frigid_bench_20261123/pod/fit_len.py + experiments/gen_insert_20261123/pod/export_len.py; la celda la genera submissions/hr_exactmass_0495/build.py',
         datos='estructuras propias para el modelo de longitudes; material publico de terceros copiado de heliosli/casmi26-frigid-e1',
         licencia='Other (ficha); terceros con sus licencias (PyPI, FRIGID, safe-gpt) segun NOTICE.txt', nist='ninguno',
         anfitrion=D['receta'], estado='ok', pendiente='',
         accion='anadir al dataset, en la misma version que E5, fit_len.py/export_len.py y la lista de estructuras del ajuste; ENV_MANIFEST.json ya fija los sha256 de los tar',
         prioridad=3, evidencia='datasets/casmi26-gen-insert/NOTICE.txt; api_snapshot (v2, 153 archivos)'),
    dict(id='19', ref='popwenman/casmi26-scorer-train-v80', tipo='kernel', rol='montado en FIX3 (kernel_sources)',
         contenido='salida del kernel: final_model.pt + config_used.json + kit_staged (37 archivos)', pesos='si',
         lee='si: segundo puntuador del pipeline (_swap_to_ours lo prefiere; ensamble 0,5 z(publico) + 0,5 z(v80))',
         receta='si: el kernel es el entrenador (kit de Saner sin cambios salvo epocas 16 -> 80, external_paths=[]); copia local en research/review_20261120/public/popwenman_casmi26-scorer-train-v80/',
         datos='train.parquet; fuentes del kernel: sanpier/casmi-spectrum-model-v1 y metric/rdkit-2026-3-3-wheel',
         licencia='Apache 2.0 por defecto de Kaggle (codigo); kit Apache-2.0', nist='ninguno', anfitrion=D['receta'],
         estado='ok', pendiente='',
         accion='en cada porte, anotar la version del kernel enlazada; para que no cambie ni desaparezca, copiar final_model.pt + config_used.json a un dataset privado versionado (necesita permiso de dataset)',
         prioridad=2, evidencia='api_snapshot (ultima ejecucion y salidas); metadata del ipynb (kernelVersion 364605128 heredado de la base); copia local del kernel'),
    dict(id='20', ref='enveda-CASMI26-molecule-id-mass-spectra', tipo='competencia', rol='montado en FIX3',
         contenido='train.parquet, test.parquet, sample_submission.csv', pesos='no', lee='si', receta='no aplica',
         datos='datos oficiales', licencia='CC BY-NC 4.0 (creditos de la base)', nist='no aplica',
         anfitrion='modelos abiertos entrenados con train.parquet permitidos (COMPETITION.md)', estado='ok', pendiente='',
         accion='ninguna; plazos de la API: reglas y fusiones 7-dic 23:59 UTC, envios 14-dic 23:59 UTC', prioridad=3,
         evidencia='api_snapshot (competencia)'),
    dict(id='C1', ref='heliosli/casmi26-frigid-e1', tipo='dataset', rol='control (no montado)',
         contenido='demo de FRIGID: codigo, 95 wheels, DLM.ckpt de demostracion, e1.ckpt, token_frozen.joblib', pesos='si (de demostracion)',
         lee='no (ya no se monta)', receta='no (la ficha dice "original competition weights excluded")', datos='desconocidos',
         licencia='Other', nist='desconocido', anfitrion='Kaggle rechazo el 24-nov un envio que lo montaba: "non-versioned datasets"',
         estado='bloqueante', pendiente='',
         accion='no volver a montarlo; lo util (wheels, codigo, tokenizador) ya esta copiado en jarturo/casmi26-gen-insert v2',
         prioridad=3, evidencia='api_snapshot (la API muestra version 2 y solo lista la 2); memoria kaggle-submission-preconditions'),
    dict(id='P1', ref='jarturo/casmi26-hr-exactmass', tipo='dataset propio (privado)', rol='no montado en FIX3 (posible audaz)',
         contenido='hr_a.pt, hr_b.pt (MLP sobre bins de 0,01 Da, media precision) + config; copia de EPRIOR', pesos='si',
         lee='no en FIX3', receta='en el repo: experiments/exactmass_prod_20261121 (y experiments/eprior_20261122)',
         datos='solo train.parquet de la competencia (ficha)', licencia='Other (ficha); terminos de la competencia',
         nist='ninguno (ficha)', anfitrion=D['receta'], estado='ok', pendiente='',
         accion='si entra en un final: version en Kaggle por consultar (no esta en la instantanea) y receta en el dataset como en 16',
         prioridad=3, evidencia='datasets/casmi26-hr-exactmass/dataset-metadata.json'),
    dict(id='P2', ref='jarturo/casmi26-eprior', tipo='dataset propio (privado)', rol='no montado en FIX3 (posible audaz)',
         contenido='eprior.pt, eprior_1.pt, eprior_2.pt + eprior.json (tres modelos directos estructura -> observables de adquisicion)',
         pesos='si', lee='no en FIX3', receta='en el repo: experiments/eprior_20261122',
         datos='solo la parte enveda-180 de train.parquet (ficha)', licencia='Other (ficha); terminos de la competencia',
         nist='ninguno (ficha)', anfitrion=D['receta'], estado='ok', pendiente='',
         accion='si entra en un final: version por consultar y receta en el dataset', prioridad=3,
         evidencia='datasets/casmi26-eprior/dataset-metadata.json'),
    dict(id='P3', ref='jarturo/casmi26-mist-ft-m', tipo='dataset propio (privado)', rol='no montado en FIX3 (GEN v2 si E3 pasa)',
         contenido='mist_ft_m.pt (afinado completo M, sin mezcla de pesos)', pesos='si', lee='no en FIX3',
         receta='en el repo: experiments/mist_ft_20261123 (brazo M)', datos='como 16, sin la mezcla 50/50',
         licencia='Other (ficha); base MIT; datos de la competencia (NC)', nist='como 16', anfitrion=D['msg'] + '; ' + D['receta'],
         estado='ok', pendiente='',
         accion='si E3 pasa y se sube: incluir la receta desde la primera version (estado en Kaggle no consultado; el plan lo da como pendiente de subir)',
         prioridad=3, evidencia='datasets/casmi26-mist-ft-m/dataset-metadata.json; docs/SIGUIENTES_EXPERIMENTOS_20261125.md (E3)'),
    dict(id='P4', ref='jarturo/casmi-rdkit-2026033-py313', tipo='dataset propio (privado)', rol='no montado en FIX3',
         contenido='wheel de RDKit 2026.3.3 cp313 de PyPI sin cambios (datasets/rdkit313)', pesos='no', lee='no en FIX3',
         receta='no aplica', datos='no aplica', licencia='BSD (RDKit) y avisos del wheel', nist='no aplica', anfitrion='-',
         estado='ok', pendiente='', accion='ninguna', prioridad=3, evidencia='datasets/rdkit313/dataset-metadata.json'),
    dict(id='P5', ref='jarturo/casmi-simulator-rdkit-202536-py313', tipo='dataset propio (privado)', rol='no montado en FIX3',
         contenido='wheel de RDKit 2025.3.6 cp313 de PyPI sin cambios (datasets/rdkit2025compat)', pesos='no', lee='no en FIX3',
         receta='no aplica', datos='no aplica', licencia='BSD (RDKit) y avisos del wheel', nist='no aplica', anfitrion='-',
         estado='ok', pendiente='', accion='ninguna', prioridad=3, evidencia='datasets/rdkit2025compat/dataset-metadata.json'),
]

COLS = ['id', 'fuente', 'tipo', 'rol', 'dueno', 'version_26nov', 'versiones_listadas', 'fecha_version_utc', 'licencia_kaggle',
        'archivos', 'gb', 'versionado_para_envio', 'contenido', 'pesos', 'lo_lee_el_codigo', 'receta', 'datos_entrenamiento',
        'licencia_detalle', 'riesgo_nist', 'anfitrion', 'estado', 'verificacion_pendiente', 'accion_antes_12dic', 'prioridad',
        'fuentes_aguas_arriba', 'evidencia', 'alerta']


def index_snapshot(snap):
    return {r['ref']: r for r in snap.get('sources', [])}


def ds_fields(rec):
    d = rec.get('dataset') or {}
    files = rec.get('files') or []
    return dict(dueno=d.get('ownerRef') or rec['ref'].split('/')[0], version=d.get('currentVersionNumber'),
                nver=len(d.get('versions') or []), fecha=d.get('lastUpdated') or '', lic=d.get('licenseName') or '',
                archivos=len(files), gb=round(sum((f.get('total_bytes') or 0) for f in files) / 1e9, 3))


def upstream_text(idx, refs):
    out = []
    for ref in refs or []:
        rec = idx.get(ref)
        if rec is None:
            out.append(f'{ref} (no en la instantanea)')
            continue
        if rec['kind'] == 'dataset':
            f = ds_fields(rec)
            out.append(f'{ref} v{f["version"]} ({f["fecha"][:10]}, {f["lic"]}, {f["archivos"]} archivos)')
        else:
            k = rec.get('kernel') or {}
            out.append(f'{ref} (ultima ejecucion {str(k.get("lastRunTime", ""))[:10]})')
    return ' | '.join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--snapshot', default=str(HERE / 'results' / 'api_snapshot.json'))
    ap.add_argument('--out', default=str(HERE / 'matriz.csv'))
    a = ap.parse_args()
    snap = json.loads(Path(a.snapshot).read_text(encoding='utf-8'))
    idx = index_snapshot(snap)
    meta = json.loads(META.read_text(encoding='utf-8'))
    mounted = set(meta.get('dataset_sources', [])) | set(meta.get('kernel_sources', [])) | set(meta.get('competition_sources', []))

    # Comprobacion: toda fuente montada tiene su fila.
    covered = {r.get('ref') for r in ROWS}
    missing = sorted(m for m in mounted if m not in covered)
    if missing:
        print('FALTAN FILAS PARA:', missing)
        return 1

    rows_out = []
    for r in ROWS:
        ref = r.get('ref')
        rec = idx.get(ref) if ref else None
        o = {c: '' for c in COLS}
        o.update(id=r['id'], fuente=r.get('fuente') or ref, tipo=r['tipo'], rol=r['rol'], contenido=r['contenido'],
                 pesos=r['pesos'], lo_lee_el_codigo=r['lee'], receta=r['receta'], datos_entrenamiento=r['datos'],
                 licencia_detalle=r['licencia'], riesgo_nist=r['nist'], anfitrion=r['anfitrion'], estado=r['estado'],
                 verificacion_pendiente=r['pendiente'], accion_antes_12dic=r['accion'], prioridad=r['prioridad'],
                 evidencia=r['evidencia'], fuentes_aguas_arriba=upstream_text(idx, r.get('upstream')))
        if rec is not None and rec['kind'] == 'dataset':
            f = ds_fields(rec)
            o.update(dueno=f['dueno'], version_26nov=f['version'], versiones_listadas=f['nver'], fecha_version_utc=f['fecha'],
                     licencia_kaggle=f['lic'], archivos=f['archivos'], gb=f['gb'])
            ref26 = VERSION_26NOV.get(ref)
            if ref26 is not None and f['version'] != ref26:
                o['alerta'] = f'version cambiada: {ref26} el 26-nov -> {f["version"]} en esta instantanea'
            if rec.get('dataset_error'):
                o['alerta'] = 'ERROR en get_dataset: ' + str(rec['dataset_error'].get('status_code'))
        elif rec is not None and rec['kind'] == 'kernel':
            k = rec.get('kernel') or {}
            o.update(dueno=ref.split('/')[0], fecha_version_utc=str(k.get('lastRunTime', '')),
                     licencia_kaggle='(kernel: Apache 2.0 por defecto)', archivos=len(rec.get('output_files') or []))
            if not k:
                o['alerta'] = 'kernel no listado en esta instantanea'
        elif rec is not None and rec['kind'] == 'competition':
            c = rec.get('competition') or {}
            o.update(dueno=c.get('hostName', ''), fecha_version_utc=f'envios hasta {c.get("deadline", "")}')
        elif ref and ref.startswith('jarturo/'):
            o.update(dueno='jarturo', version_26nov='no consultada (no montado en FIX3)')
        if r['rol'].startswith('montado'):
            o['versionado_para_envio'] = VERSIONADO_OK
        elif r['rol'].startswith('control'):
            o['versionado_para_envio'] = 'NO: HTTP 400 "non-versioned datasets" el 24-nov'
        elif r['rol'].startswith('dentro'):
            o['versionado_para_envio'] = 'como 09'
        else:
            o['versionado_para_envio'] = 'propio (nuestros datasets tienen versiones); comprobar al montarlo'
        rows_out.append(o)

    out = Path(a.out)
    with out.open('w', encoding='utf-8-sig', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows_out)

    n = {}
    for o in rows_out:
        n[o['estado']] = n.get(o['estado'], 0) + 1
    print('instantanea:', Path(a.snapshot).name, '| tomada', snap.get('started_utc'))
    print('filas:', len(rows_out), '| por estado:', n)
    print('fuentes montadas en FIX3:', len(mounted), '| cubiertas: todas')
    for o in rows_out:
        if o['estado'] != 'ok' or o['alerta']:
            print(f"  {o['id']:4s} {o['estado']:10s} p{o['prioridad']} {o['fuente'][:70]}" + (f"  ALERTA {o['alerta']}" if o['alerta'] else ''))
    print('escrito:', out.relative_to(ROOT) if out.is_relative_to(ROOT) else out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
