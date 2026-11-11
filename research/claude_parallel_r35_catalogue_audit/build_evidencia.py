"""Assemble EVIDENCIA.json: sources with hashes, claims with status, hypothesis verdicts, counts.

Reads the counts_*.json written by the audit scripts and the sha256 of every source and output,
and embeds the claims so each number can be traced to the file and key that produced it.
usage: python -I build_evidencia.py [project_root]
"""
import os, sys, json, time, hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1]


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def load(name):
    return json.loads((HERE / name).read_text(encoding='utf-8-sig'))


SOURCES_LOCAL = [
    'data/external/coconut/coconut_structures.parquet',
    'data/external/coconut/COCONUT_ATTRIBUTION.md',
    'experiments/b0_e00_metric_key/results/metric_keys.parquet',
    'data/test.parquet',
    'tools/metric_key.py',
    'experiments/r32_representation_foundation/target_contract.json',
    'experiments/r32_representation_foundation/census.json',
    'experiments/r32_representation_foundation/census.py',
    'experiments/r32_representation_foundation/prepare.py',
    'experiments/r32_representation_foundation/data/packed_metadata.parquet',
    'experiments/r32_representation_foundation/data/training_identities.parquet',
    'experiments/r34_structural_finetuning/inputs/development_ids.npy',
    'experiments/r34_structural_finetuning/inputs/development_pairs.npy',
    'experiments/r34_structural_finetuning/inputs/internal_ids.npy',
    'experiments/r34_structural_finetuning/inputs/internal_pairs.npy',
    'experiments/r35_open_retrieval/PROTOCOL.txt',
    'experiments/r35_open_retrieval/catalogue.py',
    'experiments/r35_open_retrieval/retrieval.py',
    'experiments/r35_open_retrieval/analyze.py',
    'experiments/r35_open_retrieval/audit_ranking.py',
    'experiments/r35_open_retrieval/preflight.py',
    'experiments/r35_open_retrieval/RUN_FREEZE.json',
    'experiments/r35_open_retrieval/inputs/query_manifest.json',
    'experiments/r35_open_retrieval/inputs/development_observed.npz',
    'experiments/r35_open_retrieval/inputs/internal_observed.npz',
    'experiments/r21_signal_confirmation_gpu_v2/diagnosis/mass_catalogues/pubchemlite_mass.npy',
    'experiments/r21_signal_confirmation_gpu_v2/diagnosis/mass_catalogues/coco_mass.npy',
    'experiments/r21_signal_confirmation_gpu_v2/diagnosis/mass_catalogues/bio_mass.npy',
    'experiments/r21_signal_confirmation_gpu_v2/diagnosis/mass_catalogues/training_exact_masses.npy',
    'research/b416/external/dmitriigluzdov__casmi26-pubchem-popularity-prior/MANIFEST_DELTA.json',
    'research/b416/external/dmitriigluzdov__casmi26-pubchem-popularity-prior/pubchem_gap.py',
    'research/b416/external/dmitriigluzdov__casmi26-pubchem-popularity-prior/build_delta.py',
    'research/b416/external/ahmedberatozer__casmi26-v3-models/code/casmi/chem.py',
]
HUGE = {'data/train.parquet': 'sha256 pinned by experiments/r35_open_retrieval/RUN_FREEZE.json '
                              '(9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98); not rehashed here, 3 GB'}

CLAIMS = [
  dict(id='C01', status='hecho_verificado', topic='independencia',
       claim='La construccion del catalogo no lee ninguna tabla de consultas, paneles, folds, identidades ni predicciones: solo metric_keys.parquet (normalized_smiles, metric_key) y coconut_structures.parquet (canonical_smiles, exact_mass).',
       evidence='lectura de experiments/r35_open_retrieval/catalogue.py: sources(), build()'),
  dict(id='C02', status='hecho_verificado', topic='independencia',
       claim='El constructor de consultas lee exactamente precursor_mz y adduct; no formula, clave, SMILES, fuente, masa teorica ni precursor_error_ppm.',
       evidence='retrieval.prepare_queries + inputs/query_manifest.json columns_read'),
  dict(id='C03', status='hecho_verificado', topic='masa',
       claim='Los neutros guardados por R35 coinciden con una recomputacion independiente a partir de precursor_mz y del indice de aducto con error maximo 1.94e-7 Da en las 8192 vistas de cada panel; el vector de indices de aducto es identico y las dos vistas pertenecen a la identidad de la consulta.',
       evidence='counts_window_recovery.json: {panel}.B_max_abs_neutral_diff_da, B_adduct_index_identical, B_views_owned_by_query_identity',
       numbers=dict(max_abs_neutral_diff_da=1.9360004444024526e-07)),
  dict(id='C04', status='hecho_verificado', topic='masa',
       claim='La tabla de desplazamientos de aducto de R35 coincide con una tabla monoisotopica independiente en 1.94e-7 Da y aplica la correccion del electron en los diez aductos.',
       evidence='counts_window_recovery.json: A_shift_table, A_max_abs_diff_da; counts_train_precursor.json: adduct_shift_max_abs_diff_da'),
  dict(id='C05', status='hecho_verificado', topic='cobertura',
       claim='Las 4096 identidades de desarrollo y las 4096 internas estan en la cache publica de train y todas conservan al menos una representacion tras los filtros de dominio: la cobertura del catalogo union es 4096/4096 por construccion.',
       evidence='counts_development_coverage.json: {panel}.key_in_e00_train_cache, key_with_zero_accepted_train_representation, expected_union_coverage_lower_bound'),
  dict(id='C06', status='hecho_verificado', topic='cobertura',
       claim='Cobertura del diagnostico COCONUT-solo: 218/4096 identidades de desarrollo (5.32%) y 378/4096 internas (9.23%) tienen su bloque de conectividad en filas de COCONUT aceptadas; todas son ademas estructuras de train.',
       evidence='counts_development_coverage.json: {panel}.inchikey14_in_coconut_accepted_rows',
       caveat='cota inferior: no se calculo la clave metrica sobre COCONUT, que podria fusionar algun tautomero mas'),
  dict(id='C07', status='hecho_verificado', topic='preseleccion',
       claim='El filtro de calidad de R32 rechaza una fila solo si precursor_error_ppm existe, es finito y supera 20 ppm; esa columna se deriva de la formula verdadera. La cobertura de ventana del panel queda preseleccionada.',
       evidence='experiments/r32_representation_foundation/census.py (condicion del filtro) y census.json row_exclusions.precursor_error_over20ppm=50130'),
  dict(id='C08', status='hecho_verificado', topic='preseleccion',
       claim='Prediccion independiente de la cobertura de ventana del panel de desarrollo: 4095/4096 a 20 ppm (0.99976), 4083/4096 a 10 ppm (0.99683), 4095/4096 a 30 ppm. Panel interno: 4096/4096 a 20 y 30 ppm, 4085/4096 a 10 ppm.',
       evidence='counts_window_recovery.json: {panel}.C_coverage_{10,20,30}ppm'),
  dict(id='C09', status='fallo_confirmado', topic='filtro',
       claim='Las filas con precursor_error_ppm nulo no se comprueban contra ninguna masa. En train hay 4286 (0.17%), ninguna de timsTOF, con error propio mediana 551 ppm, 2576 por encima de 20 ppm y 560 por encima de 1000 ppm.',
       evidence='counts_filter_gaps.json: 1_precursor_error_ppm_null_rows, 1_null_rows_own_error, 1_null_rows_by_library, 1_null_rows_timsTOF'),
  dict(id='C10', status='fallo_confirmado', topic='filtro',
       claim='El panel de desarrollo heredo 3 vistas con esa columna nula y son exactamente las 3 vistas fuera de 20 ppm (maximo 118156 ppm; dos [M-H]- y una [M+H]+, las tres de massbank). Una consulta queda irrecuperable a cualquier tolerancia. El panel interno heredo 5 vistas nulas y tiene 1 vista a 20.55 ppm.',
       evidence='counts_filter_gaps.json: 1_panel_views; counts_window_recovery.json: {panel}.F_views_over_20ppm'),
  dict(id='C11', status='hecho_verificado', topic='anotacion',
       claim='La columna precursor_error_ppm declara 117525 filas por encima de 20 ppm mientras una recomputacion independiente encuentra 63276: la columna no equivale a comprobar la masa.',
       evidence='counts_filter_gaps.json: 1_declared_rows_with_declared_over_20ppm, 1_declared_rows_own_error_over_20ppm'),
  dict(id='C12', status='hecho_verificado', topic='anotacion',
       claim='Sobre las 2539558 filas de train con formula legible, el error del precursor respecto del teorico esta dentro de 5 ppm en 92.58%, de 10 ppm en 95.23%, de 20 ppm en 97.31% y de 30 ppm en 97.79%. De las 68231 filas por encima de 20 ppm solo 307 se explican por seleccion del isotopo 13C.',
       evidence='counts_train_precursor.json: tolerance_all'),
  dict(id='C13', status='hecho_verificado', topic='anotacion',
       claim='Por aducto sobre todo train, el criterio de ventana de R35 admite a 20 ppm el 99.94% de 83183 filas [M+CH2O2-H]-, el 99.85% de 27511 [M+Cl]-, el 93.86% de 178092 [M+Na]+ (81.0% a 10 ppm), el 92.25% de 21682 [M-H2O+H]+ y el 81.65% de 3439 [M-2H2O+H]+.',
       evidence='counts_train_precursor.json: r35_window_criterion_by_adduct'),
  dict(id='C14', status='hecho_verificado', topic='test',
       claim='El test visible tiene 1213 filas y 400 moleculas, 100% timsTOF y 7 aductos, todos dentro de la tabla de 10 aductos de R35: ninguna fila queda fuera del dominio. Precursor p50 329.2, p99 429.2.',
       evidence='counts_train_precursor.json: test'),
  dict(id='C15', status='hecho_verificado', topic='test',
       claim='En filas timsTOF de train la anotacion es limpia: 589076 filas [M+H]+ al 100% dentro de 10 ppm, 185023 [M-H]- al 99.999%, y el resto de los diez aductos por encima del 99.9% dentro de 10 ppm. La perdida de recuperacion por masa no es el cuello de botella del instrumento del test.',
       evidence='counts_train_precursor.json: tolerance_timsTOF_by_adduct',
       caveat='medido sobre filas que Enveda ya curo; no descarta que el test oculto tenga casos peores'),
  dict(id='C16', status='hecho_verificado', topic='masa',
       claim='Sesgo sistematico de calibracion: la mediana del error con signo es +2.04 ppm en [M+H]+ del panel de desarrollo y +2.21 ppm en las 589076 filas [M+H]+ de timsTOF. Una ventana simetrica de 10 ppm es de hecho -8/+12 ppm.',
       evidence='counts_window_recovery.json: development.C_by_adduct["[M+H]+"].median_signed_ppm; counts_train_precursor.json: tolerance_timsTOF_by_adduct'),
  dict(id='C17', status='hecho_verificado', topic='precision',
       claim='Pasar el precursor a float32 mueve el error relativo como maximo 0.059 ppm y no cambia ninguna decision de admision a 5, 10, 20 ni 30 ppm; cambia 38 vistas a 1 ppm y 53 a 2 ppm (desarrollo).',
       evidence='counts_window_recovery.json: {panel}.D_float32'),
  dict(id='C18', status='hecho_verificado', topic='polaridad',
       claim='6087 filas de train (0.24%) tienen el signo del aducto en desacuerdo con ionization_mode (5258 son [M-H]-; riken 4951). R32 las descarta al empaquetar. En R35 la polaridad no puede danar la admision porque las candidatas son estructuras neutras.',
       evidence='counts_filter_gaps.json: 2_polarity_mismatch_rows, 2_polarity_mismatch_by_adduct, 2_polarity_mismatch_by_library; prepare.py contador polarity_disagrees'),
  dict(id='C19', status='hecho_verificado', topic='catalogo',
       claim='La cache local de COCONUT es una instantanea completa de su version: 738827 filas frente a 738795 Unique Molecules declaradas por la pagina oficial de estadisticas el 2026-11-03. Sin nulos en identificador, SMILES, InChIKey ni masa.',
       evidence='counts_coconut_structures.json: coconut.rows y campos de nulos; https://coconut.naturalproducts.net/stats'),
  dict(id='C20', status='hecho_verificado', topic='catalogo',
       claim='Filtros de dominio reimplementados: COCONUT acepta 715289 filas (96.81%) y rechaza 11542 por carga o radical, 7353 por tamano, 4247 multicomponente, 392 por elementos y 4 ilegibles. La cache de train acepta 276510 (99.62%) y pierde 913 claves metricas enteras.',
       evidence='counts_coconut_structures.json: coconut.counters, train_cache.counters, train_cache.metric_keys_lost_entirely_by_filters'),
  dict(id='C21', status='hecho_verificado', topic='catalogo',
       claim='Representaciones unicas tras despojar estereo: COCONUT 473316 de 715289 filas aceptadas (241973 duplicadas dentro de COCONUT), train 276510. Comparten 24767 representaciones; 25482 claves metricas de train tienen su ik14 en COCONUT aceptado. Union reconstruida: 991799 representaciones.',
       evidence='counts_coconut_structures.json: coconut.accepted_unique_stripped_smiles, overlap; counts_window_recovery.json: E_catalogue'),
  dict(id='C22', status='hecho_verificado', topic='multiplicidad',
       claim='La multiplicidad de representaciones en el panel es marginal: 4075 claves de desarrollo tienen 1 representacion de train y 21 tienen 2 (interno 4052/40/4). En todo train 2940 claves tienen 2 o mas, con maximo 8.',
       evidence='counts_development_coverage.json: {panel}.accepted_train_reps_hist; counts_coconut_structures.json: train_cache.reps_per_metric_key_hist'),
  dict(id='C23', status='hecho_verificado', topic='claves',
       claim='Ningun SMILES despojado de la cache de train corresponde a dos claves metricas distintas (0 casos), asi que el assert de catalogue.build() es seguro y la clave de una fila compartida con COCONUT es la que metric_key() devolveria.',
       evidence='counts_coconut_structures.json: train_cache.stripped_smiles_with_multiple_metric_keys'),
  dict(id='C24', status='defecto_menor', topic='catalogo',
       claim='La masa publicada por COCONUT difiere de RDKit en mas de 1 mDa en 13 de 738823 filas legibles (maximo 6.98 Da). R35 recalcula con RDKit y es inmune; cualquier atajo que use la columna publicada colocaria esas 13 en la ventana equivocada.',
       evidence='counts_coconut_structures.json: coconut.mass_check'),
  dict(id='C25', status='defecto_menor', topic='catalogo',
       claim='217 filas de COCONUT llevan isotopo explicito y 189 pasan los filtros de dominio: su masa RDKit esta desplazada mientras su bloque de conectividad es el del compuesto sin marcar, de modo que pueden entrar en una ventana ajena. El filtro deberia excluirlas.',
       evidence='counts_filter_gaps.json: 3_coconut_rows_with_isotope_label, 3_coconut_isotope_rows_accepted'),
  dict(id='C26', status='hecho_verificado', topic='pool',
       claim='Composicion del pool por consulta de desarrollo (medianas): a 10 ppm 117 representaciones, 102 identidades, 37 de la formula verdadera, 44.1% de otra formula; a 20 ppm 207/179/37 y 62.8% de otra formula; a 30 ppm 307/263/37 y 73.7% de otra formula.',
       evidence='counts_window_recovery.json: development.E_pool',
       caveat='las identidades se cuentan con una etiqueta que es cota superior: clave metrica en train e ik14 crudo en COCONUT'),
  dict(id='C27', status='hecho_verificado', topic='pubchem',
       claim='En local no hay catalogo PubChem con estructuras: solo cuatro arrays de masas (pubchemlite_mass.npy 385760 float64, coco_mass 436389, bio_mass 98433 sin ordenar, training_exact_masses 275810), sin SMILES, InChIKey ni CID, y solo el ultimo tiene script de construccion local.',
       evidence='counts_pubchem_local.json: local_mass_arrays; experiments/r21_signal_confirmation_gpu_v2/diagnosis/audit_coverage.py'),
  dict(id='C28', status='hecho_verificado', topic='pubchem',
       claim='La via reproducible y pequena para ampliar es el delta del dataset casmi26-pubchem-popularity-prior: 36303 estructuras con SMILES en ~2.3 MB, con sha256 en MANIFEST_DELTA.json y los dos scripts de construccion ya presentes en local, que leen PubChem Compound Extras 2026-09-27 verificando el MD5 publicado. El tier completo son 7.21 GB y 105875489 filas con SMILES sin estereo.',
       evidence='counts_pubchem_local.json: remote_kaggle_inventories; MANIFEST_DELTA.json; delta_meta.json; pubchem_gap.py'),
  dict(id='C29', status='hecho_verificado', topic='pubchem',
       claim='Ninguna huella publica es Morgan radio 2 de 4096 bits sin quiralidad (son capas seleccionadas de 6930 bits o pesos de modelos), de modo que toda reutilizacion debe recomputar desde SMILES. La clave de la metrica cuesta 46 ms por estructura en esta maquina, asi que keyear el tier completo seria del orden de 56 dias de CPU: hay que keyear solo las candidatas de cada ventana.',
       evidence='ATTRIBUTION.md de casmi26-attributed-v4g-reproduction-assets; checks/preflight.json de R35 (coconut 23.766 s / 512 filas); counts_coconut_structures.json seconds'),
  dict(id='C30', status='hecho_verificado', topic='pubchem',
       claim='Coste en distractores de ampliar a PubChemLite: suma a cada consulta de desarrollo una mediana de 39 filas compatibles en masa a 20 ppm (media 40.8, maximo 288; 21 a 10 ppm, 59 a 30 ppm), sin ninguna ganancia posible de cobertura en este panel porque todas las respuestas son estructuras de train.',
       evidence='counts_pubchem_local.json: pubchemlite_added_candidates_per_query'),
  dict(id='C31', status='limitacion', topic='alcance',
       claim='No se leyo ningun resultado, ranking ni prediccion de R35: cuando termino esta auditoria R35 seguia construyendo el catalogo. Las recomendaciones no estan condicionadas por sus numeros.',
       evidence='estado de R35 leido solo como etapa y contadores de filas'),
  dict(id='C32', status='limitacion', topic='catalogo',
       claim='No se verifico el hash del zip 09-2026 de COCONUT (el listado del bucket responde 403 y no se descargan archivos grandes), ni si la cache incluye las 38869 moleculas que la pagina oficial declara revocadas.',
       evidence='COCONUT_ATTRIBUTION.md; https://coconut.naturalproducts.net/stats'),
  dict(id='C33', status='hipotesis', topic='dominio',
       claim='Si una respuesta del test oculto es una sal, un cation permanente o un radical, es inalcanzable para este catalogo: el dominio los excluye (635 estructuras de train, 0.23%). No es medible en el test oculto.',
       evidence='counts_coconut_structures.json: train_cache.counters.charge_or_radical'),
]

HYPOTHESES = {
 'H1_cobertura_artificial': 'CONFIRMADA', 'H2_insercion_respuesta': 'REFUTADA',
 'H3_filtro_formula_gold': 'PARCIAL: no en recuperacion, si como preseleccion de consultas',
 'H4_multiplicidad_alias': 'PARCIAL: regla declarada, marginal en el panel', 'H5_tautomeros_clave': 'REFUTADA',
 'H6_sales_cargas': 'PARCIAL', 'H7_masa_catalogo': 'REFUTADA para R35, defecto latente de COCONUT',
 'H8_constantes_aducto': 'REFUTADA', 'H9_ppm_precursor_vs_neutra': 'REFUTADA',
 'H10_float32': 'REFUTADA a >=5 ppm', 'H11_precursor_vs_teorico': 'CONFIRMADA en el corpus, NO en timsTOF',
 'H12_dos_vistas': 'REFUTADA', 'H13_polaridad': 'REFUTADA como riesgo de recuperacion',
 'H14_coconut_incompleto': 'REFUTADA', 'H15_coconut_con_alias_de_train': 'REFUTADA',
 'H16_exclusiones_dominio': 'PARCIAL', 'H17_licencias_y_nist': 'CONFORME',
 'H18_pubchem_local_reproducible': 'CONFIRMADA', 'H19_morgan4096_no_intercambiable': 'CONFIRMADA',
 'P1_recall_alto_por_construccion': 'ACERTADA', 'P2_pool_mucho_mayor': 'ACERTADA Y CUANTIFICADA',
 'P3_P4_lecturas_de_resultados_R35': 'PENDIENTES: no se leyeron resultados de R35',
}

RECOMMENDATION = dict(
  stage1=dict(name='Descomposicion de la perdida sobre los propios archivos de R35',
    compute='CPU, sin GPU, sin volver a puntuar: retrieval.score guarda todas las identidades y puntajes por consulta',
    partition=['respuesta ausente del catalogo', 'presente pero fuera de ventana',
               'en ventana, superada solo por candidatas de su misma formula',
               'en ventana, superada por al menos una candidata de otra formula'],
    paired_contrast='MRR@25 pretrained menos scratch calculado dos veces sobre el mismo conjunto de ventana: completo y restringido a la formula verdadera (la formula como particion diagnostica a posteriori, nunca como entrada)',
    gate_isomeros='si el delta completo excluye 0 a favor y las perdidas por otra formula son menos del 20% de las perdidas en ventana, el cuello es el isomero y procede el especialista',
    gate_formula='si el delta completo cubre 0 mientras el restringido excluye 0, la senal de R34 no sobrevive a la recuperacion abierta y el siguiente cambio es un canal de plausibilidad de composicion construido con las cabezas de 105 propiedades (12 conteos de elementos) ya entrenadas',
    stop='si ausencia de catalogo mas fuera de ventana supera el 5% en el catalogo union, revisar datos antes de interpretar cualquier delta; prediccion propia: 0 y 1 consulta'),
  data_fixes=['tratar precursor_error_ppm nulo como rechazo o recomputar la masa (4286 filas del corpus, 3 vistas del panel)',
              'excluir del catalogo los SMILES con isotopo explicito (189 filas aceptadas)'],
  do_not_stop_r35='los dos defectos afectan a 1 consulta de 4096 y a 189 representaciones de 991799',
  stage2=dict(name='Aporte pareado sobre 0.479 en el panel E180-H',
    condition='solo si la etapa 1 pasa su gate',
    panel='enveda-180 interseccion validacion de Sanpier interseccion fold de identidad k, 3574-3771 identidades por fold, todas timsTOF (research/claude_parallel_r25_validation/)',
    design='misma lista de candidatas en todos los brazos, construida una vez por masa y aducto sobre el catalogo congelado de R35; identidad enmascarada en la biblioteca por clave, inchikey14, identity_group y SMILES; checkpoints publicos retenidos donde existen',
    arms=['base sola', 'base + canal R34', 'base + control de adquisicion', 'base + canal R34 con espectros permutados'],
    ci='bootstrap por scaffold_group'),
  not_recommended=['invertir en robustez de la ventana de masa: el instrumento del test es timsTOF y su anotacion es limpia a 10 ppm',
                   'usar el brazo COCONUT-solo como evidencia de estructuras no vistas: sus 218 identidades de desarrollo estan tambien en train',
                   'tratar la cobertura de ventana como un resultado: esta preseleccionada'])


def main():
    out = dict(generated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
               author='Claude, revisor paralelo (auditoria de un agente, no revision externa independiente)',
               assignment='research/CLAUDE_PARALELO_R35_CATALOGO.txt',
               scope=dict(read_only_project=True, writes_only_in='research/claude_parallel_r35_catalogue_audit/',
                          cpu_threads=1, gpu=False, kaggle=False, downloads=False,
                          r35_results_read=False, sealed_reserves_read=False,
                          hypotheses_registered_before_reading_r35='HIPOTESIS_PREVIAS.txt'))
    out['sources_local'] = {}
    for rel in SOURCES_LOCAL:
        p = ROOT / rel
        out['sources_local'][rel] = dict(bytes=p.stat().st_size, sha256=sha(p)) if p.exists() else dict(missing=True)
    out['sources_local_not_rehashed'] = HUGE
    out['sources_public'] = [
        dict(url='https://coconut.naturalproducts.net/stats', consulted='2026-11-03',
             fact='Unique Molecules 738795; Total Collections 71; Revoked Molecules 38869 (5%)'),
        dict(url='https://coconut.naturalproducts.net/download', consulted='2026-11-03',
             fact='la version servida es 11-2026 (coconut_csv_lite-11-2026.zip, 191 MB); la pagina declara CC0 sin atribucion requerida'),
        dict(url='https://steinbeck-lab.github.io/coconut/license.html', consulted='2026-11-03',
             fact='datos CC BY 4.0 con atribucion, codigo MIT'),
    ]
    out['claims'] = CLAIMS
    out['hypothesis_verdicts'] = HYPOTHESES
    out['recommendation'] = RECOMMENDATION
    counts = {}
    for name in ('counts_coconut_structures.json', 'counts_train_precursor.json', 'counts_development_coverage.json',
                 'counts_window_recovery.json', 'counts_filter_gaps.json', 'counts_pubchem_local.json'):
        p = HERE / name
        counts[name] = dict(sha256=sha(p), bytes=p.stat().st_size, content=load(name))
    out['counts'] = counts
    out['scripts'] = {p.name: dict(bytes=p.stat().st_size, sha256=sha(p)) for p in sorted(HERE.glob('*.py'))}
    out['outputs'] = {p.name: dict(bytes=p.stat().st_size, sha256=sha(p))
                      for p in sorted(HERE.glob('*.parquet'))}
    (HERE / 'EVIDENCIA.json').write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float), encoding='utf8')
    print('EVIDENCIA.json', (HERE / 'EVIDENCIA.json').stat().st_size, 'bytes;', len(CLAIMS), 'claims;',
          len(out['sources_local']), 'local sources')


if __name__ == '__main__':
    main()
