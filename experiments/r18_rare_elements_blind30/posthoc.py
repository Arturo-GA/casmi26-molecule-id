"""Diagnostic summaries after both predictions were frozen and evaluated."""
from common import *
import statistics
from datetime import datetime,timezone
from rdkit import Chem
from rdkit.Chem import Descriptors

e=read(HERE/'evaluation.json');assert read(HERE/'audit.json')['status']=='PASS'
cases={c['case_id']:c for c in read(HERE/'phase_A_cases.json')}
for phase in ('A','B'):
    assert sha(HERE/f'predictions_{phase}.json')==read(HERE/f'freeze_{phase}.json')['predictions_sha256']
catalogue=read(ROOT/'experiments/r6_multiview_transfer_gpu/upload/molecules.json')
bykey=collections.defaultdict(list)
for m in catalogue:bykey[m['key']].append(m)
missing=[]
for r in e['cases']:
    if r['truth_in_pool']:continue
    neutral=statistics.median(v['precursor_mz']-AD[v['adduct']] for v in cases[r['case_id']]['raw_views'])
    exact=Descriptors.ExactMolWt(Chem.MolFromSmiles(r['true_smiles']))
    lo,hi=neutral*(1-1e-5),neutral*(1+1e-5)
    error=neutral-exact
    reason='Redondeo del precursor compatible con el desfase; no demostrado como causa única.' if r['case_id']=='E08' else 'Desfase de masa mayor que la ventana fija; causa instrumental o de anotación no establecida.'
    if abs(error+18.010564684)<.003:reason='Diferencia compatible con pérdida de H2O: posible ion deshidratado anotado como [M+H]+. Hipótesis post-hoc, sin corregir el resultado.'
    missing.append(dict(case_id=r['case_id'],element=r['assigned_element'],truth_in_original_catalogue=bool(bykey[r['true_key']]),observed_neutral_mass=neutral,true_exact_mass=exact,
        observed_minus_true_Da=error,observed_minus_true_ppm=error/exact*1e6,candidate_mass_interval=[lo,hi],window_ppm=10,
        true_catalogue_masses=[m['mass'] for m in bykey[r['true_key']]],inside_window=any(lo<=m['mass']<hi for m in bykey[r['true_key']]),
        diagnosis=reason,kept_as_failure=True))
assert len(missing)==3 and all(m['truth_in_original_catalogue'] and not m['inside_window'] for m in missing)

def summary(rows):
    return dict(n=len(rows),truth_in_pool=sum(r['truth_in_pool'] for r in rows),methods={name:dict(top1=sum(r['methods'][name]['top1'] for r in rows),top3=sum(r['methods'][name]['top3'] for r in rows),mrr25=statistics.mean(r['methods'][name]['mrr25'] for r in rows)) for name in e['metrics']})
per_element={el:summary([r for r in e['cases'] if r['assigned_element']==el]) for el in TARGET}
novelty={kind:summary([r for r in e['cases'] if r['novelty']==kind]) for kind in ('strict','new_formula')}
source={src:summary([r for r in e['cases'] if r['source']==src]) for src in sorted({r['source'] for r in e['cases']})}

# Exposure inventory: possible training negatives are not an actual sampled exposure log.
r6=ROOT/'experiments/r6_multiview_transfer_gpu/upload';panel=read(r6/'panel.json')
trainids=[i for i,r in enumerate(panel) if r['split']=='train'];train=[panel[i] for i in trainids]
with np.load(r6/'arrays.npz') as z:
    offsets=z['offsets'];cids=z['cand_ids']
    negative=set()
    for qi in trainids:
        negative.update(int(j) for j in cids[offsets[qi]:offsets[qi+1]] if catalogue[int(j)]['key']!=panel[qi]['key'])
negativekeys={catalogue[i]['key'] for i in negative}
ext=read(ROOT/'experiments/r13_molecular_families_local_gpu/input_external/identities.json')
familytrain=[r for r in ext if r['split']=='family_train']
support={el:dict(R6_positive_queries=sum(el in elements(r['formula']) for r in train),
    R6_unique_eligible_negative_structures=sum(el in elements(catalogue[i]['formula']) for i in negative),
    R13_family_train_structures=sum(el in elements(r['formula']) for r in familytrain)) for el in TARGET}
assert all(v['R6_positive_queries']==0 for v in support.values())
support_info=dict(counts=support,R6_train_n=len(train),R6_unique_eligible_negatives=len(negative),R13_family_train_n=len(familytrain),
    R18_identities_in_R6_eligible_negative_pools=sum(r['true_key'] in negativekeys for r in e['cases']),
    caveat='Negative counts describe eligible candidate pools, not sampled batch exposure. Family heads use external supervision; zero R6 positive queries does not mean zero exposure by the whole system.')

labels={
'E01':('Yodofenilo unido a heterociclos','Ion I− más productos complementarios; la cobertura ya acertaba aunque las tres redes preferían el candidato sin I.'),
'E02':('Óxido de difenilfosfina','Fragmentos de fenilos y P, coherentes en instrumentos distintos; no añade acierto a la cobertura.'),
'E03':('Fosforamida cíclica clorada','Las vistas protonadas distinguieron las dos conectividades; la vista sodiada empataba.'),
'E04':('Silano aromático con cadena alquílica','La correcta C17 quedó quinta en A y sexta en B. Tenía el mejor ajuste de masa, pero los picos pequeños no daban evidencia estructural específica de Si. No se afirma que el espectro esté contaminado: la causa no quedó demostrada.'),
'E05':('Fosfonotioato aromático','La combinación de PS+ y varios productos fosforados favoreció la correcta; todos los modelos y la cobertura también acertaron.'),
'E06':('Derivado de trifenilfosfonio y nitroxilo','La serie que retiene P corrigió la primera semilla; cobertura y otras semillas ya acertaban.'),
'E07':('Yodoaromático con succinimida y aminoácido','I− resuelve composición frente al único rival bromado. Es un caso sencillo dentro de este catálogo.'),
'E08':('Heterociclo policíclico yodado','La respuesta no estaba en los tres candidatos. La falta de una explicación coherente quedó registrada antes de corregir; el precursor nominal 328.0 es compatible con pérdida de precisión por redondeo.'),
'E09':('Derivado esteroidal con aminoácido fosforilado','La pérdida de fosfato y los productos de ambas partes apoyaron la respuesta; todos los controles principales también acertaron.'),
'E10':('Nucleótido con base azufrada','La cobertura ya elegía C01. Conservarla frente a las tres redes evitó cambiar a una estructura clorada con coincidencias permisivas.'),
'E11':('Heterociclo yodado con dihidroxipropilo','La pérdida de la cadena oxigenada se repite en dos instrumentos; no se necesitó observar I libre.'),
'E12':('Desoxinucleótido con tres fosfatos','La primera opción fue correcta, pero la evidencia sobre identidad completa era débil y se había declarado abstención. No presentar este acierto como resolución demostrada de base y azúcar.'),
'E13':('Siloxano cíclico de seis unidades','Aporte adicional sobre cobertura: la respuesta pasó del puesto 5 al 1. Fórmulas exactas y diferencias repetidas de Si explican señales que el motor de dos cortes no captura bien.'),
'E14':('Fosfato de dos grupos bencilo','La cobertura ya acertaba. La pérdida de fosfato y el precursor protegieron la decisión frente a tres redes que preferían la alternativa sulfurada.'),
'E15':('Fosfato con anillo difluorado y triazoles','Secuencia de pérdida de fosfato y triazol coherente con los productos aromáticos; la cobertura también acertó.'),
'E16':('Heteroaromático yodado con diaminociclohexilo','Los fragmentos complementarios superan al rival que ajusta mejor el precursor; todos los modelos acertaron.'),
'E17':('Heteroaromático yodado con amino-carbamato','El grupo lateral ayuda a discriminar otro candidato yodado de igual fórmula; la incertidumbre química se mantuvo media.'),
'E18':('Pirazol yodado y clorado con hidrazida','La serie de la hidrazida y la amina cíclica coincide en ambas vistas; los modelos también acertaron.'),
'E19':('Heteroaromático yodado con isopropilamina','La pérdida de amina y los productos complementarios separan la estructura de los otros isóbaros.'),
'E20':('Heteroaromático yodado y fluorado con hidroxamato','Productos que pierden CO distinguen la estructura de un rival alifático con P y S.'),
'E21':('Diseleniuro con dos grupos aminoetilo','El único caso de Se fue correcto, pero se permitió el esqueleto acíclico ya visto. Se informa separado y no acredita generalización para Se.'),
'E22':('Policiclo yodado con ácido carboxílico','I− identifica composición; los productos positivos distinguen los dos yodados. La cobertura también acertaba, las redes no.'),
'E23':('Desoxinucleótido monofosforilado','La polaridad negativa contiene señales de P que deshacen coincidencias espurias de la vista positiva.'),
'E24':('Azaindol con piperazina y yodofenilo','La respuesta faltaba por desfase de masa fuera de ±10 ppm. La correcta sí contiene el núcleo que puede dar el producto cercano a 131; esa interpretación es posterior y no se concede crédito al ranking fallido.'),
'E25':('Siloxano cíclico de cinco unidades','Aporte adicional sobre cobertura: la respuesta pasó del puesto 19 al 1. La serie de masas exactas y unidades dimetilsiloxano es coherente. Es de la misma familia que E13, no dos familias independientes.'),
'E26':('Heterociclo con yodo, tiofeno y acetilo','Productos grandes que conservan I discriminan mejor que el pico ligero compartido.'),
'E27':('Boronado cíclico con amida de tiofeno','La respuesta faltaba: el precursor observado encaja aproximadamente con [M+H−H2O]+, aunque estaba etiquetado [M+H]+. Los productos de S observados eran compatibles con su tiofeno; esta explicación es posterior y no corrige el fallo.'),
'E28':('Heterociclo aromático de P y O','La diferencia de composición hasta el fragmento aromático respalda la respuesta; no demuestra un mecanismo de radicales.'),
'E29':('Policiclo lactónico con trimetilsililo','La combinación de ion trimetilsililo, fragmento grande y precursor evita depender de un posible ion de fondo. La cobertura ya acertaba.'),
'E30':('Boronado cíclico con amida aromática','BO2− y una serie que conserva B encajan mejor que el candidato de aminoazúcar. Es una señal clara pero solo un caso con B recuperado.')}
postcases={}
for r in e['cases']:
    bid=r['case_id'];c=cases[bid]
    postcases[bid]=dict(type=labels[bid][0],lesson=labels[bid][1],group='recuperacion' if not r['truth_in_pool'] else 'calidad' if not r['methods']['A']['top1'] else 'acierto',
        same_true_formula_candidates=sum(m['formula']==r['true_formula'] for m in c['candidates']),
        candidates_with_assigned_element=sum(r['assigned_element'] in elements(m['formula']) for m in c['candidates']),
        largest_candidate_count=r['candidate_count'],R6_eligible_negative=r['true_key'] in negativekeys)
complexity=dict(two_candidate_cases=sum(r['candidate_count']==2 for r in e['cases']),
    present_truth_with_single_same_formula_candidate=sum(r['truth_in_pool'] and postcases[r['case_id']]['same_true_formula_candidates']==1 for r in e['cases']),
    present_truth_with_same_formula_competitors=sum(r['truth_in_pool'] and postcases[r['case_id']]['same_true_formula_candidates']>1 for r in e['cases']),
    present_truth_only_one_candidate_with_assigned_element=sum(r['truth_in_pool'] and postcases[r['case_id']]['candidates_with_assigned_element']==1 for r in e['cases']),
    note='Known selection for rare elements could help narrow candidates. Per-case target was not supplied, but population prior cannot be blinded away; do not read 26/30 as hidden-test accuracy.')
# Post-hoc bias diagnostic, not a preregistered method or an adopted predictor.
# It intentionally exploits only the disclosed population prior (one of P/B/Si/Se/I).
prior_rows=[]
for r in e['cases']:
    c=cases[r['case_id']]
    rare=[m for m in c['candidates'] if elements(m['formula'])&set(TARGET)]
    def coverage(m):return sum(v['one_cut_intensity']+.6*v['two_cut_extra'] for v in m['chemical_evidence'])/len(m['chemical_evidence'])
    ordered=sorted(rare,key=lambda m:(-coverage(m),m['candidate_id']))
    winner=ordered[0]['candidate_id'] if ordered else None
    prior_rows.append(dict(case_id=r['case_id'],candidates_with_any_target_element=len(rare),prediction=winner,top1=winner in r['true_candidate_ids']))
prior_diagnostic=dict(designed_after_unblinding=True,purpose='Quantify advantage from knowing panel was selected for rare elements; not a deployable general-test model and not evidence of new chemical signal.',
    rule='Keep candidates with any P/B/Si/Se/I, choose best untrained chemical coverage; none if empty.',
    correct_top1=sum(r['top1'] for r in prior_rows),n=30,single_rare_candidate_cases=sum(r['candidates_with_any_target_element']==1 for r in prior_rows),
    no_rare_candidate_cases=sum(r['candidates_with_any_target_element']==0 for r in prior_rows),cases=prior_rows)
out=dict(utc=datetime.now(timezone.utc).isoformat(),scope='POST-HOC only: no reranking or pool modifications',per_element=per_element,novelty=novelty,source=source,
    missing_candidate_diagnostics=missing,training_exposure=support_info,candidate_difficulty=complexity,population_prior_diagnostic=prior_diagnostic,cases=postcases,
    secondary_summary=dict(views=sum(len(c['views']) for c in cases.values()),candidate_rows=sum(len(c['candidates']) for c in cases.values()),
        unknown_eV_views=sum(v['energy_ev'] is None for c in cases.values() for v in c['views']),views_at_128_cap=sum(v['peak_count']==128 for c in cases.values() for v in c['views'])),
    no_pooling_with_R16_R17=True,limits=['Diagnostic rare-element panel selected before inference, not the ambiguity-selected R16/R17 population.',
        'Known rare-element population and mostly unique true formulas reduce difficulty; no claim of unbiased human/LLM rare-element discovery.',
        'Two gains over coverage belong to one homologous cyclic-siloxane family; confirm on unseen families and a broader untouched panel.',
        'Zero R6 positive rare-element queries does not imply zero system exposure: negative candidate structures and R13 external family labels exist.',
        'No MIDX0.479 comparison, hidden-test estimate or medal probability. No models trained here.',
        'Confidence is qualitative; 23/23 high-confidence cases is not a calibrated 100% success probability.'])
save(HERE/'posthoc_analysis.json',out)
print(json.dumps({k:out[k] for k in ('missing_candidate_diagnostics','training_exposure','candidate_difficulty')},ensure_ascii=False,indent=2))
print(json.dumps({k:v for k,v in prior_diagnostic.items() if k!='cases'},ensure_ascii=False,indent=2))
