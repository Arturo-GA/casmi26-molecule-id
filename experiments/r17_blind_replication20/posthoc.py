"""Descriptive analysis AFTER unblinding. Never changes frozen predictions."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import hashlib,json,statistics
from datetime import datetime,timezone
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import Descriptors
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
e=read(HERE/'evaluation.json');old=read(ROOT/'experiments/r16_blind_expert20/evaluation.json')
cases={c['case_id']:c for c in read(HERE/'phase_A_cases.json')}
assert read(HERE/'audit.json')['status']=='PASS'
for phase in ('A','B'):assert sha(HERE/f'predictions_{phase}.json')==read(HERE/f'freeze_{phase}.json')['predictions_sha256']
assert not ({r['true_key'] for r in e['cases']}&{r['true_key'] for r in old['cases']})
AD={'[M+H]+':1.007276466621,'[M-H]-':-1.007276466621,'[M+Na]+':22.989218,'[M+NH4]+':18.033823}
catalogue=read(ROOT/'experiments/r6_multiview_transfer_gpu/upload/molecules.json')
missing=[]
for r in e['cases']:
    if r['truth_in_pool']:continue
    allmatches=[m for m in catalogue if m['key']==r['true_key']]
    neutral=statistics.median(v['precursor_mz']-AD[v['adduct']] for v in cases[r['case_id']]['raw_views'])
    exact=Descriptors.ExactMolWt(Chem.MolFromSmiles(r['true_smiles']))
    lo,hi=neutral*(1-1e-5),neutral*(1+1e-5)
    missing.append(dict(case_id=r['case_id'],truth_in_original_catalogue=bool(allmatches),observed_neutral_mass=neutral,
        true_exact_mass=exact,observed_minus_true_ppm=(neutral-exact)/exact*1e6,
        candidate_mass_interval=[lo,hi],candidate_window_ppm=10,
        true_catalogue_masses=[m['mass'] for m in allmatches],inside_mass_window=any(lo<=m['mass']<hi for m in allmatches),
        conclusion='Correct structure exists in the original catalogue but fails the fixed observed-mass retrieval window. Retained as a failure in all denominators; no post-hoc pool widening or reranking.'))
assert len(missing)==1 and missing[0]['truth_in_original_catalogue'] and not missing[0]['inside_mass_window']
pooled={}
for method in e['metrics']:
    r=old['metrics'][method];s=e['metrics'][method];n=r['n']+s['n']
    pooled[method]=dict(n=n,correct_top1=r['correct_top1']+s['correct_top1'],correct_top3=r['correct_top3']+s['correct_top3'],
        accuracy_top1=(r['correct_top1']+s['correct_top1'])/n,mrr25=(r['mrr25']*r['n']+s['mrr25']*s['n'])/n)
labels={
'B21':('Molécula policíclica con azufre, ausente de la lista','La estructura correcta estaba en el catálogo grande, pero su error de masa respecto al precursor observado supera la ventana fija de 10 ppm. Ningún método de reordenación podía elegirla. Mi hipótesis oxigenada era incorrecta y no se le concede crédito por semejanza.','recuperacion'),
'B22':('Indol unido a un esqueleto terpénico','Identifiqué la clase indólica y dejé la correcta segunda; fallé la posición del doble enlace del terpeno. El desempate C03/C04 ya estaba declarado arbitrario antes de abrir respuestas.','isomeria'),
'B23':('Glucósido de un esqueleto policíclico oxigenado','La correcta era C04 y quedó tercera. La explicación tentativa de ésteres aromáticos era incorrecta. Los picos anómalos y la ausencia de productos interpretables justificaban la abstención, pero no permiten diagnosticar por sí solos la causa técnica.','calidad'),
'B24':('Heteroaromático fluorado con sulfoximina','La pérdida compartida entre polaridades y el grupo fluorado apoyaron la correcta C01 frente al ranking principal. También acertó la cobertura automática; esto no demuestra ganancia manual adicional sobre ese control.','acierto'),
'B25':('Bisfenol con dos grupos bifenilo','La pareja fragmento/pérdida complementaria favoreció correctamente C15. La cobertura automática también lo eligió: es evidencia útil para interpretar y proteger una predicción, no una mejora exclusiva de la revisión manual.','acierto'),
'B26':('Alcaloide policíclico nitrogenado y oxigenado','A corrigió al control de cobertura: C03 pasó del cuarto al primer puesto. El precursor y varias fórmulas de productos daban apoyo coherente pese a la baja cobertura de dos cortes. La semilla principal ya lo acertaba; el aporte adicional es frente al control químico simple.','acierto'),
'B27':('Dos núcleos aromáticos nitrogenados y un grupo fluorado','A corrigió al control de cobertura, que elegía una estructura sin nitrógeno. Los errores sub-mDa y las dos mitades complementarias favorecieron C05. Es el ejemplo nuevo más claro de que contar coincidencias en una ventana amplia puede preferir una fórmula equivocada.','acierto'),
'B28':('Fosfato con dos fenilos y una cadena alquílica','La trayectoria con energía y la pérdida C10H20 identificaron C08. Todos los modelos y la cobertura lo acertaron; la explicación aporta trazabilidad pero no un acierto extra en este caso.','acierto'),
'B29':('Bisguanidina aromática clorada','La clase funcional era correcta, pero C05 quedó segunda y elegí el regioisómero C03. El modelo principal sí elegía C05. Las pérdidas de amoníaco no resuelven por sí solas la posición de los cloros.','isomeria'),
'B30':('Glucósido con hexosa y pentosa','La pérdida conjunta de azúcares y los productos 197/179 sostuvieron C01 a pesar del desacuerdo de las redes. La cobertura simple también acertó. Persisten productos no explicados; acertar la estructura no valida cada señal del espectro.','acierto'),
'B31':('Amida de una lactama y un heteroaromático bromado','El cambio asistido C02 -> C09 corrigió el error. La química había reducido el problema a tres amidas de composición similar, pero no distinguía su anillo. El modelo ayudó en el desempate; sigue siendo una sola observación.','acierto'),
'B32':('Aromático con grupos nitro y ácido sulfónico','C05 fue correcta por el conjunto de pérdidas y productos de azufre. Coincidieron la cobertura y las tres semillas. No se interpreta este acuerdo como una probabilidad calibrada.','acierto'),
'B33':('Benzamida halogenada unida a una lactama','La correcta C12 pasó de tercera a segunda, pero la asistencia eligió C11. Se acertó la mitad halogenada y se falló su colocación exacta. Es una limitación de resolución estructural, no una identificación completa.','isomeria'),
'B34':('Glucósido de un ácido con anillo ciclopentanona','C19 era la respuesta: A la dejó tercera y B séptima. La unanimidad de las redes favoreció una estructura incorrecta. Las masas y el aducto amonio no sostuvieron una explicación válida; aquí seguir el modelo empeoró el ranking aunque ambas primeras opciones ya eran erróneas.','calidad'),
'B35':('Amida de heterociclo y tetrahydroquinolina bromada','La correcta C06 quedó tercera en A y segunda en B. La mejora no alcanzó el primer puesto: C17 comparte la mitad bromada pero cambia el heterociclo y su conexión al carbonilo. El patrón 226/198 no era único.','isomeria'),
'B36':('Terpenoide policíclico esterificado','Fallaron todos los métodos: C12 quedó en el puesto 19 en A/B. Mi interpretación tentativa nitrogenada fue incorrecta. Las vistas no daban una explicación coherente y la respuesta requería tratar fragmentación compleja y calidad de adquisición. La causa exacta de las señales anómalas no se ha comprobado.','calidad'),
'B37':('Amida bromopiridínica con ciclopropilo y alcoholes','A acertó C06, pero B lo cambió por C29 y lo dejó segundo. Es un acierto estropeado por seguir el voto de dos redes; el balance de las dos mitades era compartido. Conviene investigar cuándo conservar evidencia química frente a un desempate aprendido.','isomeria'),
'B38':('Amida terciaria con aminas cíclicas','B corrigió C01 -> C04 siguiendo dos semillas, aun sin una explicación satisfactoria de los productos. Es un acierto asistido real, pero no prueba que hayamos resuelto la química del espectro; la abstención de interpretación sigue justificada.','acierto'),
'B39':('Diéster cafeoilo de ácido tartárico','C04 fue correcta. Distinguir 162.032 de 162.053 evitó confundir un residuo cafeoilo con una hexosa. La cobertura simple ya acertaba; hay que medir en un panel mayor si esa distinción añade señal al baseline completo.','acierto'),
'B40':('Amida con metilpiperidina, diazepano y fenildiazina','C12 explica las dos mitades y la pérdida de NH3 del producto 255.161. A/B y cobertura acertaron, mientras la semilla principal prefería C01. Las rutas propuestas son hipótesis consistentes, no mecanismos experimentales demostrados.','acierto')
}
postcases={bid:dict(type=v[0],lesson=v[1],group=v[2]) for bid,v in labels.items()}
view_count=sum(len(c['views']) for c in cases.values())
unknown_ce=sum(v['energy_ev'] is None for c in cases.values() for v in c['views'])
peak_truncated=sum(v['peak_count']==128 for c in cases.values() for v in c['views'])
assisted_failures={}
for r in e['cases']:
    if not r['methods']['B']['top1']:assisted_failures.setdefault(postcases[r['case_id']]['group'],[]).append(r['case_id'])
pooled_comp={}
for name in e['comparisons']:
    oc=old['comparisons'][name];nc=e['comparisons'][name]
    pooled_comp[name]=dict(corrected=oc['corrected']+nc['corrected'],damaged=oc['damaged']+nc['damaged'],net_top1=oc['net_top1']+nc['net_top1'])
out=dict(utc=datetime.now(timezone.utc).isoformat(),scope='POST-HOC interpretation; no frozen predictions, scores, candidate pools or protocol changed.',
    cases=postcases,missing_candidate_diagnostics=missing,pooled40_descriptive=pooled,pooled40_comparisons=pooled_comp,
    secondary_summary=dict(cases=20,candidate_rows=sum(len(c['candidates']) for c in cases.values()),views=view_count,encoder_unknown_energy_views=unknown_ce,
        views_at_128_peak_cap=peak_truncated,assisted_top1_error_groups=assisted_failures),
    limitations=['Both batches selected for model ambiguity, not random estimates of hidden competition test performance.',
        'Same assistant after exposure to R16 lessons: prospective replication of procedure, not a new independent analyst.',
        'The complete public MIDX0.479 baseline was not run. Local r10_baseline_0479.csv is only the packer adapter with mass-retrieved candidates.',
        'Five pooled A-versus-coverage top1 corrections include the explicitly arbitrary successful R16 B19 tie; at most four have additional chemical hypotheses.',
        'Qualitative high confidence was correct in 15/15 pooled A cases, but this selected sample cannot calibrate a 100% probability.',
        'Procedural file chronology and integrity, not cryptographic proof that an analyst could not access labels.',
        'Molecular classification and mechanism discussion are retrospective interpretation, not independently measured taxonomy or validated mechanisms.'])
(HERE/'posthoc_analysis.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:out[k] for k in ('missing_candidate_diagnostics','pooled40_descriptive','secondary_summary')},ensure_ascii=False,indent=2))
