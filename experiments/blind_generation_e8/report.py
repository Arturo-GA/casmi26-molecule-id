"""Independent saved-output checks and a concise E8 interpretation."""
import json,hashlib
from collections import Counter
from pathlib import Path
import numpy as np
from rdkit import Chem,RDLogger
from rdkit.Chem import Descriptors
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).parent;OUT=HERE/'results'
RDLogger.DisableLog('rdApp.*')
status=json.loads((OUT/'status.json').read_text());assert status['status']=='COMPLETE'
rows=json.loads((OUT/'per_query.json').read_text());metrics=json.loads((OUT/'metrics.json').read_text());masses=json.loads((OUT/'observed_masses.json').read_text())
assert len(rows)==2140 and len({r['query'] for r in rows})==2140
lookup={r['query']:r for r in rows};seen=set();checked=0
with (OUT/'predictions.jsonl').open(encoding='utf-8') as stream:
    for line in stream:
        record=json.loads(line);key=record['query'];arm=record['arm'];pool=record['candidates'];scores=[p['score'] for p in pool]
        assert (key,arm) not in seen;seen.add((key,arm))
        assert len(pool)<=25 and len({p['key'] for p in pool})==len(pool)
        assert scores==sorted(scores,reverse=True)
        for p in pool:
            m=Chem.MolFromSmiles(p['smiles']);assert m is not None
            assert Chem.MolToInchiKey(m).split('-')[0]==p['key']
            assert abs(Descriptors.ExactMolWt(m)-masses[key]['mass'])<=masses[key]['mass']*10e-6+1e-8
            checked+=1
        if lookup[key][arm]['candidates']<=25:
            assert lookup[key][arm]['truth_generated']==(key in {p['key'] for p in pool})
assert len(seen)==4280
for r in rows:
    if r['split']=='np_eval':assert all(s['source']=='enveda-np-examples' for s in masses[r['query']]['rows'])
    for arm in ['joint','mz']:
        for metric in ['top1','top25','mrr25','uniform_top1','uniform_mrr25']:
            assert np.isfinite(r[arm][metric]) and 0<=r[arm][metric]<=1
        assert r[arm]['top1']<=r[arm]['mrr25']<=r[arm]['top25']+1e-12
initial=json.loads((OUT/'initial_attempt.json').read_text())
lines=['E8: generacion ciega con masa observada - COMPLETO, verificacion PASS.','',
       'Ejecucion final CPU con caches: %.1f segundos (%.1f min).'%(status['seconds'],status['seconds']/60),
       'Intento inicial detenido: %.1f segundos; total de ambas ejecuciones: %.1f min, sin preparacion externa.'%(initial['elapsed_seconds'],(initial['elapsed_seconds']+status['seconds'])/60),
       'Se normalizan solo los 100 productos mejor puntuados, igual que E7.',
       'Limite aplicado por coste antes de revisar aciertos; intento inicial conservado.',
       'Sin GPU, nuevos envios ni cambios a E7. Biblioteca: 7437 referencias.',
       'Consultas: 2140; no se proporcionaron formula, estructura ni analogo correcto.',
       'Cada brazo recupera top25 referencias y genera cambios con masa <=10ppm.',
       'Se evalua solo el canal de generacion, sin candidatos base ni COCONUT.','']
for panel,r in metrics.items():
    lines.append('%s: n=%d, masa observada dentro de 10ppm en %d, fallback de aducto en %d.'%(panel,r['n'],r['mass_within_10ppm'],r['mass_fallback']))
    for arm in ['joint','mz']:
        v=r[arm]
        lines.append('  %s: verdad generada %d/%d; top1 %.3f%%; top25 %.3f%%; MRR25 %.6f.'%(arm,v['generated_truth'],r['n'],100*v['top1'],100*v['top25'],v['mrr25']))
        lines.append('    MRR25 al ordenar uniformemente el mismo pool: %.6f; sin candidatos: %d; mediana candidatos: %.1f.'%(v['uniform_mrr25'],v['no_candidates'],v['median_candidates']))
    c=r['joint_minus_mz_mrr25'];lines.append('  Diferencia MRR25 conjunta - m/z: %+.6f; IC95 [%.6f, %.6f].'%(c['delta'],c['ci95'][0],c['ci95'][1]))
lines.extend(['','Interpretacion:',
    'Ahora el acierto exige identidad de estructura completa, no solo un analogo.',
    'La masa se infiere de observaciones y no se corrige con etiquetas verdaderas.',
    'Los fallos de cobertura y de generacion cuentan en el denominador completo.',
    'Este MRR no es comparable directamente con 0.230 de Kaggle: distinta biblioteca,',
    'otra busqueda, consultas reservadas y ausencia de los candidatos del baseline.',
    'El analisis reutiliza los paneles anteriores y sus intervalos son exploratorios;',
    'no es una replicacion externa independiente ni una validacion por scaffold.',
    'Consultar submission_ledger.json de E7 para el estado de la submission separada.'])
(HERE/'RESULTS.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
save=dict(status='PASS',queries=len(rows),prediction_rows=len(seen),candidate_structures_checked=checked,e7_kernel_sha256=status['e7_kernel_sha256'],metrics_sha256=hashlib.sha256((OUT/'metrics.json').read_bytes()).hexdigest())
(OUT/'verification.json').write_text(json.dumps(save,indent=2),encoding='utf-8')
print('\n'.join(lines))
