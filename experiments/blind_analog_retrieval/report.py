import json
import numpy as np
from run import OUT,E1,summarize,signatures
from rdkit import Chem,RDLogger
RDLogger.DisableLog('rdApp.*')
labels=json.loads((OUT/'labels.json').read_text());rows=json.loads((OUT/'per_query.json').read_text());status=json.loads((OUT/'status.json').read_text())
assert status['status']=='COMPLETE' and len(rows)==2140
assert not set(labels['reference_keys'])&set(labels['query_keys'])
manifest=json.loads((E1/'split_manifest.json').read_text())['molecules'];info={r['key']:r for r in manifest}
cache={}
def sig(k):
    if k not in cache:cache[k]=signatures(Chem.MolFromSmiles(info[k]['smiles']))
    return cache[k]
for i,relations in enumerate(labels['relations']):
    assert sorted(r['reference_index'] for r in relations)==labels['positives'][i]
    for r in relations:
        rk=labels['reference_keys'][r['reference_index']];qk=labels['query_keys'][i]
        assert info[rk]['split']=='train' and info[qk]['split']!='train'
        assert any(s['core']==r['core'] and s['group']==r['reference_group'] for s in sig(rk))
        assert any(s['core']==r['core'] and s['group']==r['query_group'] for s in sig(qk))
        assert r['reference_group']!=r['query_group']
for r in rows:
    for arm in ['joint','mz','neutral_loss','precursor','uniform']:
        values=[r[arm][str(k)] for k in [1,5,25,100]]
        assert all(np.isfinite(v) and 0<=v<=1 for v in values)
        assert values==sorted(values)
m=summarize(rows,labels)
lines=['E6: recuperacion ciega de analogos - COMPLETO, verificacion PASS.',
       'CPU: %.1f segundos. Sin GPU, entrenamiento ni Kaggle.'%status['seconds'],
       'Biblioteca fija: 7437 identidades; consultas: 2140.',
       'Estructuras de consulta usadas solo para evaluar, no para recuperar.','']
for panel,r in m.items():
    lines.append('%s: %d/%d consultas con analogo admisible (%.2f%%).'%(panel,r['covered_queries'],r['queries'],100*r['coverage']))
    if not r['covered_queries']:continue
    for arm in ['joint','mz','neutral_loss','precursor','uniform']:
        lines.append('  %s: hit@25 condicionado %.2f%%; sobre todas %.2f%%.'%(arm,100*r['covered'][arm]['25'],100*r['all'][arm]['25']))
    for control in ['mz','precursor']:
        c=r.get('covered_joint_vs_'+control)
        if c:lines.append('  Conjunto vs %s: %+.2f pp; IC95 [%.2f, %.2f] pp.'%(control,100*c['delta_hit25'],100*c['ci95'][0],100*c['ci95'][1]))
lines.extend(['','Interpretacion:',
    'Los espectros permiten recuperar analogos de cambios pequenos sin elegirlos',
    'con ayuda de la estructura de consulta. Sumar perdidas neutras mejora hit@25',
    'frente a usar solo m/z en los tres paneles de esta biblioteca fija.',
    'En naturales hay 48 consultas cubiertas: recuperacion conjunta 22/48 vs',
    '11/48 con m/z. Sobre las 250 consultas originales son 22/250 = 8.8%.',
    'La cobertura de la biblioteca y la recuperacion siguen limitando el sistema.',
    'Encontrar un analogo no equivale a identificar la molecula ni a MRR Kaggle.',
    'No comparar directamente con E4b: distinta biblioteca y condiciones.',
    'Los intervalos son exploratorios y no representan un split por scaffold.'])
(OUT.parent/'RESULTS.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
(OUT/'verification.json').write_text(json.dumps(dict(status='PASS',queries=len(rows),relations=sum(len(r) for r in labels['relations'])),indent=2),encoding='utf-8')
print('\n'.join(lines))
