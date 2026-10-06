import json,hashlib
from pathlib import Path
from rdkit import Chem,RDLogger
from rdkit.Chem import rdMolDescriptors
from run import OUT,summary

RDLogger.DisableLog('rdApp.*')
rows=json.loads((OUT/'per_query.json').read_text());candidates=json.loads((OUT/'candidates.json').read_text())
status=json.loads((OUT/'status.json').read_text());assert status['status']=='COMPLETE'
assert len(rows)==status['pairs']
for r in rows:
    pool=candidates[r['panel']+':'+r['query']]
    assert len(pool)==r['candidates']==len({v['key'] for v in pool})
    assert r['truth_generated']==(r['query'] in {v['key'] for v in pool})
    for v in pool:
        m=Chem.MolFromSmiles(v['smiles']);assert m is not None
        assert rdMolDescriptors.CalcMolFormula(m)==r['formula']
        assert Chem.MolToInchiKey(m).split('-')[0]==v['key']
    for arm in ['spectra','uniform','shuffled']:
        for value in r[arm].values():assert 0<=value<=1
metrics=summary(rows)
lines=['E5 - generacion dirigida: COMPLETO; verificacion PASS.','',
    'Ejecucion CPU: %.3f segundos, reutilizando pares y espectros E4b.'%status['seconds'],
    'No incluye preparacion del codigo. Sin entrenamiento, GPU ni Kaggle.',
    'Se aporta formula verdadera y un analogo adecuado; no se aporta el sitio.',
    'La generacion encontro el objetivo en %d/%d pares.'%(sum(r['truth_generated'] for r in rows),len(rows)),
    'Esto verifica el generador para cambios conocidos de un atomo terminal;',
    'NO es cobertura de moleculas arbitrarias desconocidas.','']
for panel,panels in metrics.items():
    for split,r in panels.items():
        lines.append('%s / %s: %d pares.'%(panel,split,r['n']))
        if not r['n']:continue
        lines.append('  Un candidato: %d; varios candidatos: %d; maximo: %d.'%(r['single_candidate'],r['ambiguous_queries'],r['max_candidates']))
        a=r['ambiguous']
        if a['n']:
            lines.append('  SOLO ambiguos, top1: espectros %.2f%%; azar %.2f%%; control %.2f%%.'%(100*a['spectra']['top1'],100*a['uniform']['top1'],100*a['shuffled']['top1']))
            lines.append('  SOLO ambiguos, MRR25: espectros %.4f; azar %.4f; control %.4f.'%(a['spectra']['mrr25'],a['uniform']['mrr25'],a['shuffled']['mrr25']))
        lines.append('  Muestra ambigua insuficiente para afirmar generalizacion.')
lines.extend(['','Conclusion:',
    'En strict/evaluation, 13 de 15 consultas quedan resueltas por formula y',
    'analogo antes de usar los espectros. Los dos casos ambiguos quedan bien',
    'ordenados, pero dos casos no justifican una afirmacion de rendimiento.',
    'El 100% total de este panel seria enganoso como indicador de CASMI.',
    'En strict/validation solo hay seis casos ambiguos. Entre fuentes no hay',
    'evidencia adicional robusta; np_eval sigue sin cobertura.',
    'Este E5 reutiliza E4b: no constituye una replicacion independiente.',
    '',
    'Orientacion:',
    'La generacion de cambios pequenos desde analogos es implementable y barata.',
    'La limitacion principal ahora es cobertura y dificultad del benchmark,',
    'no capacidad de GPU. Antes de entrenar un modelo grande, ampliar a cambios',
    'de grupos pequenos y evaluar casos con muchos isomeros posibles, ademas',
    'de recuperar analogos sin usar la estructura verdadera de la consulta.',
    'La prediccion de motivos E1/E2 sigue siendo la senal mas amplia disponible.',
    'No se ha medido una mejora del baseline publico ni del leaderboard.'])
(OUT.parent/'RESULTS.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
verification=dict(status='PASS',pairs=len(rows),candidates=sum(len(v) for v in candidates.values()),files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [OUT.parent/'run.py',OUT.parent/'PROTOCOL.txt',OUT/'metrics.json',OUT/'candidates.json']})
(OUT/'verification.json').write_text(json.dumps(verification,indent=2),encoding='utf-8')
print('\n'.join(lines))
