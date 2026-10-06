"""Verify outputs and produce the human-readable E4b report; no rerun."""
import json,hashlib
from pathlib import Path
from collections import Counter
import numpy as np
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize
from run import OUT,signatures

def main():
    catalog=json.loads((OUT/'catalog.json').read_text())
    pairs=json.loads((OUT/'pair_manifest.json').read_text())
    rows=json.loads((OUT/'per_query.json').read_text())
    metrics=json.loads((OUT/'metrics.json').read_text())
    status=json.loads((OUT/'status.json').read_text())
    assert status['status']=='COMPLETE'
    assert len(rows)==len(pairs)==status['pairs']
    assert not set(catalog['queries'])&set(catalog['references'])
    assert len({(r['panel'],r['query']) for r in rows})==len(rows)
    canon=rdMolStandardize.TautomerEnumerator()
    for key,r in catalog['references'].items():
        m=Chem.MolFromSmiles(r['smiles']);Chem.RemoveStereochemistry(m)
        assert Chem.MolToInchiKey(canon.Canonicalize(m)).split('-')[0]==key
    for r in rows:
        assert (r['query_source']==r['reference_source'])==(r['panel']=='strict')
        assert catalog['queries'][r['query']]['split']==r['split']
        if r['split']=='np_eval':assert r['query_source']=='enveda-np-examples'
        for field in ['top1','random_top1','shuffled_top1','terminal_top1','terminal_random_top1','terminal_shuffled_top1']:
            assert np.isfinite(r[field]) and 0<=r[field]<=1
        a=signatures(Chem.MolFromSmiles(catalog['references'][r['reference']]['smiles']))
        b=signatures(Chem.MolFromSmiles(catalog['queries'][r['query']]['smiles']))
        assert any(s['site']==r['site'] and s['rooted']==r['rooted'] for s in a)
        assert any(s['site']==r['query_site'] and s['rooted']==r['rooted'] for s in b)
    lines=['E4b: localizacion de cambios entre analogos - resultados','',
        'Estado: COMPLETO; verificacion de identidad, separacion y pares: PASS.',
        'Ejecucion CPU: %.1f segundos (no incluye preparacion del codigo).'%status['seconds_this_invocation'],
        'Sin GPU ni envio a Kaggle. No se entreno ningun modelo.',
        '',
        'Cobertura:',
        'Estructuras originales inspeccionadas: %d.'%catalog['stats']['raw_scanned'],
        'Consultas reservadas: %d.'%len(catalog['queries']),
        'Referencias estructurales encontradas: %d.'%len(catalog['references']),
        'Consultas con analogo estructural: %d.'%len({r['query'] for r in catalog['matches']}),
        'Pares espectrales evaluados: %d; consultas unicas: %d.'%(len(rows),len({r['query'] for r in rows})),
        '',
        'Metrica primaria: probabilidad de acertar el atomo terminal sustituido',
        'en el primer puesto; los empates se reparten uniformemente.',
        'No son porcentajes de identificacion de moleculas completas.',
        'Control: permutar etiquetas de picos desplazados/no desplazados.',
        'Paneles y subconjuntos se reportan separados; no sumar duplicados.','']
    for panel,panels in metrics.items():
        for split,v in panels.items():
            lines.append('%s / %s: n=%d'%(panel,split,v['n']))
            if not v['n']:lines.append('  Sin cobertura; no es una medida negativa de exactitud.');continue
            lines.append('  Top1 terminal: %.2f%%; azar: %.2f%%; control: %.2f%%.'%(100*v['terminal_top1'],100*v['terminal_random_top1'],100*v['terminal_shuffled_top1']))
            lines.append('  Consultas con picos desplazados anotados: %d/%d.'%(v['annotated_shifted_queries'],v['n']))
            lines.append('  Componentes independientes para bootstrap: %d.'%v['independent_components'])
            for control in ['terminal_random_top1','terminal_shuffled_top1']:
                key='terminal_top1_vs_'+control
                if key in v:
                    comparison=v[key]
                    lines.append('  Diferencia vs %s: %+.2f pp; IC95 agrupado [%.2f, %.2f] pp.'%(control,100*comparison['delta'],100*comparison['ci95'][0],100*comparison['ci95'][1]))
            if v['n']<30:lines.append('  DESCRIPTIVO: menos de 30 consultas; no respalda conclusion general.')
            if v['independent_components']<10:lines.append('  No se estima intervalo por escasez de componentes.')
    lines.extend(['','Interpretacion y limites:',
        'Se conoce la estructura de consulta para construir pares con cambio conocido.',
        'Este benchmark condiciona a haber encontrado un analogo adecuado; no mide',
        'busqueda ciega de analogos, generacion, ranking CASMI ni posibilidad de medalla.',
        'Se corrigio la comparacion de nucleos: ahora conserva la posicion de union.',
        'No combinar estos resultados con el piloto E4 previo de un solo par.',
        'La busqueda puede omitir representaciones tautomericas diferentes; no es',
        'un censo exhaustivo de todos los analogos quimicamente posibles.',
        'Anotacion de fragmentos aproximada, no validada como simulador fisico.',
        'No ajustar esta heuristica usando evaluation o np_eval.'])
    (OUT.parent/'RESULTS.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    checks=dict(status='PASS',pairs=len(rows),unique_queries=len({r['query'] for r in rows}),files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [OUT.parent/'run.py',OUT.parent/'PROTOCOL.txt',OUT/'pair_manifest.json',OUT/'metrics.json']})
    (OUT/'verification.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    print('\n'.join(lines))
if __name__=='__main__':main()
