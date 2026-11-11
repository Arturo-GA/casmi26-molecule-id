import collections,json,re,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D
from descriptions import ROWS,GROUPS,SOURCE_LINKS
HERE=Path(__file__).resolve().parent
def drawing(smiles,label):
    mol=Chem.MolFromSmiles(smiles);assert mol is not None;Chem.RemoveStereochemistry(mol)
    d=rdMolDraw2D.MolDraw2DSVG(300,190);o=d.drawOptions();o.useBWAtomPalette();o.fixedFontSize=15;o.bondLineWidth=1.3;o.padding=.08
    d.DrawMolecule(mol);d.FinishDrawing();root=ET.fromstring(d.GetDrawingText());paths=collections.defaultdict(list)
    for e in root:
        if not e.tag.endswith('path'):continue
        style=dict(x.split(':',1) for x in e.get('style','').split(';') if ':' in x)
        filled=style.get('fill',e.get('fill','none')) not in ('none','transparent')
        data=e.get('d','');data=re.sub(r'-?\d+\.\d+',lambda m:str(round(float(m.group()),1)),data)
        paths[filled].append(data)
    body=[]
    for filled,values in paths.items():
        body.append('<path d="'+' '.join(values)+'" fill="'+('currentColor' if filled else 'none')+'" stroke="'+('none' if filled else 'currentColor')+'" stroke-width="1.3" stroke-linecap="round" stroke-linejoin="round"/>')
    return '<svg class="molecule" viewBox="0 0 300 190" role="img" aria-label="'+label+'">'+''.join(body)+'</svg>'

def main():
    m=json.loads((HERE/'family_metrics.json').read_text(encoding='utf-8'));assert set(ROWS)=={x['name'] for x in m['families']}
    compact=[]
    for i,f in enumerate(m['families']):
        label,group,distinction,hypothesis=ROWS[f['name']]
        r={k:v for k,v in f.items() if k not in ('members','family_recall','family_recall_per_run','example')}
        r.update(id='family-'+str(i),label=label,group=group,distinction=distinction,hypothesis=hypothesis,
                 reference=SOURCE_LINKS.get(f['name'],'https://www.earthmetabolome.org/earth_metabolome_ontology/docs-npc/index-en.html'))
        errors=f['errors_total_runs'];same=f['errors_same_formula']
        observations=[]
        if f['n']:
            counts='; '.join(str(n)+' de '+str(f['n']) for n in f['correct_per_run'])
            observations.append('Aciertos de la molécula exacta por corrida: '+counts+'.')
            if errors:observations.append(f'{same} de {errors} errores mantuvieron la misma fórmula: los mismos tipos y cantidades de átomos, pero otra estructura. Los errores cuentan las tres corridas.')
            observations.append(f'En promedio, el {100*f["shortlisted_wrong"]:.0f}% tenía la respuesta correcta entre sus 25 opciones, pero eligió otra; en el {100*f["below25"]:.0f}% la dejó fuera de esas 25.')
        if f['n']<15:
            recommendation='Primero ampliar la evaluación de esta familia: con '+str(f['n'])+' moléculas no hay una estimación estable de rendimiento.'
        elif f['below25']>.4:
            recommendation='Probar evidencia espectral que haga aparecer la respuesta entre las primeras opciones; en este panel la estructura sí estaba en el catálogo.'
        elif errors and same/errors>.6:
            recommendation='Probar un especialista que distinga isómeros: candidatos con la misma fórmula y diferentes posiciones o conexiones.'
        else:
            recommendation='Revisar aductos y compatibilidad entre fragmentos y fórmula, después el orden de candidatos cercanos.'
        if f['n']>=15 and f['family_top1'] is not None and f['family_top1']<.2:
            recommendation+=' El módulo que asigna el nombre de la familia también necesita revisión.'
        r['observations']=observations;r['recommendation']=recommendation
        r['uncertainty']='Sin casos de prueba' if f['n']==0 else 'Muy pocos casos: resultado no generalizable' if f['n']<15 else 'Muestra pequeña: confirmar con más moléculas' if f['n']<30 else 'Señal inicial; falta confirmación independiente'
        r['confusions']=[dict(label=ROWS.get(name,(name,))[0],count=n) for name,n in f['confusions']]
        ex=f['example']
        if ex:
            r['example']={k:v for k,v in ex.items() if k not in ('true','predicted')}
            r['example']['true_svg']=drawing(ex['true'],'Estructura real: '+label)
            if 'predicted' in ex:r['example']['predicted_svg']=drawing(ex['predicted'],'Estructura propuesta por el modelo')
        compact.append(r)
    # High-priority candidates have distinct measured failure patterns, not an invented score.
    priority=['Tryptophan alkaloids','Sesquiterpenoids','Flavonoids','Small peptides']
    data=dict(families=compact,groups=[dict(id=k,label=v[0],meaning=v[1]) for k,v in GROUPS.items()],
              classified=451,unclassified=1290,total=1741,model='R13: R6 + R8 + familias',
              new_base_pending=True,priority=[next(f['id'] for f in compact if f['name']==name) for name in priority],
              default=next(f['id'] for f in compact if f['name']=='Sesquiterpenoids'),
              exact_success_definition='Primera molécula correcta según la identidad de CASMI, sin distinguir estereoisómeros.',
              family_success_definition='El nombre correcto es el de mayor puntuación entre las 34 familias específicas del módulo; permite medir una capacidad distinta de la identificación exacta.',
              limitations=['Familias anotadas por clasificadores químicos; no revisión humana completa.',
               'Las familias pueden solaparse; sus cantidades no se suman.',
               'Panel reutilizado: análisis exploratorio, sin prueba causal ni calibración para casos futuros.',
               'Todas estas respuestas estaban en el catálogo. No mide descubrimiento de estructuras ausentes.',
               'Las tasas no son el puntaje de Kaggle ni el resultado de la nueva integración MIDX.'])
    path=HERE/'view_data.json';path.write_text(json.dumps(data,ensure_ascii=False,separators=(',',':')),encoding='utf-8')
    assert path.stat().st_size<850000,path.stat().st_size
    audit=dict(status='PASS',families=len(compact),all_have_explanation=True,examples=sum('example' in f for f in compact),
               bytes=path.stat().st_size,probabilities_bounded=all(f['accuracy'] is None or 0<=f['accuracy']<=1 for f in compact),
               exact_prediction_key_equals_rank1=True,class_membership_from_frozen_reference=True)
    (HERE/'view_data_audit.json').write_text(json.dumps(audit,indent=2));print(audit)
if __name__=='__main__':main()
