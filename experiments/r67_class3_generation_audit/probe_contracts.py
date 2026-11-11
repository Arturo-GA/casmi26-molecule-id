"""CPU-only source contract probes; these are NOT blind molecular predictions."""
from __future__ import annotations
import os
for name in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[name] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import ast
import copy
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
AUDIT = ROOT/'research/r67_class3_generation_audit'
PUBLIC = AUDIT/'public_source'
DERIVE = PUBLIC/'casmi26-v3-models/code/casmi/derive.py'
CHEM = PUBLIC/'casmi26-v3-models/code/casmi/chem.py'
HOOK = PUBLIC/'casmi26-v4b-models/code/fe_v4/hooks_v1.py'
SOURCE = AUDIT/'source0480'
RDLogger.DisableLog('rdApp.*')
TAUT = rdMolStandardize.TautomerEnumerator()

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def identity(s):
    m = Chem.MolFromSmiles(s)
    if m is None:
        return None
    Chem.RemoveStereochemistry(m)
    return Chem.MolToInchiKey(TAUT.Canonicalize(m))[:14]

def mass(s):
    return rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles(s))

def load_function(path, name, namespace):
    tree = ast.parse(path.read_text(encoding='utf-8'))
    selected = [x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == name]
    assert len(selected) == 1
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace[name]

def public_derive():
    tree = ast.parse(CHEM.read_text(encoding='utf-8'))
    node = next(x for x in tree.body if isinstance(x,ast.AnnAssign) and isinstance(x.target,ast.Name) and x.target.id == 'MASS')
    assert isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Name) and node.value.func.id == 'dict'
    masses = {k.arg:ast.literal_eval(k.value) for k in node.value.keywords}
    tree = ast.parse(DERIVE.read_text(encoding='utf-8'))
    # Remove only the package-relative chem import; inject its literal physical constants.
    tree.body = [n for n in tree.body if not (isinstance(n,ast.ImportFrom) and n.level)]
    ns = {'__name__':'r67_source_contract','chem':SimpleNamespace(MASS=masses)}
    exec(compile(tree,str(DERIVE),'exec'),ns)
    hns = {'derive':SimpleNamespace(**ns),'_COMBO':{}}
    fn = load_function(HOOK,'derive_rec',hns)
    return ns,hns,fn

def proposals(parent,target,variant='original'):
    ns,hns,fn = public_derive()
    if variant == 'mass_delta_only':
        smarts,delta = ns['_TRANSFORMS']['carboxyl_CH3']
        ns['_TRANSFORMS']['carboxyl_CH3'] = (smarts,dict(delta,H=-2))
    elif variant == 'both_orders_only':
        original = ns['_combos'](2)
        ns['_COMBOS'] = original + [(tuple(reversed(combo)),dm) for combo,dm in original if len(combo)==2 and combo[0]!=combo[1]]
    tol = max(.004,mass(target)*10e-6)
    raw = fn(parent,mass(target)-mass(parent),tol=tol,max_steps=2,max_per_analog=60)
    passing = [s for s in raw if abs(mass(s)-mass(target)) <= tol]
    wanted = identity(target)
    hits = [s for s in passing if identity(s) == wanted]
    return dict(variant=variant,raw_count=len(raw),mass_passing_count=len(passing),
                target_found=bool(hits),target_routes=[list(hns['_COMBO'][(parent,s)]) for s in hits],
                wall_limit_note='source per-parent cap 60; no model/library retrieval performed')

def main():
    t0 = time.monotonic()
    out = HERE/'checks'; out.mkdir(exist_ok=True)
    inputs = dict(
        scientific_status='SOFTWARE_DIAGNOSTIC_NOT_BLIND_ACCURACY',
        known_example_targets=True,query_spectra_used=False,model_weights_loaded=False,
        mass_case={'parent':'Cc1ccccc1','target':'O=C(O)c1ccccc1','hypothesis':'carboxyl_CH3 declares O2 but actual product changes O2-H2'},
        order_case={'parent':'CC(=O)Oc1ccccc1','target':'COc1ccccc1','hypothesis':'deacetyl_O then methyl_O is possible but reverse application is not'},
        control={'parent':'c1ccccc1','target':'Oc1ccccc1'},
        fixture_seeds=['c1ccccc1','Oc1ccccc1','Cc1ccccc1','COc1ccccc1','Nc1ccccc1','CNc1ccccc1','CCO','CC(O)C','CCC','CC=O','C=CC','CC(=O)Oc1ccccc1'],
        source_hashes={str(p.relative_to(ROOT)):sha(p) for p in [DERIVE,CHEM,HOOK,SOURCE/'frozen/cell_45.py',SOURCE/'outer/cell_18.py',SOURCE/'modules/consensus.py']})
    freeze=out/'PROBE_FREEZE.json'
    assert not freeze.exists(), 'Do not overwrite a completed/started probe; reconcile first.'
    freeze.write_text(json.dumps(inputs,indent=2)+'\n',encoding='utf-8')
    ns,_,_ = public_derive()
    transforms = ns['_TRANSFORMS']
    fixtures = list(inputs['fixture_seeds'])
    # Obtain at most two products per rule from a seed, to exercise inverse rules too.
    for name in transforms:
        for s in list(fixtures):
            products=ns['apply_transform'](Chem.MolFromSmiles(s),name,max_products=2)
            if products:
                for m in products:
                    smi=Chem.MolToSmiles(m)
                    if smi not in fixtures:fixtures.append(smi)
                break
    mass_checks=[]
    for name,(_,delta) in transforms.items():
        declared=ns['_delta_mass'](delta)
        checked_parents=0
        for s in fixtures:
            products=ns['apply_transform'](Chem.MolFromSmiles(s),name,max_products=4)
            if not products:continue
            checked_parents+=1
            for m in products:
                smi=Chem.MolToSmiles(m)
                actual=mass(smi)-mass(s)
                mass_checks.append(dict(rule=name,parent=s,product=smi,declared_delta_da=declared,
                                        actual_delta_da=actual,error_da=actual-declared,
                                        exceeds_004_da=abs(actual-declared)>.004))
            if checked_parents==3:break
    covered={r['rule'] for r in mass_checks}
    failures=[r for r in mass_checks if r['exceeds_004_da']]
    cases={}
    for name, variants in [('mass_case',['original','mass_delta_only']),('order_case',['original','both_orders_only']),('control',['original'])]:
        c=inputs[name]
        cases[name]={'parent':c['parent'],'target':c['target'],'actual_delta_da':mass(c['target'])-mass(c['parent']),
                     'arms':[proposals(c['parent'],c['target'],v) for v in variants]}
    # Verify the actual route independently, not just an assumed mass-compatible pair.
    reverse_route=[]
    for m in ns['apply_transform'](Chem.MolFromSmiles(inputs['order_case']['parent']),'deacetyl_O'):
        for n in ns['apply_transform'](m,'methyl_O'):
            reverse_route.append(Chem.MolToSmiles(n))
    cases['order_case']['manual_route_target_found']=any(identity(s)==identity(inputs['order_case']['target']) for s in reverse_route)
    # Ranking-only symbolic fixtures: these labels are deliberately not chemical SMILES.
    fuse=load_function(SOURCE/'frozen/cell_45.py','fuse2',{'chem':SimpleNamespace(score_key=lambda s:s),'KRR':3.0,'ALPHA':.6})
    base=['G']+[f'K{i}' for i in range(1,25)]
    second=[f'K{i}' for i in range(1,26)]
    fused,_,_=fuse(base,second,second)
    merge=load_function(SOURCE/'outer/cell_18.py','pxm_merge',{
        'LIB_MAX':{},'LIB_HIT_GATE':.87,'POP_W':.10,'SPEC_W':.05,'NP_W':.02,'PIN_OLD_LEADER':True})
    symbolic=[f'S{i:02d}' for i in range(1,26)]
    frame=pd.DataFrame([('Q',';'.join(symbolic))],columns=['molecule_id','smiles'])
    evid={'Q':{s:(i,i,s) for i,s in enumerate(symbolic,1)}}
    before,_=merge(frame,frame,frame,nf_evidence=evid)
    after,_=merge(frame,frame,frame,pop_map={'S05':20.},np_map={'S05':1.},nf_evidence=evid)
    rescue=load_function(SOURCE/'modules/consensus.py','rescue_tail',{'np':np})
    rescue0,n0=rescue(symbolic,list(range(25,0,-1)),[('OUTSIDE_GENERATED',100.)],slots=0)
    rescue3,n3=rescue(symbolic,list(range(25,0,-1)),[('OUTSIDE_GENERATED',100.)],slots=3)
    ranking=dict(symbolic_fixtures_not_molecules=True,
        fusion_single_channel_leader={'before_rank':1,'after_rank':fused.index('G')+1,'alpha':.6,'offset':3.},
        documentary_prior={'zero_evidence_candidate':'S04','before_rank':before[0][1].index('S04')+1,'after_rank':after[0][1].index('S04')+1,
                           'only_change':'S05 receives pop=20 and NP=1; spectra/neural ranks unchanged'},
        outsider={'slots0_admits':n0,'slots3_admits':n3,'slots3_rank':rescue3.index('OUTSIDE_GENERATED')+1 if n3 else None,
                  'note':'Actual CUSTOM rescue=0. Final outsider fill only fills vacancies; this test is the consensus function.'})
    result=dict(status='COMPLETED_TECHNICAL_PROBE',scientific_status=inputs['scientific_status'],
        rdkit=rdBase.rdkitVersion,cpu_threads=1,gpu_used=False,seconds=time.monotonic()-t0,
        transformations=len(transforms),covered_rules=len(covered),uncovered_rules=sorted(set(transforms)-covered),
        fixture_count=len(fixtures),mass_checks=len(mass_checks),mass_mismatch_rules=sorted({r['rule'] for r in failures}),
        mismatches=failures,cases=cases,ranking=ranking,
        source_hashes=inputs['source_hashes'],source_files_modified=False,fixes_deployed=False,
        limitations=['Constructed known targets test software, not prediction accuracy.',
                     'No real spectra, analog retrieval, model ranking, hidden test or leaderboard evaluation.',
                     'Trial mutations live only in isolated namespaces; baseline source remains intact.',
                     'Mass checks cover these fixtures, not every possible reaction context.'])
    assert cases['control']['arms'][0]['target_found'], 'positive control must work'
    assert before[0][1]==symbolic and rescue0==symbolic
    assert all(sha(ROOT/p)==h for p,h in inputs['source_hashes'].items()), 'source modified'
    (out/'mass_checks.json').write_text(json.dumps(mass_checks,indent=2)+'\n',encoding='utf-8')
    (out/'PROBE_RESULTS.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ['mismatches','source_hashes','limitations']},indent=2))

if __name__=='__main__':
    main()
