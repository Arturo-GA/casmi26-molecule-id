"""Independent tiny CPU review of known software fixtures through actual chem helpers."""
import os,sys
sys.dont_write_bytecode=True
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
from pathlib import Path
from types import SimpleNamespace
import ast,hashlib,importlib.util,json
from collections import defaultdict
from rdkit import Chem,rdBase

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
BASE=HERE/'public_source'
CP=BASE/'casmi26-v3-models/code/casmi/chem.py'
DP=BASE/'casmi26-v3-models/code/casmi/derive.py'
HP=BASE/'casmi26-v4b-models/code/fe_v4/hooks_v1.py'
INPUT=ROOT/'experiments/r67_class3_generation_audit/checks/PROBE_RESULTS.json'

def module(path,name):
    sp=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m

def setup():
    chem=module(CP,'r67_review_chem')
    astree=ast.parse(DP.read_text(encoding='utf-8'))
    astree.body=[n for n in astree.body if not(isinstance(n,ast.ImportFrom) and n.level)]
    ns={'__name__':'r67_review_derive','chem':chem}
    exec(compile(astree,str(DP),'exec'),ns)
    hooks=ast.parse(HP.read_text(encoding='utf-8'));fn=[x for x in hooks.body if isinstance(x,ast.FunctionDef) and x.name=='derive_rec']
    hns={'derive':SimpleNamespace(**ns),'_COMBO':{}}
    exec(compile(ast.Module(body=fn,type_ignores=[]),str(HP),'exec'),hns)
    return chem,ns,hns

def known_case(parent,target,variant):
    chem,ns,hns=setup()
    if variant=='mass_delta_only':
        s,d=ns['_TRANSFORMS']['carboxyl_CH3'];ns['_TRANSFORMS']['carboxyl_CH3']=(s,dict(d,H=-2))
    if variant=='both_orders_only':
        ordered=ns['_combos'](2)
        ns['_COMBOS']=ordered+[(tuple(reversed(c)),m) for c,m in ordered if len(c)==2 and c[0]!=c[1]]
    target_mass=chem.mol_props(target)[1];parent_mass=chem.mol_props(parent)[1]
    tol=max(.004,target_mass*10e-6);out=hns['derive_rec'](parent,target_mass-parent_mass,tol=tol,max_steps=2,max_per_analog=60)
    rows=[]
    for s in out:
        std=chem.standardize_smiles(s);key=chem.score_key(std) if std else None;p=chem.mol_props(std) if std else None
        good=bool(p and abs(p[1]-target_mass)<=tol)
        fp=chem.raw_fingerprint(std) if good and key else None
        rows.append(dict(raw=s,standardized=std,key_valid=bool(key),mass_pass=good,raw_fingerprint_available=fp is not None,
          target_after_actual_helpers=bool(key and key==chem.score_key(target) and good and fp is not None)))
    return dict(variant=variant,raw_count=len(out),mass_passing_count=sum(x['mass_pass'] for x in rows),target_survives=any(x['target_after_actual_helpers'] for x in rows),rows=rows,
      excluded_catalogue_keys='not tested; deliberately no catalogue/analogue retrieval')

def main():
    source=json.loads(INPUT.read_text(encoding='utf-8'))
    before=hashlib.sha256(INPUT.read_bytes()).hexdigest()
    cases={}
    for name in ['mass_case','order_case','control']:
        case=source['cases'][name]
        cases[name]=[known_case(case['parent'],case['target'],arm['variant']) for arm in case['arms']]
    chem,ns,hns=setup();mismatches=[];contexts=[]
    for x in source['mismatches']:
        std=chem.standardize_smiles(x['product']);sp=chem.mol_props(std) if std else None
        parent_std=chem.standardize_smiles(x['parent']);pp=chem.mol_props(parent_std) if parent_std else None
        standardized_delta=sp[1]-pp[1] if sp and pp else None
        mismatches.append(dict(rule=x['rule'],parent=x['parent'],raw_product=x['product'],standardized_product=std,
          standardized_mass_error_da=standardized_delta-x['declared_delta_da'] if standardized_delta is not None else None,
          still_mismatch=standardized_delta is not None and abs(standardized_delta-x['declared_delta_da'])>.004))
    for rule,parent in dict.fromkeys((x['rule'],x['parent']) for x in source['mismatches']):
        d=ns['_delta_mass'](ns['_TRANSFORMS'][rule][1]);pm=chem.mol_props(chem.standardize_smiles(parent))[1]
        prods=ns['apply_transform'](Chem.MolFromSmiles(parent),rule,max_products=64);valid=[];wrong=[]
        for m in prods:
            raw=Chem.MolToSmiles(m);std=chem.standardize_smiles(raw);p=chem.mol_props(std) if std else None
            if not p:continue
            (valid if abs((p[1]-pm)-d)<=.004 else wrong).append(std)
        contexts.append(dict(rule=rule,parent=parent,raw_products=len(prods),declared_delta_passing=valid,declared_delta_failing=wrong))
    assert hashlib.sha256(INPUT.read_bytes()).hexdigest()==before
    result=dict(status='PASS_REVIEW_KNOWN_SOFTWARE_FIXTURES',rdkit=rdBase.rdkitVersion,cpu_threads=1,gpu=False,
      probe_results_sha256=before,cases=cases,mismatches_after_standardization=mismatches,all_products_in_flagged_contexts=contexts,
      source_files_modified=False,original_probe_modified=False,no_dataset_labels=True,
      limits=['Known targets, not blind prediction.','No parent retrieval, seen-key/catalogue exclusion, graph fragments, ranker, consensus or top25 tested.'])
    (HERE/'REVIEW_PROBE_RESULTS.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ['mismatches_after_standardization','all_products_in_flagged_contexts']},indent=2))
    print('mismatch_rules_after_std',sorted({x['rule'] for x in mismatches if x['still_mismatch']}))
    print('context_summary',[{k:v for k,v in x.items() if k not in ['parent','declared_delta_passing','declared_delta_failing']}|{'pass_count':len(x['declared_delta_passing']),'fail_count':len(x['declared_delta_failing'])} for x in contexts])

if __name__=='__main__':main()
