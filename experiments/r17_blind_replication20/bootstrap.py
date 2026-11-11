"""Reuse audited implementation; make only explicit preregistered replication changes."""
import hashlib,json
from pathlib import Path
HERE=Path(__file__).resolve().parent;SOURCE=HERE.parent/'r16_blind_expert20'
assert not (HERE/'prepare.py').exists(),'Replication already initialized'
names=['prepare.py','pack.py','infer.py','select_blind.py','view_cases.py','decisions.py','freeze.py','formula_help.py','evaluate.py','audit_results.py']
manifest={}
for name in names:
    p=SOURCE/name;s=p.read_text(encoding='utf-8');manifest[name]=dict(source_sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    if name=='prepare.py':
        s=s.replace("'R16_v1:'","'R17_v1:'")
        needle="eligible={k for k,m in props.items() if k not in exkeys and m['formula'] not in exformula and m['scaffold'] not in exscaf}"
        assert needle in s
        addition="""# Custodian-only exclusion of the entire first reservoir; never print its labels.
previous_reservoir_path=ROOT/'experiments/r16_blind_expert20/sealed/answer_key.json'
previous_reservoir=read(previous_reservoir_path)
assert len(previous_reservoir)==125
walk(previous_reservoir,True);inputs[str(previous_reservoir_path.relative_to(ROOT))]=sha(previous_reservoir_path)
"""
        s=s.replace(needle,addition+needle)
        s=s.replace("zero_identity_formula_scaffold_overlap=all(","excluded_entire_R16_reservoir=125,zero_identity_formula_scaffold_overlap=all(")
    elif name=='select_blind.py':
        s=s.replace('np.random.default_rng(16101)','np.random.default_rng(17101)').replace("bid=f'B{i:02d}'","bid=f'B{i+20:02d}'").replace('selection_seed=16101','selection_seed=17101')
    elif name=='evaluate.py':
        s=s.replace('Fixed attribution controls, registered here before any answers are read.','Attribution controls preregistered in R17 protocol before selection or predictions.')
        s=s.replace("reason='Secondary attribution controls; primary comparison remains R13 seed8601/A/B. No label-dependent choices.'","reason='Controls preregistered in R17 PROTOCOL before selection/predictions. Primary comparison remains R13 seed8601/A/B. No label-dependent choices.'")
        s=s.replace('np.random.default_rng(16109)','np.random.default_rng(17109)')
    elif name=='audit_results.py':
        s=s.replace("assert all(r['truth_in_pool'] for r in e['cases'])","assert sum(not r['truth_in_pool'] for r in e['cases'])==len(e['truth_absent_from_pool'])")
    (HERE/name).write_text(s,encoding='utf-8');manifest[name]['replication_sha256']=hashlib.sha256((HERE/name).read_bytes()).hexdigest()
(HERE/'implementation_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print(json.dumps(dict(status='INITIALIZED',scripts=len(names),changes='R17 hash/RNG and B21..40; exclude full R16 reservoir; preregister controls; audit permits absent truth. Models/score rules unchanged.')))
