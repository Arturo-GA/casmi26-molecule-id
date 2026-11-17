"""Verify frozen artifacts and aggregate identities without rerunning experiments."""
from pathlib import Path
import ast, hashlib, json
HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads((HERE/p).read_text(encoding='utf-8'))
s=read('summary.json');n=read('null_summary.json');d=read('DOWNLOAD.json');choice=read('SELECTION.json')
checks={}
for label,file,expected in [
    ('download','data/'+d['file'],d['sha256']),('metadata','data/metadata.jsonl',s['metadata_sha256']),
    ('tree_census','data/tree_census.json',s['tree_census_sha256']),('structures','data/structure_mapping.json',s['structure_mapping_sha256']),
    ('census_code','census.py',s['code_sha256']),('census_protocol','CENSUS_PROTOCOL.txt',s['protocol_sha256']),
    ('null_code','null_census.py',n['code_sha256']),('null_protocol','NULL_PROTOCOL.txt',n['protocol_sha256']),
    ('null_rows','data/null_census_per_tree.json',n['per_tree_sha256']),('initial_protocol','PROTOCOL.txt',choice['protocol_sha256']),
    ('inventory','inventory.py',choice['code_sha256']),('selection','SELECTION.json',d['selection_sha256']),
    ('download_code','download_selected.py',d['download_code_sha256'])]:
    checks[label]=sha(HERE/file)==expected
    assert checks[label],label
assert s['rows']==sum(s['levels'].values())==31927
assert s['links']['root_connected_nodes']==n['counts']['edges']==6930
assert s['trees_with_clean_root_and_msn']==n['counts']['trees_examined']==1063
assert n['counts']['trees_with_any_effective_null']==465
assert sum(n['unique_effective_nulls_histogram'].values())==1063
assert n['all_invariants_pass'] and n['counts']['initial_censored_trees']==0
assert all(x['censored_trees']==0 for x in n['per_seed'])
for p in HERE.glob('*.py'):ast.parse(p.read_text(encoding='utf-8'))
out={'status':'PASS','scope':'artifact integrity and census/null aggregate consistency, no identification validation',
     'hash_checks':checks,'ms2_and_msn_scoring':False,'trained_models':0,'gpu_hours':0,'cloud_usd':0,
     'measured_cpu_seconds':s['resources']['cpu_seconds']+n['resources']['cpu_seconds'],
     'reports_sha256':{p:sha(HERE/p) for p in ('RESULTS.txt','NULL_RESULTS.txt')},
     'verifier_sha256':sha(__file__)}
(HERE/'VALIDATION.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8')
print(json.dumps(out))
