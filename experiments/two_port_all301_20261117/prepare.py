"""TC02 matched FIT vocabulary and selected reference inventories; no query truth."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import time
CPU0=time.process_time();WALL0=time.monotonic()
import collections,ctypes,hashlib,json,re,sys
from pathlib import Path
from rdkit import Chem,rdBase
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];DATA=HERE/'data'
TC=ROOT/'experiments/two_port_composition_20261117';TG=ROOT/'experiments/transform_compositional_generator_20261117'
TG2=ROOT/'experiments/transform_compositional_all301_20261117';TS=ROOT/'experiments/structural_transform_multiadduct_20261117'
CORE=ROOT/'experiments/two_port_generator_core_20261117'
sys.path.insert(0,str(CORE));import core
sys.path.insert(0,str(ROOT/'experiments/pubchem_membership_20261116'));import check_membership as limits
STATE={'stage':'initializing','new_reference_inventories':0}

def guard():
    if time.process_time()-CPU0>=1200:raise TimeoutError('TC02 prep1200CPU cap')
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):guard();h.update(b)
    return h.hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def rows(path):
    with Path(path).open(encoding='utf-8') as f:
        for line in f:
            if line.strip():yield json.loads(line)
def save(path,value):
    path=Path(path);tmp=path.with_name(path.name+'.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(tmp,path)

def one_fragment(s):
    mol=Chem.MolFromSmiles(s);assert mol is not None and len(Chem.GetMolFrags(mol))==1
    d=[a for a in mol.GetAtoms() if a.GetAtomicNum()==0]
    assert len(d)==1 and d[0].GetIsotope()==1 and d[0].GetDegree()==1 and d[0].GetBonds()[0].GetBondType()==Chem.BondType.SINGLE
    assert all(not a.GetIsotope() and not a.GetNumRadicalElectrons() for a in mol.GetAtoms() if a.GetAtomicNum())
    assert 1<=core.tc.heavy(mol)<=6
    return mol

def main():
    assert rdBase.rdkitVersion=='2026.03.3';controls=limits.resource_limits()
    if controls['original_mask']&4:
        k=ctypes.WinDLL('kernel32',use_last_error=True);k.GetCurrentProcess.restype=ctypes.c_void_p;k.SetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
        assert k.SetProcessAffinityMask(k.GetCurrentProcess(),4);controls['logical_cpu']=2
    assert not (HERE/'PREPARATION_FREEZE.json').exists(),'Preserve prior attempts';DATA.mkdir(exist_ok=True)
    cs=read(CORE/'SUMMARY.json');cf=read(CORE/'FREEZE.json');tc=read(TC/'SUMMARY.json');tg=read(TG/'SUMMARY.json');ts=read(TS/'SUMMARY.json');gf=read(TG2/'PRODUCTS_FREEZE.json')
    assert cs['status']=='PASS_SYNTHETIC_ONLY' and sha(CORE/'FREEZE.json')==cs['freeze_sha256']
    assert sha(CORE/'core.py')==cf['code_sha256']=='6ebe8b0e07b16de5f63bf5ced21dc4a23d0cface42fe445a38a1131f565b38d6'
    assert tc['status']=='COMPLETE_GATE_PASS' and tc['gate_pass'] and sha(TC/'FREEZE.json')==tc['freeze_sha256']
    assert gf['status']=='COMPLETE_PRODUCTS_NO_QUERY_TRUTH' and gf['queries']==301
    sources={'core':CORE/'core.py','core_freeze':CORE/'FREEZE.json','tc01_summary':TC/'SUMMARY.json','tc01_partition':TC/'data/partition.json',
             'tc01_fit_rules':TC/'data/fit_rules.jsonl','tc01_parents':TC/'data/parents.jsonl','tg01_certificates':TG/'data/certificates.jsonl',
             'tg01_summary':TG/'SUMMARY.json','tg02_products_freeze':TG2/'PRODUCTS_FREEZE.json','tg02_ranked_anchors':TG2/'data/ranked_anchors.jsonl',
             'source_parents':TS/'data/parents.jsonl','source_summary':TS/'SUMMARY.json'}
    for name in ('tc01_partition','tc01_fit_rules','tc01_parents'):assert sha(sources[name])==tc['outputs'][sources[name].name]
    assert sha(sources['tg01_certificates'])==tg['outputs']['certificates.jsonl']['sha256']
    assert sha(sources['source_parents'])==ts['outputs']['parents.jsonl']
    assert sha(sources['tg02_ranked_anchors'])==gf['files']['ranked_anchors.jsonl']['sha256']
    pins={n:sha(p) for n,p in sources.items()};freeze={'source_hashes':pins,'code_sha256':sha(__file__),'protocol_sha256':sha(HERE/'PROTOCOL.txt'),
            'core_sha256':cf['code_sha256'],'helper_sha256':core.PINS['metric'][1],'before_new_values':True,'controls':controls,
            'phase_cpu_cap':3600,'prep_cpu_cap':1200,'query_truth_or_failure_lists_read':False,'gpu_used':False}
    save(HERE/'PREPARATION_FREEZE.json',freeze);core.tc.guard=guard
    partition=read(sources['tc01_partition']);fit={int(i) for i,s in partition['split'].items() if s==0};assert len(fit)==34725
    selected=set();anchors=list(rows(sources['tg02_ranked_anchors']));assert {r['query'] for r in anchors}==set(range(301))
    for r in anchors:
        for name in ('cos_ids','mapped_ids','prior_ids'):selected.update(r[name])
    save(DATA/'SELECTED_REFERENCES.json',{'indices':sorted(selected),'before_new_chemistry':True,'source':pins['tg02_ranked_anchors']})
    support=collections.defaultdict(set);retained=0;excluded=0;start=re.compile(rb'\{"source_index":([0-9]+),"target_index":([0-9]+),')
    with sources['tg01_certificates'].open('rb') as f:
        for raw in f:
            guard();m=start.match(raw);assert m is not None;a,b=map(int,m.groups())
            if a not in fit or b not in fit:excluded+=1;continue
            r=json.loads(raw);assert r['source_index']==a and r['target_index']==b
            support[r['source_variable'],r['target_variable']].add((a,b));retained+=1
    one=[{'source_variable':a,'target_variable':b,'frequency_train_pairs':len(s)} for (a,b),s in sorted(support.items())]
    save(DATA/'matched_one_port_rules.json',one)
    two=list(rows(sources['tc01_fit_rules']));assert len(two)==6574
    prepared={'ONE':[],'TWO':[]};fragment_cache={}
    def fragment(s,grammar):
        key=(grammar,s)
        if key not in fragment_cache:
            m=one_fragment(s) if grammar=='ONE' else core.fragment(s,connected=True)[1]
            fragment_cache[key]=(*core.tc.inventory(m),core.tc.heavy(m))
        return fragment_cache[key]
    for grammar,rules in (('ONE',one),('TWO',two)):
        for supplied in rules:
            guard()
            if grammar=='TWO':
                canonical=core.canonical_rule(supplied['Va'],supplied['Vb'],supplied['frequency_train_pairs'])
                assert canonical==supplied;orbit=canonical['port_orbit'];rulekey=(canonical['Va'],canonical['Vb'])
            else:orbit=[(supplied['source_variable'],supplied['target_variable'])];rulekey=tuple(orbit[0])
            for va,vb in orbit:
                ai,aq,an=fragment(va,grammar);bi,bq,bn=fragment(vb,grammar);assert aq==bq
                prepared[grammar].append({'Va':va,'Vb':vb,'canonical_rule':list(rulekey),'frequency_train_pairs':supplied['frequency_train_pairs'],
                                          'delta':core.tc.delta(ai,bi),'source_heavy':an,'target_heavy':bn})
    save(DATA/'oriented_rules.json',prepared)
    pattern=re.compile(rb',"index":([0-9]+),"key":"[A-Z]{14}"');parents={};cached={}
    for source,target in ((sources['source_parents'],parents),(sources['tc01_parents'],cached)):
        with source.open('rb') as f:
            for raw in f:
                guard();m=pattern.search(raw);assert m is not None;i=int(m.group(1))
                if i not in selected:continue
                r=json.loads(raw);assert r['index']==i and r['status']=='COMPLETE';target[i]=r
    assert set(parents)==selected;STATE['stage']='missing_selected_two_port_inventories'
    new=0
    with (DATA/'reference_inventories.jsonl').open('x',encoding='utf-8',buffering=1) as out:
        for i in sorted(selected,key=lambda x:core.digest('TC02|reference|'+str(x))):
            guard();p=parents[i];parent,inventory,mass=core.mass.neutral_inventory(p['parent']);assert parent==p['parent']
            if i in cached:
                t=cached[i];assert t['parent']==parent and t['key']==p['key'];reused=True
            else:
                t=core.tc.describe(parent);assert t['status']=='COMPLETE','Unknown necessary two-port inventory';new+=1;reused=False
            row={'index':i,'parent':parent,'key':p['key'],'inventory':inventory,'heavy_atoms':sum(n for z,n in inventory.items() if z>1),
                 'one_port':p['decompositions'],'two_port':t['decompositions'],'two_port_reused':reused}
            out.write(json.dumps(row,separators=(',',':'))+'\n');STATE['new_reference_inventories']=new
            if new and new%50==0:save(HERE/'PREPARATION_PROGRESS.json',{**STATE,'cpu_seconds':time.process_time()-CPU0})
    for n,p in sources.items():assert sha(p)==pins[n]
    assert sha(__file__)==freeze['code_sha256'] and sha(HERE/'PROTOCOL.txt')==freeze['protocol_sha256'];guard()
    files={p.name:{'sha256':sha(p),'bytes':p.stat().st_size} for p in DATA.iterdir() if p.is_file()}
    manifest={'status':'READY_SELECTED_REFERENCE_INVENTORIES_MATCHED_FIT_NO_PRODUCTS','files':files,'source_hashes':pins,
              'preparation_freeze_sha256':sha(HERE/'PREPARATION_FREEZE.json'),'core_sha256':freeze['core_sha256'],'helper_sha256':freeze['helper_sha256']}
    save(DATA/'preparation_manifest.json',manifest)
    result={'status':manifest['status'],'selected_references':len(selected),'two_port_reused':len(cached),'two_port_new':new,
            'matched_one_port_certificates':retained,'excluded_one_port_certificates':excluded,'matched_one_port_rules':len(one),
            'two_port_rules':len(two),'oriented_rule_options':{k:len(v) for k,v in prepared.items()},
            'cpu_seconds_this_worker':time.process_time()-CPU0,'wall_seconds':time.monotonic()-WALL0,'memory':limits.memory(),
            'manifest_sha256':sha(DATA/'preparation_manifest.json'),'query_truth_or_failure_lists_read':False,'gpu_used':False}
    save(HERE/'PREPARATION_SUMMARY.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':
    try:main()
    except Exception as e:
        result={**STATE,'status':'INCOMPLETE_UNKNOWN_NO_GENERATION','error_type':type(e).__name__,'cpu_seconds_this_worker':time.process_time()-CPU0,
                'partial_caches_preserved':True,'query_truth_or_failure_lists_read':False,'gpu_used':False}
        save(HERE/'PREPARATION_SUMMARY.json',result);print(json.dumps(result),flush=True);raise
