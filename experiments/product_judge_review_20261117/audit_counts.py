import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import time
T0=time.process_time()
import collections,hashlib,json,re,sys,threading
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];P=ROOT/'experiments/product_judge_feasibility_20261117';D=P/'data'
V=ROOT/'experiments/product_judge_train_views_20261117/data';TG=ROOT/'experiments/transform_compositional_generator_20261117'
PAR=ROOT/'experiments/structural_transform_multiadduct_20261117/data/parents.jsonl'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(65536),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def rows(p):
 with Path(p).open(encoding='utf-8') as f:
  for line in f:yield json.loads(line)
def main():
 assert not (HERE/'FREEZE.json').exists()
 sys.path.insert(0,str(ROOT/'experiments/pubchem_membership_20261116'));import check_membership as limits
 limits.MEMORY_LIMIT=1024**3;controls=limits.resource_limits();done=threading.Event()
 def watchdog():
  while not done.wait(.1):
   if time.process_time()-T0>=28:os._exit(124)
 threading.Thread(target=watchdog,daemon=True).start()
 s=read(P/'SUMMARY.json');f=read(P/'FREEZE.json');c=read(P/'CANDIDATES_FREEZE.json')
 assert s['status'] in ('COMPLETE_DATA_INSUFFICIENT','COMPLETE_FEASIBILITY_PASS')
 assert sha(P/'FREEZE.json')==s['freeze_sha256'] and sha(P/'CANDIDATES_FREEZE.json')==s['candidate_freeze_sha256']
 assert sha(P/'census.py')==f['code_sha256']==c['code_sha256']
 assert sha(P/'PROTOCOL.txt')==f['protocol_sha256']==c['protocol_sha256'] and not c['target_labels_joined']
 files={name:D/name for name in s['files']}
 for name,p in files.items():assert sha(p)==s['files'][name]['sha256'] and p.stat().st_size==s['files'][name]['bytes']
 for name in ('candidates','metric_cache','fit_rules','partition'):
  ext='.json' if name in ('fit_rules','partition') else '.jsonl';assert sha(D/(name+ext))==c[name+'_sha256']
 for name in ('train_labels.npz','identity_metadata.npz'):
  files[name]=V/name;assert sha(V/name)==f['source_hashes'][name]
 files['certificates']=TG/'data/certificates.jsonl';files['parents']=PAR
 for name in ('certificates','parents'):assert sha(files[name])==f['source_hashes'][name]
 files.update(summary=P/'SUMMARY.json',freeze=P/'FREEZE.json',candidate_freeze=P/'CANDIDATES_FREEZE.json')
 pins={k:sha(v) for k,v in files.items()}
 save(HERE/'FREEZE.json',{'code_sha256':sha(__file__),'protocol_sha256':sha(HERE/'PROTOCOL.txt'),'inputs_sha256':pins,
      'before_private_artifact_values':True,'controls':controls,'prior_phase_cpu_seconds':s['measured_plus_root_allowance_seconds'],'cpu_cap_seconds':30})
 with np.load(V/'train_labels.npz',allow_pickle=False) as z:pairs=z['positive_pairs'];pc=z['pair_component']
 with np.load(V/'identity_metadata.npz',allow_pickle=False) as z:ids=z['global_identity'];cc=z['component']
 comp=dict(zip(map(int,ids),map(int,cc)));assert len(comp)==3043 and pairs.shape==(1958,2)
 role={x:('validation' if int(hashlib.sha256(('PJ01|component|'+str(x)).encode()).hexdigest(),16)%5==0 else 'fit') for x in set(comp.values())}
 partition=read(D/'partition.json');assert partition['components']=={str(k):v for k,v in role.items()}
 fit={i for i,x in enumerate(pc) if role[int(x)]=='fit'};assert sorted(fit)==partition['fit_pair_indices']
 assert sorted(set(range(1958))-fit)==partition['validation_pair_indices']
 for (a,b),x in zip(pairs,pc):assert comp[int(a)]==comp[int(b)]==int(x)
 supports=collections.defaultdict(set);fitcert=0;pattern=re.compile(rb'"pair_index":([0-9]+),')
 with files['certificates'].open('rb') as stream:
  for raw in stream:
   match=pattern.search(raw);assert match is not None;i=int(match.group(1))
   if i not in fit:continue
   row=json.loads(raw);a,b=row['source_index'],row['target_index'];assert {a,b}==set(map(int,pairs[i]))
   assert role[comp[a]]==role[comp[b]]=='fit'
   supports[row['source_variable'],row['target_variable']].add((a,b));fitcert+=1
 rules=read(D/'fit_rules.json');assert len(rules)==len(supports)
 assert {(r['Va'],r['Vb']):r['frequency'] for r in rules}=={k:len(v) for k,v in supports.items()}
 keys={};suffix=re.compile(rb',"index":([0-9]+),"key":"([A-Z]{14})"}\s*$')
 with PAR.open('rb') as stream:
  for raw in stream:
   match=suffix.search(raw);assert match is not None;i=int(match.group(1))
   if i in comp:assert i not in keys;keys[i]=match.group(2).decode('ascii')
 assert set(keys)==set(comp)
 cache={}
 for row in rows(D/'metric_cache.jsonl'):
  assert row['smiles'] not in cache;cache[row['smiles']]=row['metric_key']
 labels={}
 for split in ('fit','validation'):
  for row in rows(D/('labels_'+split+'.jsonl')):
   assert row['case_id'] not in labels;labels[row['case_id']]=(split,row)
 assert len(labels)==3916
 tallies={s:collections.Counter() for s in ('fit','validation')};covered={s:set() for s in tallies};eligible={s:set() for s in tallies};groups={s:set() for s in tallies};seen=set()
 for case in rows(D/'candidates.jsonl'):
  i=case['case_id'];assert i not in seen;seen.add(i);pair_index,direction=divmod(i,2)
  a,b=map(int,pairs[pair_index]);a,b=(a,b) if direction==0 else (b,a)
  assert (case['pair_index'],case['anchor_global_id'],case['target_global_id'],case['component'])==(pair_index,a,b,comp[b])
  split=role[comp[b]];assert case['new_split']==split
  products=case['products'];assert len(products)<=25 and 0<=case['attempts']<=4096
  assert len({p['metric_key'] for p in products})==len(products)
  for p in products:
   assert cache[p['smiles']]==p['metric_key'] and p['metric_key']!=keys[a] and p['paths']
   assert len({r['token'] for r in p['paths']})==len(p['paths'])
   for r in p['paths']:
    assert (r['Va'],r['Vb']) in supports and r['frequency']==len(supports[r['Va'],r['Vb']])
    assert r['token']==hashlib.sha256((r['core']+'|'+r['Va']+'|'+r['Vb']).encode()).hexdigest()
  positive=[j for j,p in enumerate(products) if p['metric_key']==keys[b]];good=bool(positive) and len(products)-len(positive)>=4
  ls,label=labels[i];assert ls==split and label['target_global_id']==b and label['target_key']==keys[b]
  assert label['positive_product_indices']==positive and label['eligible']==good
  tallies[split].update(cases=1,cases_target_present=bool(positive),cases_eligible=good,products=len(products),truncated_cases=case['truncated'],zero_product_cases=not products)
  if positive:covered[split].add(b)
  if good:eligible[split].add(b);groups[split].add(comp[b])
 assert seen==set(range(3916))
 result={k:{**dict(tallies[k]),'covered_target_identities':len(covered[k]),'eligible_target_identities':len(eligible[k]),'eligible_components':len(groups[k])} for k in tallies}
 assert result==s['by_split'] and len(fit)==s['fit_pairs'] and len(supports)==s['fit_directed_rules'] and fitcert==s['fit_certificates_checked']
 gate=len(eligible['fit'])>=300 and len(eligible['validation'])>=100 and len(groups['validation'])>=20
 assert gate==s['gate_pass']
 for name,p in files.items():assert sha(p)==pins[name]
 elapsed=time.process_time()-T0;total=s['measured_plus_root_allowance_seconds']+elapsed+1;assert elapsed<30 and total<1800
 output={'status':'PASS_INDEPENDENT_FEASIBILITY_AUDIT','gate_pass':gate,'decision':s['status'],'cases':3916,'fit_pairs':len(fit),
       'validation_pairs':1958-len(fit),'fit_rules':len(supports),'fit_certificates':fitcert,'by_split':result,
       'cpu_seconds':elapsed,'prior_phase_cpu_seconds':s['measured_plus_root_allowance_seconds'],'phase_cpu_with_one_second_reserve':total,
       'memory':limits.memory(),'freeze_sha256':sha(HERE/'FREEZE.json'),'chemistry_calls':0,'gpu_used':False,'cloud_usd':0}
 save(HERE/'VALIDATION.json',output);done.set();print(json.dumps(output),flush=True)
if __name__=='__main__':main()
