import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import time
CPU0=time.process_time()
import collections,hashlib,json,re,sys,threading
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
TS=ROOT/'experiments/structural_transform_multiadduct_20261117'
B=TS/'data/bundle';V=ROOT/'experiments/product_judge_train_views_20261117'
BUNDLE_SHA='29c8269685e7877077e4e8c5800a6256d2e0091ca5e97d24651fff28ad165cfd'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for x in iter(lambda:f.read(65536),b''):h.update(x)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def main():
 assert not (HERE/'FREEZE.json').exists()
 sys.path.insert(0,str(ROOT/'experiments/pubchem_membership_20261116'));import check_membership as limits
 limits.MEMORY_LIMIT=1024**3;controls=limits.resource_limits();done=threading.Event()
 def watchdog():
  while not done.wait(.1):
   if time.process_time()-CPU0>=55:os._exit(124)
 threading.Thread(target=watchdog,daemon=True).start()
 assert sha(B/'bundle_manifest.json')==BUNDLE_SHA
 bm=read(B/'bundle_manifest.json');ts=read(TS/'SUMMARY.json');vs=read(V/'SUMMARY.json')
 assert sha(TS/'SUMMARY.json')==bm['source_gate_summary_sha256'] and ts['status']=='COMPLETE_GATE_PASS'
 assert sha(V/'FREEZE.json')==vs['freeze_sha256'] and vs['status']=='COMPLETE_TRAIN_ONLY_NUMERICAL_VIEWS'
 files={'train_labels':V/'data/train_labels.npz','metadata':V/'data/identity_metadata.npz','identities':TS/'data/identities.jsonl',
        'ts_summary':TS/'SUMMARY.json','bundle_manifest':B/'bundle_manifest.json','views_summary':V/'SUMMARY.json'}
 assert sha(files['train_labels'])==vs['files']['train_labels.npz']['sha256']==bm['files']['train_labels.npz']['sha256']
 assert sha(files['metadata'])==vs['files']['identity_metadata.npz']['sha256']
 assert sha(files['identities'])==ts['outputs']['identities.jsonl']
 pins={k:sha(p) for k,p in files.items()}
 save(HERE/'FREEZE.json',{'code_sha256':sha(__file__),'protocol_sha256':sha(HERE/'PROTOCOL.txt'),'input_hashes':pins,
    'before_training_scaffold_values':True,'cpu_cap_seconds':60,'controls':controls,'no_rdkit':True})
 with np.load(files['train_labels'],allow_pickle=False) as z:pairs=z['positive_pairs'];pc=z['pair_component']
 with np.load(files['metadata'],allow_pickle=False) as z:ids=z['global_identity'];components=z['component']
 assert pairs.shape==(1958,2) and len(ids)==3043 and len(np.unique(pairs))==3043
 comp=dict(zip(map(int,ids),map(int,components)));allowed=set(comp);scaffolds={};seen_indices=set();raw_scanned=0
 pattern=re.compile(rb'(?:\{|,)"index":([0-9]+)(?:,|\})')
 with files['identities'].open('rb') as f:
  for raw in f:
   match=pattern.findall(raw);assert len(match)==1;i=int(match[0]);raw_scanned+=1
   assert i not in seen_indices;seen_indices.add(i)
   if i not in allowed:continue
   row=json.loads(raw);assert row['index']==i and row['split']=='train'
   value=row['scaffold'];assert isinstance(value,str);scaffolds[i]=value
 assert set(scaffolds)==allowed and raw_scanned==52189
 counts=collections.Counter();same_ids=set();different_ids=set();changed_components=set();transitions=set();pair_seen=set()
 for (a,b),c in zip(pairs,pc):
  a,b=int(a),int(b);assert a<b and (a,b) not in pair_seen;pair_seen.add((a,b));assert comp[a]==comp[b]==int(c)
  x,y=scaffolds[a],scaffolds[b]
  if x==y:
   counts['same_murcko_pairs']+=1;same_ids.update((a,b));counts['both_empty_pairs' if x=='' else 'same_nonempty_pairs']+=1
  else:
   counts['different_murcko_pairs']+=1;different_ids.update((a,b));changed_components.add(int(c));transitions.add(tuple(sorted((x,y))))
   counts['one_empty_change_pairs' if (x=='')!=(y=='') else 'two_nonempty_change_pairs']+=1
 assert counts['same_murcko_pairs']+counts['different_murcko_pairs']==1958
 assert counts['both_empty_pairs']+counts['same_nonempty_pairs']==counts['same_murcko_pairs']
 assert counts['one_empty_change_pairs']+counts['two_nonempty_change_pairs']==counts['different_murcko_pairs']
 assert same_ids|different_ids==allowed
 for k,p in files.items():assert sha(p)==pins[k]
 elapsed=time.process_time()-CPU0;assert elapsed<60
 result={'status':'COMPLETE_TRAIN_ONLY_CACHED_MURCKO_DIAGNOSTIC','pairs':1958,'endpoint_identities':3043,
       'pair_counts':{k:int(counts[k]) for k in ('same_murcko_pairs','different_murcko_pairs','both_empty_pairs','same_nonempty_pairs','one_empty_change_pairs','two_nonempty_change_pairs')},
       'same_fraction':counts['same_murcko_pairs']/1958,'different_fraction':counts['different_murcko_pairs']/1958,
       'endpoints_incident_same_pair':len(same_ids),'endpoints_incident_changed_pair':len(different_ids),
       'endpoints_only_same_pairs':len(same_ids-different_ids),'endpoints_only_changed_pairs':len(different_ids-same_ids),
       'endpoints_incident_both_types':len(same_ids&different_ids),'components_with_changed_pair':len(changed_components),
       'distinct_scaffold_transitions':len(transitions),'distinct_cached_scaffolds':len(set(scaffolds.values())),
       'empty_scaffold_identities':sum(s=='' for s in scaffolds.values()),'train_identity_records_decoded':len(scaffolds),
       'other_identity_records_decoded':0,'opaque_lines_scanned':raw_scanned,'cpu_seconds':elapsed,'memory':limits.memory(),
       'freeze_sha256':sha(HERE/'FREEZE.json'),'rdkit_calls':0,'query301_truth_or_spectra_read':False,
       'new_generation_or_model':False,'tg02_modified':False,'gpu_used':False,'cloud_usd':0}
 save(HERE/'SUMMARY.json',result);done.set();print(json.dumps(result),flush=True)
if __name__=='__main__':main()
