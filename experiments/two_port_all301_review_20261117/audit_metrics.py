"""TC02 independent endpoint arithmetic and saved-provenance checks, no chemistry."""
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[n]='1'
import time
T0=time.process_time()
import collections,hashlib,importlib.util,json,re,sys,threading
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
GEN=ROOT/'experiments/two_port_all301_20261117';D=GEN/'data'
EV=ROOT/'experiments/two_port_all301_evaluation_20261117';Q=ROOT/'experiments/generator_full_development_queries_20261117'
OLD=ROOT/'experiments/transform_compositional_all301_20261117';FS=ROOT/'experiments/fragment_subgraph_signal_20261117'
TC=ROOT/'experiments/two_port_composition_20261117';TG=ROOT/'experiments/transform_compositional_generator_20261117'
ARMS=('TWO_COS','TWO_PRIOR','TWO_GRAPH','ONE_COS_MATCHED')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(65536),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def rows(p):
 with Path(p).open(encoding='utf-8') as f:
  for line in f:yield json.loads(line)
def save(p,v):Path(p).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def close(a,b):assert np.allclose(a,b,rtol=0,atol=3e-13),'Independent arithmetic mismatch'

def main():
 assert not (HERE/'AUDIT_FREEZE.json').exists()
 sys.path.insert(0,str(ROOT/'experiments/pubchem_membership_20261116'));import check_membership as limits
 limits.MEMORY_LIMIT=1024**3;control=limits.resource_limits();done=threading.Event()
 def watch():
  while not done.wait(.1):
   if time.process_time()-T0>=29:os._exit(124)
 threading.Thread(target=watch,daemon=True).start()
 base=ROOT/'experiments/transform_compositional_all301_review_20261117/audit_metrics.py'
 assert sha(base)=='48e61291e27041bfdb73d5b17f1979646b33e9feaf34ffb32450256f6fd79774'
 spec=importlib.util.spec_from_file_location('tc02_independent_pure_metrics',base);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);assert m.toys()==4
 s=read(EV/'SUMMARY.json');ef=read(EV/'FREEZE.json');seal=read(GEN/'PRODUCTS_FREEZE.json');gf=read(GEN/'GENERATION_FREEZE.json')
 ps=read(GEN/'PREPARATION_SUMMARY.json');pm=read(D/'preparation_manifest.json');pf=read(GEN/'PREPARATION_FREEZE.json');gs=read(GEN/'GENERATION_SUMMARY.json')
 assert s['status']=='COMPLETE' and s['query_truth_opened'] and ef['before_current_truth_and_historical_outcomes']
 assert sha(EV/'FREEZE.json')==s['freeze_sha256'] and sha(EV/'evaluate.py')==ef['code_sha256'] and sha(EV/'PROTOCOL.txt')==ef['protocol_sha256']
 assert sha(GEN/'PRODUCTS_FREEZE.json')==ef['products_freeze_sha256']==gs['products_freeze_sha256']
 assert sha(GEN/'GENERATION_FREEZE.json')==seal['phase2_freeze_sha256'] and sha(GEN/'generate.py')==gf['code_sha256']==seal['code_sha256']
 assert sha(GEN/'PROTOCOL.txt')==gf['protocol_sha256']==pf['protocol_sha256']==seal['protocol_sha256']
 assert sha(GEN/'PREPARATION_SUMMARY.json')==seal['preparation_summary_sha256']
 assert sha(D/'preparation_manifest.json')==ps['manifest_sha256']==seal['preparation_manifest_sha256']
 assert sha(GEN/'PREPARATION_FREEZE.json')==pm['preparation_freeze_sha256'] and sha(GEN/'prepare.py')==pf['code_sha256']
 assert pm['source_hashes']==pf['source_hashes']
 for name in ('matched_one_port_rules.json','oriented_rules.json'):
  assert sha(D/name)==pm['files'][name]['sha256'] and (D/name).stat().st_size==pm['files'][name]['bytes']
 for name,path in [('tc01_partition',TC/'data/partition.json'),('tc01_fit_rules',TC/'data/fit_rules.jsonl'),('tc01_summary',TC/'SUMMARY.json')]:
  assert sha(path)==seal[name+'_sha256']==pm['source_hashes'][name]
 assert tuple(seal['arms'])==ARMS and seal['records']==1204 and seal['queries']==301
 for name,pin in seal['files'].items():assert sha(D/name)==pin['sha256'] and (D/name).stat().st_size==pin['bytes']
 assert sha(Q/'data/query_ids.json')==seal['query_ids_sha256'] and sha(Q/'data/query_metadata.npz')==seal['query_metadata_sha256']
 assert sha(EV/'data/query_metrics.npz')==s['private_metrics_sha256']
 failed=read(GEN/'attempt01/GENERATION_SUMMARY.json');oldgf=read(GEN/'attempt01/GENERATION_FREEZE.json')
 assert failed['records']==9 and failed['cpu_seconds_this_worker']==seal['failed_attempt_cpu_seconds']==gs['failed_attempt_cpu_seconds']==1.84375
 assert sha(GEN/'attempt01/generate.py')==oldgf['code_sha256'] and gf['attempt_number']==2
 oldprefix=(GEN/'attempt01/data/products.jsonl').read_bytes().splitlines()
 with (D/'products.jsonl').open('rb') as f:assert len(oldprefix)==9 and [f.readline().rstrip(b'\r\n') for _ in range(9)]==oldprefix
 assert sha(GEN/'attempt01/data/products.jsonl')==gf['source_hashes']['failed_attempt_prefix']
 close(ps['cpu_seconds_this_worker']+failed['cpu_seconds_this_worker']+gs['cpu_seconds_this_worker'],seal['measured_phase_cpu_seconds'])
 close(seal['measured_phase_cpu_seconds']+s['cpu_seconds'],s['measured_current_phase_cpu_seconds'])
 frozen={'code_sha256':sha(__file__),'protocol_sha256':sha(HERE/'AUDIT_PROTOCOL.txt'),'pure_metrics_sha256':sha(base),
         'eval_summary_sha256':sha(EV/'SUMMARY.json'),'eval_freeze_sha256':sha(EV/'FREEZE.json'),'products_freeze_sha256':sha(GEN/'PRODUCTS_FREEZE.json'),
         'producer_truth_already_opened':True,'before_auditor_private_values':True,'prior_cpu_seconds':s['measured_current_phase_cpu_seconds'],
         'cpu_cap':30,'controls':control}
 save(HERE/'AUDIT_FREEZE.json',frozen)
 # Independently rebuild the matched one-port support without chemistry.
 partition=read(TC/'data/partition.json');fit={int(i) for i,v in partition['split'].items() if v==0};assert len(fit)==34725
 certificate=TG/'data/certificates.jsonl';assert sha(certificate)==pm['source_hashes']['tg01_certificates']
 support=collections.defaultdict(set);prefix=re.compile(rb'\{"source_index":([0-9]+),"target_index":([0-9]+),');retained=excluded=0
 with certificate.open('rb') as f:
  for line in f:
   match=prefix.match(line);assert match;a,b=map(int,match.groups())
   if a not in fit or b not in fit:excluded+=1;continue
   r=json.loads(line);support[r['source_variable'],r['target_variable']].add((a,b));retained+=1
 rules=read(D/'matched_one_port_rules.json');actual={(r['source_variable'],r['target_variable']):r['frequency_train_pairs'] for r in rules}
 assert len(actual)==len(rules)==ps['matched_one_port_rules']==2736 and actual=={k:len(v) for k,v in support.items()}
 assert retained==ps['matched_one_port_certificates'] and excluded==ps['excluded_one_port_certificates']
 oriented=read(D/'oriented_rules.json');frequencies={}
 for grammar,options in oriented.items():
  for r in options:frequencies[grammar,r['Va'],r['Vb'],tuple(r['canonical_rule'])]=r['frequency_train_pairs']
 ids=read(Q/'data/query_ids.json');assert len(ids)==len(set(ids))==301 and ids==sorted(ids)
 with np.load(Q/'data/query_metadata.npz',allow_pickle=False) as z:groups=z['group']
 with np.load(OLD/'data/reference_metadata.npz',allow_pickle=False) as z:permutation=z['structure_permutation'];refgroups=z['group_id']
 oldseal=read(OLD/'PRODUCTS_FREEZE.json');assert sha(OLD/'PRODUCTS_FREEZE.json')==seal['tg02_products_freeze_sha256']
 assert sha(OLD/'data/ranked_anchors.jsonl')==seal['ranked_anchors_sha256']==oldseal['files']['ranked_anchors.jsonl']['sha256']
 assert hashlib.sha256(permutation.astype('<i4').tobytes()).hexdigest()==oldseal['structure_permutation_sha256']
 assert np.array_equal(refgroups,refgroups[permutation]);ranked={r['query']:r for r in rows(OLD/'data/ranked_anchors.jsonl')}
 assert set(ranked)==set(range(301));effective=changed=0
 for q,r in ranked.items():
  assert r['mapped_ids']==permutation[r['cos_ids']].tolist();n=sum(a!=b for a,b in zip(r['cos_ids'],r['mapped_ids']));assert n==r['changed_count']
  effective+=len(r['cos_ids'])==25 and n>=13;changed+=n
 assert effective==71==s['graph_effective_queries'] and changed==s['graph_changed_anchor_assignments']
 # Only scalar truth keys, already legitimately opened by producer.
 truthpath=FS/'data/dev_truth.json';assert sha(truthpath)==m.TRUTH_SHA;raw=truthpath.read_bytes();truth=[]
 for q in ids:
  hit=re.findall(rb'(?:\{|,)\s*'+re.escape(json.dumps(q).encode())+rb'\s*:\s*\{([^{}]*)\}',raw);assert len(hit)==1
  key=re.findall(rb'"key"\s*:\s*"([A-Z]{14})"',hit[0]);assert len(key)==1;truth.append(key[0].decode())
 records={};texts={};counts={a:collections.Counter() for a in ARMS}
 for r in rows(D/'products.jsonl'):
  a,q=r['arm'],r['query'];assert a in ARMS and q in range(301) and (a,q) not in records
  assert 0<=r['attempts']<=4096 and len(r['products'])<=25 and isinstance(r['truncated'],bool)
  ids_used=ranked[q]['prior_ids'] if a=='TWO_PRIOR' else ranked[q]['cos_ids']
  priorities=ranked[q]['prior_mass_priorities'] if a=='TWO_PRIOR' else ranked[q]['cos_priorities']
  grammar='ONE' if a=='ONE_COS_MATCHED' else 'TWO'
  for p in r['products']:
   assert p['paths'] and p['aliases'] and p['smiles'] in p['aliases'];representative_path=False
   for path in p['paths']:
    i,j,rank=path['spectral_reference'],path['structure_reference'],path['anchor_rank'];assert path['grammar']==grammar
    assert 0<=rank<len(ids_used) and ids_used[rank]==i and path['priority']==priorities[rank]
    assert j==(int(permutation[i]) if a=='TWO_GRAPH' else i)
    assert path['token']==hashlib.sha256((path['core']+'|'+path['Va']+'|'+path['Vb']).encode()).hexdigest()
    freq=frequencies[grammar,path['Va'],path['Vb'],tuple(path['canonical_rule'])]
    representative_path|=(path['product_smiles']==p['smiles'] and path['priority']==p['ranking_tuple'][0] and rank==p['anchor_rank'] and -freq==p['ranking_tuple'][2])
   assert representative_path
   for text in [p['smiles'],*p['aliases'],*(x['product_smiles'] for x in p['paths'])]:
    assert text not in texts or texts[text]==p['metric_key'];texts[text]=p['metric_key']
  records[a,q]=r
 assert len(records)==1204
 cached={}
 for r in rows(D/'metric_cache.jsonl'):
  if r['smiles'] in texts:assert r['metric_key']==texts[r['smiles']];cached[r['smiles']]=r['metric_key']
 assert cached==texts and len(texts)==s['product_cache_audit']['matched_entries']
 values=np.zeros((301,4,3));lengths=np.zeros((301,4),int);changedsets=0
 for q in range(301):
  for j,a in enumerate(ARMS):
   r=records[a,q];values[q,j],n=m.metric(r['products'],truth[q]);lengths[q,j]=n
   assert bool(n)==(r['abstention'] is None)
   counts[a].update(queries=1,products_emitted=len(r['products']),unique_products=n,alias_duplicates=len(r['products'])-n,abstentions=int(not n),truncated_queries=int(r['truncated']),attempts=r['attempts'])
  changedsets+={p['metric_key'] for p in records[ARMS[0],q]['products']}!={p['metric_key'] for p in records[ARMS[2],q]['products']}
 assert changedsets==s['graph_queries_with_changed_product_set']
 with np.load(EV/'data/query_metrics.npz',allow_pickle=False) as z:
  assert z['query_id'].tolist()==ids and z['true_metric_key'].tolist()==truth and z['arms'].tolist()==list(ARMS)
  assert np.array_equal(z['query_index'],np.arange(301)) and np.array_equal(z['group'],groups) and np.array_equal(z['list_lengths'],lengths);close(z['metrics'],values)
 means=values.mean(0);hits=values[:,:,0].sum(0).astype(int);coveredgroups=len(np.unique(groups[values[:,0,0]>0]))
 passed=bool(hits[0]>=10 and coveredgroups>=4);assert passed==s['two_cos_absolute_gate_pass'];comparisons={}
 for j,a in enumerate(ARMS):
  close(means[j],s['arms'][a]['means']);assert dict(counts[a])==s['arms'][a]['counts']
  if not j:continue
  delta=values[:,0]-values[:,j];c=s['comparisons'][a];net=int(hits[0]-hits[j]);resc=int(((values[:,0,0]==1)&(values[:,j,0]==0)).sum());loss=int(((values[:,0,0]==0)&(values[:,j,0]==1)).sum())
  assert (net,resc,loss)==(c['net_coverage_queries'],c['coverage_rescues'],c['coverage_losses']);close(delta.mean(0),c['mean_metric_differences']);close(m.bootstrap(delta,groups),c['paired_group_bootstrap95'])
  gate=net>=5 and delta[:,2].mean()>=.01;assert gate==c['numeric_gate_pass'];passed=passed and gate;comparisons[a]={'net_coverage':net,'rescues':resc,'losses':loss,'delta_mrr':float(delta[:,2].mean())}
 close(m.bootstrap(values,groups),s['descriptive_group_bootstrap95']);assert passed==s['numerical_outcome_gate_pass']==s['generation_gate_pass'] and effective>=50
 assert s['decision']==('PASS_ALL301_DEVELOPMENT_GATE' if passed else 'NO_PASS')
 for a in ARMS[:3]:assert counts[a]['truncated_queries']==233 and counts[a]['attempts']==233*4096
 # Historical comparisons: numeric caches only, never a new fused ranking.
 history={}
 for name,file,field in [('historical_TG02','TG02_historical_hits.npy','TWO_COS_covered_historically_missing'),('historical_V589','V589_historical_hits.npy','COS_covered_historically_missing')]:
  h=s[name];old=np.load(EV/'data'/file,allow_pickle=False);primary=values[:,0,0]>0;assert old.shape==(301,)
  assert int(old.sum())==h['historical_covered_queries'] and int((primary&~old).sum())==h[field] and int((primary|old).sum())==h['oracle_union_covered_queries'];history[name]=h
 assert sha(EV/'SUMMARY.json')==frozen['eval_summary_sha256'] and sha(GEN/'PRODUCTS_FREEZE.json')==frozen['products_freeze_sha256']
 elapsed=time.process_time()-T0;phase=s['measured_current_phase_cpu_seconds']+elapsed+1;assert elapsed<30 and phase<3600
 out={'status':'PASS_INDEPENDENT_TC02_ENDPOINT_AUDIT','decision':s['decision'],'gate_pass':bool(passed),'queries':301,'groups':len(np.unique(groups)),
      'covered_queries':dict(zip(ARMS,hits.tolist())),'means':dict(zip(ARMS,means.tolist())),'comparisons':comparisons,
      'two_cos_covered_groups':coveredgroups,'graph_effective_queries':effective,'graph_changed_product_sets':changedsets,
      'truncated_queries':{a:counts[a]['truncated_queries'] for a in ARMS},'unexamined_candidate_tails_are_not_absence_certificates':True,
      'matched_one_fit_rules':len(rules),'matched_one_retained_certificates':retained,'aliases_and_path_texts_verified':len(texts),
      'historical':history,'cpu_seconds':elapsed,'prior_phase_cpu_seconds':s['measured_current_phase_cpu_seconds'],'phase_cpu_with_one_second_reserve':phase,
      'memory':limits.memory(),'freeze_sha256':sha(HERE/'AUDIT_FREEZE.json'),'chemistry_calls':0,'gpu_used':False,'cloud_usd':0}
 save(HERE/'VALIDATION.json',out);done.set();print(json.dumps(out),flush=True)
if __name__=='__main__':main()
