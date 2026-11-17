"""TG02 independent sealed-list arithmetic and structure-map bookkeeping."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import time
T0=time.process_time()
import collections,hashlib,json,re,sys,threading
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
GEN=ROOT/'experiments/transform_compositional_all301_20261117';DATA=GEN/'data'
EVAL=ROOT/'experiments/generator_full_development_evaluation_20261117'
QUERY=ROOT/'experiments/generator_full_development_queries_20261117'
FS=ROOT/'experiments/fragment_subgraph_signal_20261117'
ARMS=('COSINE_1TO1','PRIOR_MASS','GRAPH_ASSOC_CONTROL');KEY=re.compile('[A-Z]{14}\\Z')
TRUTH_SHA='8be9f8f77ea6cf3f4b7a133ccfc69c72195a3e12567ee9c58625b6577f00f15e'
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
def close(a,b):assert np.allclose(a,b,rtol=0,atol=3e-13),'Independent aggregate mismatch'
def metric(products,truth):
 best={}
 for p in products:
  key=p['metric_key'];assert KEY.fullmatch(key)
  rank=tuple(p['ranking_tuple']);assert len(rank)==3 and np.isfinite(rank).all();order=rank+(p['presentation_hash'],)
  if key not in best or order<best[key]:best[key]=order
 if truth not in best:return np.zeros(3),len(best)
 rank=best[truth][:3];ahead=sum(v[:3]<rank for v in best.values());ties=sum(v[:3]==rank for v in best.values())
 return np.array([1.,float(ahead==0)/ties,float(np.mean(1/np.arange(ahead+1,ahead+ties+1,dtype=float)))]),len(best)
def toys():
 def p(k,r):return {'metric_key':k*14,'ranking_tuple':r,'presentation_hash':k.lower()*64}
 a,b,c=p('A',(0,0,-1)),p('B',(0,0,-1)),p('C',(0,0,-2))
 close(metric([a,b],'A'*14)[0],[1,.5,.75]);close(metric([c,a,b],'A'*14)[0],[1,0,(.5+1/3)/2])
 close(metric([a,a,b],'A'*14)[0],[1,.5,.75]);close(metric([],'A'*14)[0],[0,0,0]);return 4
def bootstrap(values,groups):
 unique=np.unique(groups);rng=np.random.default_rng(20261117);sums=np.stack([values[groups==g].sum(0) for g in unique]);n=np.array([(groups==g).sum() for g in unique])
 draws=rng.integers(len(unique),size=(1000,len(unique)));w=np.stack([np.bincount(x,minlength=len(unique)) for x in draws])
 v=((w@sums.reshape(len(unique),-1))/(w@n)[:,None]).reshape((1000,)+values.shape[1:]);return np.quantile(v,[.025,.975],axis=0)
def main():
 assert not (HERE/'FREEZE.json').exists()
 sys.path.insert(0,str(ROOT/'experiments/pubchem_membership_20261116'));import check_membership as limits
 limits.MEMORY_LIMIT=1024**3;control=limits.resource_limits();done=threading.Event()
 def watchdog():
  while not done.wait(.1):
   if time.process_time()-T0>=28:os._exit(124)
 threading.Thread(target=watchdog,daemon=True).start();ntoys=toys()
 s=read(EVAL/'SUMMARY.json');ef=read(EVAL/'FREEZE.json');seal=read(GEN/'PRODUCTS_FREEZE.json');gf=read(GEN/'GENERATION_FREEZE.json')
 assert s['status']=='COMPLETE' and s['query_truth_opened'] and ef['before_query_truth_and_historical_outcomes']
 assert sha(EVAL/'FREEZE.json')==s['freeze_sha256'] and sha(EVAL/'evaluate.py')==ef['code_sha256'] and sha(EVAL/'PROTOCOL.txt')==ef['protocol_sha256']
 assert sha(GEN/'PRODUCTS_FREEZE.json')==ef['products_freeze_sha256'] and sha(GEN/'GENERATION_FREEZE.json')==seal['phase2_freeze_sha256']
 assert sha(GEN/'generate.py')==seal['code_sha256']==gf['code_sha256'] and sha(GEN/'GENERATION_PROTOCOL.txt')==seal['protocol_sha256']
 assert seal['records']==903 and seal['queries']==301 and tuple(seal['arms'])==ARMS
 files={'eval_summary':EVAL/'SUMMARY.json','eval_freeze':EVAL/'FREEZE.json','seal':GEN/'PRODUCTS_FREEZE.json','gen_freeze':GEN/'GENERATION_FREEZE.json',
        'query_ids':QUERY/'data/query_ids.json','query_meta':QUERY/'data/query_metadata.npz','metrics':EVAL/'data/query_metrics.npz',
        'reference_manifest':DATA/'reference_manifest.json','reference_meta':DATA/'reference_metadata.npz','reference_groups':DATA/'reference_groups.jsonl',
        'truth':FS/'data/dev_truth.json','anchor_freeze':GEN/'ANCHOR_CONTROL_FREEZE.json'}
 assert sha(files['metrics'])==s['private_metrics_sha256'] and sha(files['truth'])==TRUTH_SHA
 assert sha(files['query_ids'])==seal['query_ids_sha256'] and sha(files['query_meta'])==seal['query_metadata_sha256']
 assert sha(files['reference_manifest'])==seal['reference_manifest_sha256'];rm=read(files['reference_manifest'])
 for name,entry in rm['files'].items():assert sha(DATA/name)==entry['sha256']
 for name,entry in seal['files'].items():
  assert Path(name).name==name;p=DATA/name;assert sha(p)==entry['sha256'] and p.stat().st_size==entry['bytes'];files[name]=p
 for name in ('reference_groups','reference_metadata'):assert sha(DATA/(name+('.jsonl' if name=='reference_groups' else '.npz')))==gf['source_hashes'][name]
 af=read(files['anchor_freeze']);assert sha(DATA/'ranked_anchors.jsonl')==af['ranked_anchors_sha256'] and sha(DATA/'structure_permutation.npy')==af['structure_permutation_npy_sha256']
 assert af['structure_permutation_sha256']==seal['structure_permutation_sha256']
 assert af['before_product_generation'] and not af['query_truth_read']
 pins={k:sha(p) for k,p in files.items()}
 save(HERE/'FREEZE.json',{'code_sha256':sha(__file__),'protocol_sha256':sha(HERE/'PROTOCOL.txt'),'input_hashes':pins,
      'before_auditor_private_values':True,'producer_truth_already_opened':True,'prior_cpu_seconds':s['measured_current_phase_cpu_seconds'],
      'cpu_cap':30,'controls':control,'toy_cases':ntoys})
 ids=read(files['query_ids']);assert len(ids)==len(set(ids))==301 and ids==sorted(ids)
 assert np.array_equal(np.load(DATA/'query_indices.npy',allow_pickle=False),np.arange(301))
 with np.load(files['query_meta'],allow_pickle=False) as z:groups=z['group'];domain=z['domain_ok']
 with np.load(files['reference_meta'],allow_pickle=False) as z:perm=z['structure_permutation'];rg=z['group_id'];mass=z['neutral_mass_structure']
 assert np.array_equal(perm,np.load(DATA/'structure_permutation.npy',allow_pickle=False)) and np.array_equal(np.sort(perm),np.arange(52189))
 assert hashlib.sha256(np.asarray(perm,dtype='<i4').tobytes()).hexdigest()==seal['structure_permutation_sha256']
 expected_perm=np.arange(52189);members_seen=set()
 for row in rows(files['reference_groups']):
  members=row['hash_ordered_members'];assert len(set(members))==len(members) and not members_seen.intersection(members);members_seen.update(members)
  assert members==sorted(members,key=lambda i:hashlib.sha256(('TG02|structure-permutation|'+str(i)).encode()).hexdigest())
  assert np.all(rg[members]==row['group'])
  if len(members)>1:expected_perm[members]=members[1:]+members[:1]
 assert np.array_equal(expected_perm,perm) and np.array_equal(rg,rg[perm])
 moved=perm!=np.arange(52189);assert np.allclose(mass[moved],mass[perm[moved]],rtol=0,atol=1e-9)
 ranked={};effective=0;changed_total=0
 for row in rows(DATA/'ranked_anchors.jsonl'):
  q=row['query'];assert q in range(301) and q not in ranked
  a=row['cos_ids'];b=row['mapped_ids'];p=row['prior_ids']
  assert len(a)<=25 and len(p)<=25 and len(set(a))==len(a) and len(set(p))==len(p)
  assert b==perm[a].tolist() and len(row['cos_priorities'])==len(a) and len(row['prior_mass_priorities'])==len(p)
  n=sum(i!=j for i,j in zip(a,b));active=len(a)==25 and n>=13
  assert n==row['changed_count'] and row['effective']==active
  effective+=active;changed_total+=n;ranked[q]=row
 assert set(ranked)==set(range(301)) and effective==seal['graph_effectiveness']['queries_with_at_least13_changed_of25']
 assert af['graph_effectiveness']==seal['graph_effectiveness'] and seal['graph_effectiveness']['gate_pass']==(effective>=50)
 # Producer has already opened these exact301 labels. Decode only key scalars.
 raw=files['truth'].read_bytes();truth=[]
 for q in ids:
  item=re.findall(rb'(?:\{|,)\s*'+re.escape(json.dumps(q).encode())+rb'\s*:\s*\{([^{}]*)\}',raw);assert len(item)==1
  key=re.findall(rb'"key"\s*:\s*"([A-Z]{14})"',item[0]);assert len(key)==1;truth.append(key[0].decode('ascii'))
 assert len(set(truth))==301
 records={};counts={a:collections.Counter() for a in ARMS};needed={};changed_sets=0
 for row in rows(DATA/'products.jsonl'):
  arm,q=row['arm'],row['query'];assert arm in ARMS and q in range(301) and (arm,q) not in records
  assert len(row['products'])<=25 and 0<=row['attempts']<=4096 and isinstance(row['truncated'],bool)
  assert bool(row['products'])==(row.get('abstention') is None)
  for p in row['products']:
   if p['smiles'] in needed:assert needed[p['smiles']]==p['metric_key']
   needed[p['smiles']]=p['metric_key'];assert p['paths']
   anchor_ids=ranked[q]['prior_ids'] if arm=='PRIOR_MASS' else ranked[q]['cos_ids']
   priorities=ranked[q]['prior_mass_priorities'] if arm=='PRIOR_MASS' else ranked[q]['cos_priorities']
   for path in p['paths']:
    i,j,rank=path['spectral_reference'],path['structure_reference'],path['anchor_rank']
    assert 0<=rank<len(anchor_ids) and anchor_ids[rank]==i and priorities[rank]==path['priority']
    assert j==(int(perm[i]) if arm=='GRAPH_ASSOC_CONTROL' else i)
  records[arm,q]=row
 assert len(records)==903
 cache_hits={}
 for row in rows(DATA/'metric_cache.jsonl'):
  if row['smiles'] in needed:
   assert row['metric_key']==needed[row['smiles']];cache_hits[row['smiles']]=row['metric_key']
 assert cache_hits==needed
 values=np.zeros((301,3,3));lengths=np.zeros((301,3),int)
 for q in range(301):
  for j,arm in enumerate(ARMS):
   row=records[arm,q];values[q,j],n=metric(row['products'],truth[q]);lengths[q,j]=n
   counts[arm].update(queries=1,products_emitted=len(row['products']),unique_products=n,alias_duplicates=len(row['products'])-n,
        abstentions=int(n==0),truncated_queries=int(row['truncated']),attempts=row['attempts'])
  changed_sets+={p['metric_key'] for p in records[ARMS[0],q]['products']}!={p['metric_key'] for p in records[ARMS[2],q]['products']}
 with np.load(files['metrics'],allow_pickle=False) as z:
  assert np.array_equal(z['query_index'],np.arange(301)) and z['query_id'].tolist()==ids and z['true_metric_key'].tolist()==truth
  assert np.array_equal(z['group'],groups) and np.array_equal(z['list_lengths'],lengths) and z['arms'].tolist()==list(ARMS);close(z['metrics'],values)
 means=values.mean(0);hits=values[:,:,0].sum(0).astype(int);cos_groups=len(np.unique(groups[values[:,0,0]>0]))
 numeric=bool(hits[0]>=10 and cos_groups>=4);assert numeric==s['cosine_absolute_gate_pass'];comparisons={}
 for j,a in enumerate(ARMS):
  close(means[j],s['arms'][a]['means']);assert dict(counts[a])==s['arms'][a]['counts']
  if not j:continue
  delta=values[:,0]-values[:,j];resc=int(((values[:,0,0]==1)&(values[:,j,0]==0)).sum());lost=int(((values[:,0,0]==0)&(values[:,j,0]==1)).sum());net=int(hits[0]-hits[j])
  c=s['comparisons'][a];assert (net,resc,lost)==(c['net_coverage_queries'],c['coverage_rescues'],c['coverage_losses'])
  close(delta.mean(0),c['mean_metric_differences']);close(bootstrap(delta,groups),c['paired_group_bootstrap95'])
  passed=net>=5 and float(delta[:,2].mean())>=.01;assert passed==c['numeric_gate_pass'];numeric=numeric and passed
  comparisons[a]={'net_coverage':net,'rescues':resc,'losses':lost,'delta_mrr':float(delta[:,2].mean()),'numeric_gate_pass':bool(passed)}
 close(bootstrap(values,groups),s['descriptive_group_bootstrap95'])
 overall=bool(numeric and effective>=50);decision='CONTROL_INSUFFICIENT' if effective<50 else ('PASS_ALL301_DEVELOPMENT_GATE' if overall else 'NO_PASS')
 assert overall==s['generation_gate_pass'] and numeric==s['numerical_outcome_gate_pass'] and (effective>=50)==s['graph_effectiveness_gate_pass']
 assert decision==s['decision'] and s['graph_effective_queries']==effective and s['graph_changed_anchor_assignments']==changed_total
 assert s['queries']==301 and s['groups']==len(np.unique(groups)) and s['cosine_covered_queries']==hits[0] and s['cosine_covered_groups']==cos_groups
 historical=s.get('historical_V589',{});historical_checked=False
 if historical.get('status')=='VALIDATED_HISTORICAL301_CACHE':
  hp=FS/'data/evaluation/per_identity.jsonl';assert sha(hp)==historical['cached_rows_sha256'];found={}
  with hp.open('rb') as f:
   for line in f:
    qa=re.findall(rb'"query"\s*:\s*("(?:[^"\\]|\\.)*")',line);va=re.findall(rb'"V589"\s*:\s*(\{[^{}]*\})',line);assert len(qa)==len(va)==1
    q=json.loads(qa[0]);v=json.loads(va[0]);assert q in ids and q not in found;rank=int(v['rank_min']);assert rank==v['rank_max'] and 0<=rank<=25;found[q]=rank>0
  old=np.asarray([found[q] for q in ids]);cos=values[:,0,0]>0
  assert int(old.sum())==historical['historical_covered_queries'] and int((old|cos).sum())==historical['oracle_union_covered_queries']
  assert int((cos&~old).sum())==historical['COS_covered_historically_missing'] and int((old&~cos).sum())==historical['historical_only_covered'];historical_checked=True
 for k,p in files.items():assert sha(p)==pins[k]
 elapsed=time.process_time()-T0;total=s['measured_current_phase_cpu_seconds']+elapsed+1;assert elapsed<30 and total<3600
 output={'status':'PASS_INDEPENDENT_ALL301_ENDPOINT_AUDIT','decision':decision,'generation_gate_pass':overall,'numeric_gate_pass':bool(numeric),
    'queries':301,'groups':len(np.unique(groups)),'records':903,'covered_queries':dict(zip(ARMS,hits.tolist())),
    'means':dict(zip(ARMS,means.tolist())),'comparisons':comparisons,'cosine_covered_groups':cos_groups,
    'graph_effective_queries':effective,'graph_changed_anchor_assignments':changed_total,'queries_with_changed_product_set':changed_sets,
    'abstentions':{a:counts[a]['abstentions'] for a in ARMS},'truncations':{a:counts[a]['truncated_queries'] for a in ARMS},
    'bootstrap_reproduced':True,'historical_V589_secondary_verified':historical_checked,'historical_V589':historical,
    'cpu_seconds':elapsed,'prior_current_phase_cpu_seconds':s['measured_current_phase_cpu_seconds'],'phase_cpu_with_one_second_reserve':total,
    'memory':limits.memory(),'freeze_sha256':sha(HERE/'FREEZE.json'),'chemistry_calls':0,'gpu_used':False,'cloud_usd':0}
 save(HERE/'VALIDATION.json',output);done.set();print(json.dumps(output),flush=True)
if __name__=='__main__':main()
