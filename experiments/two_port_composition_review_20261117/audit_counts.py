"""Independent TC01 artifact arithmetic; no molecular software or peaks."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import time
START=time.process_time()
import collections,hashlib,itertools,json,re,sqlite3,sys,threading
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
RUN=ROOT/'experiments/two_port_composition_20261117';DATA=RUN/'data'
TS=ROOT/'experiments/structural_transform_multiadduct_20261117';BD=TS/'data/bundle'
PAT=re.compile(rb',"index":([0-9]+),"key":"[A-Z]{14}"}\s*$')

def guard():
 if time.process_time()-START>=145:raise TimeoutError('Independent audit150CPU cap')
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for chunk in iter(lambda:f.read(1<<20),b''):guard();h.update(chunk)
 return h.hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def rows(path):
 with Path(path).open(encoding='utf-8') as f:
  for line in f:guard();yield json.loads(line)
def save(path,value):Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
class Components:
 def __init__(self,ids):self.p={i:i for i in ids}
 def root(self,i):
  while i!=self.p[i]:self.p[i]=self.p[self.p[i]];i=self.p[i]
  return i
 def join(self,a,b):
  a,b=self.root(a),self.root(b)
  if a!=b:self.p[max(a,b)]=min(a,b)
def core_groups(db):
 cursor=db.execute('SELECT core,id,var,kind FROM descriptions ORDER BY core,id,var')
 for core,records in itertools.groupby(cursor,key=lambda x:x[0]):
  guard();group=collections.defaultdict(set);kinds=set()
  for _,i,v,k in records:group[i].add(v);kinds.add(k)
  assert len(kinds)==1
  yield core,group,next(iter(kinds))
def endpoint_delta(a,b):return {z:b.get(z,0)-a.get(z,0) for z in a.keys()|b.keys() if b.get(z,0)!=a.get(z,0)}

def main():
 assert not (HERE/'AUDIT_FREEZE.json').exists(),'Preserve previous audit attempt'
 sys.path.insert(0,str(ROOT/'experiments/pubchem_membership_20261116'));import check_membership as limits
 limits.MEMORY_LIMIT=2*1024**3;controls=limits.resource_limits();done=threading.Event()
 def monitor():
  while not done.wait(.1):
   if time.process_time()-START>=149:os._exit(124)
 threading.Thread(target=monitor,daemon=True).start()
 summary=read(RUN/'SUMMARY.json');freeze=read(RUN/'FREEZE.json')
 assert summary['status'] in ('COMPLETE_GATE_PASS','COMPLETE_OPPORTUNITY_INSUFFICIENT','COMPLETE_WITH_UNKNOWN_NO_PARTITION','TECH_INCOMPLETE_UNKNOWN_NO_PARTITION_OR_FIT')
 complete=summary['status'] in ('COMPLETE_GATE_PASS','COMPLETE_OPPORTUNITY_INSUFFICIENT')
 assert sha(RUN/'census.py')==freeze['code_sha256'] and sha(RUN/'PROTOCOL.txt')==freeze['protocol_sha256']
 sources={'bundle_manifest':BD/'bundle_manifest.json','identity_metadata':BD/'identity_metadata.npz','spectra':BD/'spectra.npz',
          'parents':TS/'data/parents.jsonl','ts03_summary':TS/'SUMMARY.json'}
 for name,path in sources.items():assert sha(path)==freeze['source_hashes'][name]
 pins={'producer_summary':sha(RUN/'SUMMARY.json'),'producer_freeze':sha(RUN/'FREEZE.json')}
 if complete:
  for name,pin in summary['outputs'].items():assert Path(name).name==name and sha(DATA/name)==pin
 else:
  assert not summary.get('gate_pass',False)
  for path in DATA.iterdir():
   if path.is_file():pins['data/'+path.name]=sha(path)
 save(HERE/'AUDIT_FREEZE.json',{'code_sha256':sha(__file__),'protocol_sha256':sha(HERE/'AUDIT_PROTOCOL.txt'),
      'input_pins':pins,'before_private_artifacts':True,'producer_status':summary['status'],'prior_cpu_seconds':summary['cpu_seconds'],
      'controls':controls,'audit_cap':150,'phase_cap':1800,'chemistry_recomputed':False})
 with np.load(sources['identity_metadata'],allow_pickle=False) as z:oldsplit=z['split'];oldcomp=z['component']
 wanted=set(map(int,np.flatnonzero(oldsplit==0)));assert len(wanted)==41854
 order=np.load(DATA/'prescribed_order.npy',allow_pickle=False).tolist();assert len(order)==len(set(order))==41854 and set(order)==wanted
 roster=read(DATA/'ROSTER_FREEZE.json');assert roster['order_sha256']==sha(DATA/'prescribed_order.npy') and roster['identities']==41854
 keys={};original_one={}
 with sources['parents'].open('rb') as f:
  for line in f:
   guard();m=PAT.search(line);assert m is not None;i=int(m.group(1))
   if i not in wanted:continue
   r=json.loads(line);assert r['index']==i and r['status']=='COMPLETE' and i not in keys;keys[i]=r['key']
   if complete:
    desc=collections.defaultdict(set)
    for c,v in r['decompositions']:desc[c].add(v)
    original_one[i]=desc
 assert set(keys)==wanted and order==sorted(wanted,key=lambda i:digest('TC01|parent|'+keys[i]))
 db=sqlite3.connect((DATA/'inventory.sqlite').as_uri()+'?mode=ro',uri=True)
 db.execute('PRAGMA query_only=ON');db.execute('PRAGMA cache_size=-8192');db.set_progress_handler(lambda:int(time.process_time()-START>=145),10000)
 counts=collections.Counter();seen=[];inventories={};outside=set();unknown=set()
 for r in rows(DATA/'parents.jsonl'):
  i=r['index'];assert i==order[len(seen)] and r['key']==keys[i];seen.append(i)
  st=r['status'];assert st=='COMPLETE' or st=='OUTSIDE_DOMAIN' or st.startswith('UNKNOWN')
  counts[st]+=1;descs=r['decompositions'];counts['descriptions']+=len(descs);counts['parents_with_description']+=bool(descs)
  if st=='COMPLETE':
   counts['cut_pairs_examined']+=r['eligible_cut_pairs'];inventories[i]={int(z):int(n) for z,n in r['elemental_inventory'].items()}
   actual=db.execute('SELECT core,var,kind FROM descriptions WHERE id=? ORDER BY core,var',(i,)).fetchall()
   assert actual==sorted(map(tuple,descs)) and len(actual)==len(set(actual))
  else:
   assert not descs
   (unknown if st.startswith('UNKNOWN') else outside).add(i)
 assert db.execute('SELECT COUNT(*) FROM descriptions').fetchone()[0]==counts['descriptions']
 if not complete:
  if 'counts' in summary:assert dict(counts)==summary['counts']
  assert len(seen)==summary['parents_completed'] and len(unknown)==summary['parents_unknown']
  result={'status':'PASS_PRESERVED_INCOMPLETE_SCOPE','producer_status':summary['status'],'gate_pass':False,
          'prescribed':41854,'saved_parents':len(seen),'unexamined_unknown':41854-len(seen),'observed_unknown':len(unknown),
          'known_outside_domain':len(outside),'counts':dict(counts),'absence_or_negative_conclusion_permitted':False}
 else:
  assert set(seen)==wanted and not unknown and dict(counts)==summary['counts']
  dsu=Components(wanted);first={}
  for i in wanted:dsu.join(first.setdefault(int(oldcomp[i]),i),i)
  ncores=shared=0
  for core,bucket,kind in core_groups(db):
   ncores+=1;ids=sorted(bucket);shared+=len(ids)>1
   for i in ids[1:]:dsu.join(ids[0],i)
  cgroups=collections.defaultdict(list)
  for i in wanted:cgroups[dsu.root(i)].append(i)
  expected_comp={};expected_split={}
  for members in cgroups.values():
   name=min(keys[i] for i in members);split=int(int(digest('TC01|split|'+name),16)%5==0)
   for i in members:expected_comp[i]=name;expected_split[i]=split
  part=read(DATA/'partition.json');assert part['closed_before_rules'] and part['validation_code']==1
  assert {int(i):v for i,v in part['component'].items()}==expected_comp and {int(i):v for i,v in part['split'].items()}==expected_split
  assert part['components']==len(cgroups)==summary['components_after_two_port_union']
  assert ncores==summary['unique_cores'] and shared==summary['cores_shared_multiple_identities']
  assert max(map(len,cgroups.values()))==summary['largest_component']
  assert sum(v==0 for v in expected_split.values())==summary['fit_identities'] and sum(expected_split.values())==summary['validation_identities']
  with np.load(sources['spectra'],allow_pickle=False) as z:vid=z['identity'];vacq=z['acquisition']
  acq=collections.defaultdict(set)
  for i,a in zip(vid,vacq):
   if int(i) in wanted:acq[int(i)].add(int(a))
  pairs={};fitcores=set();certificate_expected=0
  for core,bucket,kind in core_groups(db):
   for a,b in itertools.combinations(sorted(bucket),2):
    guard()
    alternatives={(va,vb) for va in bucket[a] for vb in bucket[b] if va!=vb}
    if not alternatives:continue
    compatible=bool(acq[a]&acq[b]);oldrel=any(any(x!=y for x in original_one[a][c] for y in original_one[b][c]) for c in original_one[a].keys()&original_one[b].keys())
    oldvalue=pairs.setdefault((a,b),(compatible,oldrel));assert oldvalue==(compatible,oldrel)
    assert expected_split[a]==expected_split[b] and expected_comp[a]==expected_comp[b]
    actual=db.execute('SELECT va,vb,kind,split FROM certificates WHERE a=? AND b=? AND core=?',(a,b,core)).fetchall()
    expected={(x,y,kind,expected_split[a]) for x,y in alternatives} if compatible else set()
    assert set(actual)==expected and len(actual)==len(expected);certificate_expected+=len(expected)
    if compatible and expected_split[a]==0:fitcores.add(core)
  del original_one,acq,vid,vacq
  assert certificate_expected==db.execute('SELECT COUNT(*) FROM certificates').fetchone()[0]==summary['compatible_certificates']
  totals=collections.Counter();saved_pairs={}
  for r in rows(DATA/'pairs.jsonl'):
   a,b=r['a'],r['b'];assert a<b and (a,b) in pairs and (a,b) not in saved_pairs;saved_pairs[a,b]=r
   compatible,oldrel=pairs[a,b];assert (r['compatible'],r['one_port_overlap'],r['split'])==(compatible,oldrel,expected_split[a])
   totals['structural_pairs']+=1;totals['one_port_overlap']+=oldrel;totals['two_only']+=not oldrel
   if compatible:
    prefix='validation' if expected_split[a] else 'fit';totals[prefix+'_compatible']+=1;totals[prefix+'_compatible_two_only']+=not oldrel
  assert set(saved_pairs)==set(pairs) and dict(totals)==summary['pair_totals'];del saved_pairs
  aliases={};rules={};swapmap={}
  for r in rows(DATA/'fit_rules.jsonl'):
   key=(r['Va'],r['Vb']);orbit=list(map(tuple,r['port_orbit']));assert key==min(orbit) and orbit==sorted(set(orbit)) and len(orbit) in (1,2) and key not in rules
   rules[key]=r['frequency_train_pairs'];assert rules[key]>0
   for pair in orbit:
    assert pair not in aliases or aliases[pair]==key;aliases[pair]=key
   if len(orbit)==1:links=((orbit[0][0],orbit[0][0]),(orbit[0][1],orbit[0][1]))
   else:links=tuple(zip(orbit[0],orbit[1]))
   for x,y in links:
    for a,b in ((x,y),(y,x)):
     assert a not in swapmap or swapmap[a]==b;swapmap[a]=b
  for a,b in swapmap.items():assert swapmap[b]==a
  support=collections.defaultdict(set);valdirs=set();covered=set();newcovered=set();rule_deltas={}
  for a,b,va,vb,split in db.execute('SELECT a,b,va,vb,split FROM certificates'):
   guard()
   for source,target,x,y in ((a,b,va,vb),(b,a,vb,va)):
    if (x,y) in aliases:
     key=aliases[x,y];delta=endpoint_delta(inventories[source],inventories[target])
     assert key not in rule_deltas or rule_deltas[key]==delta;rule_deltas[key]=delta
    if split==0:
     assert (x,y) in aliases;support[aliases[x,y]].add((source,target))
    else:
     valdirs.add((source,target))
     if (x,y) in aliases:
      covered.add((source,target))
      if not pairs[min(a,b),max(a,b)][1]:newcovered.add((source,target))
  assert set(support)==set(rules) and {k:len(v) for k,v in support.items()}==rules
  expected_support=sum(map(len,support.values()));actual_seen=0
  for va,vb,a,b in db.execute('SELECT va,vb,source,target FROM rule_support'):
   guard();assert (va,vb) in support and (a,b) in support[va,vb];support[va,vb].remove((a,b));actual_seen+=1
  assert actual_seen==expected_support and not any(support.values());del support
  actual_rules={(va,vb):n for va,vb,n in db.execute('SELECT va,vb,frequency FROM rules')};assert actual_rules==rules
  saved_val=set()
  for r in rows(DATA/'validation_ceiling.jsonl'):
   a,b=r['source'],r['target'];assert (a,b) in valdirs and (a,b) not in saved_val;saved_val.add((a,b))
   assert r['component']==expected_comp[b] and r['two_only']==(not pairs[min(a,b),max(a,b)][1])
   assert r['fit_vocabulary_reachable']==((a,b) in covered)
  assert saved_val==valdirs
  targets={b for a,b in covered};newtargets={b for a,b in newcovered};newcomps={expected_comp[i] for i in newtargets}
  checks={'fit_core_count':len(fitcores),'fit_rule_count':len(rules),'validation_directed_pairs':len(valdirs),
          'validation_directed_pairs_reachable':len(covered),'validation_unique_targets_reachable':len(targets),
          'validation_two_only_directed_pairs_reachable':len(newcovered),'validation_two_only_targets_reachable':len(newtargets),
          'validation_two_only_components_reachable':len(newcomps)}
  for k,v in checks.items():assert summary[k]==v
  passed=totals['fit_compatible']>=300 and len(fitcores)>=50 and len(newtargets)>=100 and len(newcomps)>=20
  assert passed==summary['gate_pass'] and summary['status']==('COMPLETE_GATE_PASS' if passed else 'COMPLETE_OPPORTUNITY_INSUFFICIENT')
  result={'status':'PASS_INDEPENDENT_TC01_COUNTS','producer_status':summary['status'],'gate_pass':passed,'prescribed':41854,
          'components':len(cgroups),'pair_totals':dict(totals),'counts':dict(counts),'fit_unique_directed_rule_support':expected_support,
          **checks,'port_orbit_internal_consistency':True,'signed_parent_delta_consistent_per_rule':True,
          'chemical_orbit_not_recomputed':True,'oracle_neighbor_provided':True}
 db.close()
 assert sha(RUN/'SUMMARY.json')==pins['producer_summary'] and sha(RUN/'FREEZE.json')==pins['producer_freeze']
 elapsed=time.process_time()-START;phase=summary['cpu_seconds']+elapsed+1;assert elapsed<150 and phase<1800
 result.update(cpu_seconds=elapsed,prior_phase_cpu_seconds=summary['cpu_seconds'],phase_cpu_with_one_second_reserve=phase,
               memory=limits.memory(),audit_freeze_sha256=sha(HERE/'AUDIT_FREEZE.json'),development301_read=False,
               molecular_software_calls=0,spectral_peaks_read=False,gpu_used=False,cloud_usd=0)
 save(HERE/'VALIDATION.json',result);done.set();print(json.dumps(result),flush=True)
if __name__=='__main__':main()
