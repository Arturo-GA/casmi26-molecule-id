"""TC01 bounded TRAIN-only, exact two-port inventories and compositional ceiling."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import time
CPU0=time.process_time();WALL0=time.monotonic()
import collections,ctypes,hashlib,itertools,json,re,sqlite3,sys
from pathlib import Path
import numpy as np
from rdkit import Chem,rdBase
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];DATA=HERE/'data'
TS3=ROOT/'experiments/structural_transform_multiadduct_20261117';BUNDLE=TS3/'data/bundle'
sys.path.insert(0,str(ROOT/'experiments/pubchem_membership_20261116'));import check_membership as limits
sys.path.insert(0,str(ROOT/'experiments/structural_transform_pairs_20261117'));import census as old
STATE={'stage':'initializing','parents_completed':0,'parents_unknown':0};DB=None
TAG='TC01';CUT_LIMIT=8192;PAIR_LIMIT=500000
SWAP_CACHE={}

def guard():
    if time.process_time()-CPU0>=1630:raise TimeoutError('TC01 worker1630CPU plus audit150 and margin20')

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):guard();h.update(b)
    return h.hexdigest()

def digest(text):return hashlib.sha256(text.encode()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def save(path,value):
    path=Path(path);tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(tmp,path)
def draw(text,mod):return int.from_bytes(hashlib.sha256(text.encode()).digest(),'big')%mod
def text(m):return Chem.MolToSmiles(m,canonical=True,isomericSmiles=True)
def heavy(m):return sum(a.GetAtomicNum()>1 for a in m.GetAtoms())

def inventory(m):
    full=Chem.AddHs(m);v=collections.Counter(a.GetAtomicNum() for a in full.GetAtoms() if a.GetAtomicNum()!=0)
    return dict(v),sum(a.GetFormalCharge() for a in full.GetAtoms())

def delta(a,b):return {z:b.get(z,0)-a.get(z,0) for z in set(a)|set(b) if b.get(z,0)!=a.get(z,0)}

def swapped(m):
    out=Chem.Mol(m)
    for a in out.GetAtoms():
        if a.GetAtomicNum()==0:
            assert a.GetIsotope() in (1,2);a.SetIsotope(3-a.GetIsotope())
    return out

def joint_ports(core,var):
    orbit={(text(core),text(var)),(text(swapped(core)),text(swapped(var)))}
    minimum=min(c for c,v in orbit)
    return sorted((c,v) for c,v in orbit if c==minimum)

def swap_text(value):
    if value not in SWAP_CACHE:SWAP_CACHE[value]=text(swapped(Chem.MolFromSmiles(value)))
    return SWAP_CACHE[value]

def rule_key(va,vb):
    return min((va,vb),(swap_text(va),swap_text(vb)))

def reconstruct(core,var):
    cm,vm=Chem.MolFromSmiles(core),Chem.MolFromSmiles(var)
    assert cm is not None and vm is not None
    for m in (cm,vm):
        d=[a for a in m.GetAtoms() if a.GetAtomicNum()==0]
        assert len(d)==2 and {a.GetIsotope() for a in d}=={1,2}
        assert all(a.GetDegree()==1 and a.GetBonds()[0].GetBondType()==Chem.BondType.SINGLE for a in d)
    assert len(Chem.GetMolFrags(vm))==1 and len(Chem.GetMolFrags(cm)) in (1,2)
    for frag in Chem.GetMolFrags(cm):assert any(cm.GetAtomWithIdx(i).GetAtomicNum()==0 for i in frag)
    m=Chem.CombineMols(cm,vm);ports=collections.defaultdict(list);dummies=[]
    for a in m.GetAtoms():
        if a.GetAtomicNum()==0:ports[a.GetIsotope()].append(a.GetNeighbors()[0].GetIdx());dummies.append(a.GetIdx())
    rw=Chem.RWMol(m)
    for p in (1,2):
        a,b=ports[p];assert a!=b and rw.GetBondBetweenAtoms(a,b) is None;rw.AddBond(a,b,Chem.BondType.SINGLE)
    for d in sorted(dummies,reverse=True):rw.RemoveAtom(d)
    rebuilt=rw.GetMol();Chem.SanitizeMol(rebuilt);Chem.RemoveStereochemistry(rebuilt)
    assert len(Chem.GetMolFrags(rebuilt))==1 and sum(a.GetFormalCharge() for a in rebuilt.GetAtoms())==0
    assert all(a.GetAtomicNum()>0 and not a.GetNumRadicalElectrons() and not a.GetIsotope() for a in rebuilt.GetAtoms())
    return text(rebuilt)

def describe(parent):
    mol=Chem.MolFromSmiles(parent);assert mol is not None
    Chem.RemoveStereochemistry(mol);assert text(mol)==parent
    if len(Chem.GetMolFrags(mol))!=1 or any(a.GetAtomicNum()==0 or a.GetIsotope() or a.GetNumRadicalElectrons() for a in mol.GetAtoms()) or sum(a.GetFormalCharge() for a in mol.GetAtoms()):
        return {'status':'OUTSIDE_DOMAIN','decompositions':[]}
    inv,q=inventory(mol);assert q==0
    atoms={a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum()>1};n=len(atoms)
    bonds=[b for b in mol.GetBonds() if b.GetBondType()==Chem.BondType.SINGLE and not b.GetIsAromatic() and b.GetBeginAtomIdx() in atoms and b.GetEndAtomIdx() in atoms]
    potential=len(bonds)*(len(bonds)-1)//2
    if potential>CUT_LIMIT:return {'status':'UNKNOWN_CUT_LIMIT','decompositions':[],'eligible_cut_pairs':potential}
    adjacency={i:[] for i in atoms}
    for b in mol.GetBonds():
        a,c=b.GetBeginAtomIdx(),b.GetEndAtomIdx()
        if a in atoms and c in atoms:adjacency[a].append((c,b.GetIdx()));adjacency[c].append((a,b.GetIdx()))
    descriptions=set();checked=0;fragmentations=0
    for ba,bb in itertools.combinations(bonds,2):
        checked+=1
        if checked%128==0:guard()
        blocked={ba.GetIdx(),bb.GetIdx()};remaining=set(atoms);components=[]
        while remaining:
            seed=next(iter(remaining));remaining.remove(seed);stack=[seed];component={seed}
            while stack:
                for neighbor,b in adjacency[stack.pop()]:
                    if b not in blocked and neighbor in remaining:remaining.remove(neighbor);component.add(neighbor);stack.append(neighbor)
            components.append(component)
        if len(components) not in (2,3):continue
        variables=[]
        for component in components:
            nv=len(component);nc=n-nv
            if not(1<=nv<=6 and nc>=10 and 10*nc>=7*n):continue
            if all((b.GetBeginAtomIdx() in component)!=(b.GetEndAtomIdx() in component) for b in (ba,bb)):variables.append(component)
        if not variables:continue
        fragmentations+=1;cut=Chem.FragmentOnBonds(mol,[ba.GetIdx(),bb.GetIdx()],addDummies=True,dummyLabels=[(1,1),(2,2)])
        mapping=[];pieces=Chem.GetMolFrags(cut,asMols=True,sanitizeFrags=True,fragsMolAtomMapping=mapping)
        for variable_atoms in variables:
            vi=next(i for i,indices in enumerate(mapping) if set(indices)&atoms==variable_atoms)
            var=pieces[vi];other=[p for i,p in enumerate(pieces) if i!=vi];core=other[0]
            for p in other[1:]:core=Chem.CombineMols(core,p)
            assert len(Chem.GetMolFrags(core)) in (1,2)
            ci,cq=inventory(core);vv,vq=inventory(var)
            assert {z:ci.get(z,0)+vv.get(z,0) for z in set(ci)|set(vv)}==inv and cq+vq==0
            for cs,vs in joint_ports(core,var):
                assert reconstruct(cs,vs)==parent,'Exact source graph reconstruction failed'
                descriptions.add((cs,vs,len(other)))
    return {'status':'COMPLETE','decompositions':sorted(descriptions),'eligible_cut_pairs':potential,
            'fragmentations':fragmentations,'elemental_inventory':inv,'heavy_atoms':n}

def toys():
    a=text(Chem.MolFromSmiles('c1ccccc1Oc1ccccc1'));b=text(Chem.MolFromSmiles('c1ccccc1Nc1ccccc1'))
    da,db=describe(a),describe(b);common={c for c,v,k in da['decompositions']}&{c for c,v,k in db['decompositions']}
    assert common and any(k==2 for c,v,k in da['decompositions'])
    ring=describe(text(Chem.MolFromSmiles('c1ccccc1C1CCCCC1')));assert any(k==1 for c,v,k in ring['decompositions'])
    m=Chem.MolFromSmiles(a);reverse=Chem.RenumberAtoms(m,list(reversed(range(m.GetNumAtoms()))))
    assert describe(text(reverse))['decompositions']==da['decompositions']
    for c,v,k in da['decompositions']:
        assert joint_ports(Chem.MolFromSmiles(c),Chem.MolFromSmiles(v))==joint_ports(swapped(Chem.MolFromSmiles(c)),swapped(Chem.MolFromSmiles(v)))
    sym=Chem.MolFromSmiles('[1*]c1ccccc1.[2*]c1ccccc1');asym=Chem.MolFromSmiles('[1*]CO[2*]')
    orbit=joint_ports(sym,asym);assert len(orbit)==2 and len({reconstruct(c,v) for c,v in orbit})==1
    assert rule_key('[1*]O[2*]','[1*]CO[2*]')==rule_key(swap_text('[1*]O[2*]'),swap_text('[1*]CO[2*]'))
    newcore='[1*]c1ccc(F)cc1.[2*]c1ccccc1'
    assert len({reconstruct(newcore,v) for c,v in orbit})==2
    try:reconstruct('[1*]c1ccccc1.[1*]c1ccccc1','[1*]O[2*]')
    except AssertionError:pass
    else:raise AssertionError('Malformed duplicate port accepted')
    return {'linker_ON':True,'ring_bridge':True,'port_swap_invariant':True,'atom_order_invariant':True,
            'symmetric_source_retains_two_transfers_to_asymmetric_core':True,'rule_global_port_gauge_invariant':True,
            'malformed_port_rejected':True}

def core_groups(db):
    cursor=db.execute('SELECT core,id,var,kind FROM descriptions ORDER BY core,id,var')
    for core,records in itertools.groupby(cursor,key=lambda r:r[0]):
        group=collections.defaultdict(set);kinds=set()
        for _,i,v,k in records:group[i].add(v);kinds.add(k)
        yield core,group,kinds

def main():
    global DB
    assert rdBase.rdkitVersion=='2026.03.3';controls=limits.resource_limits()
    if controls['original_mask']&4:
        k=ctypes.WinDLL('kernel32',use_last_error=True);k.GetCurrentProcess.restype=ctypes.c_void_p;k.SetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
        assert k.SetProcessAffinityMask(k.GetCurrentProcess(),4);controls['logical_cpu']=2
    assert not (HERE/'FREEZE.json').exists(),'Preserve prior attempt and cumulative CPU';DATA.mkdir(exist_ok=True)
    bm=read(BUNDLE/'bundle_manifest.json');summary=read(TS3/'SUMMARY.json')
    assert bm['status']=='COMPLETE_NO_MODEL_SCORES' and sha(TS3/'SUMMARY.json')==bm['source_gate_summary_sha256']
    sources={'bundle_manifest':BUNDLE/'bundle_manifest.json','identity_metadata':BUNDLE/'identity_metadata.npz',
             'spectra':BUNDLE/'spectra.npz','parents':TS3/'data/parents.jsonl','ts03_summary':TS3/'SUMMARY.json'}
    for name in ('identity_metadata','spectra'):assert sha(sources[name])==bm['files'][sources[name].name]['sha256']
    assert sha(sources['parents'])==summary['outputs']['parents.jsonl']
    assert sha(Path(old.__file__))=='a8924f0c313654b6e35c410738bc02007fead25d5b5a27cd5d1a1df561d7a71a'
    freeze={'before_new_values':True,'source_hashes':{n:sha(p) for n,p in sources.items()},'code_sha256':sha(__file__),
            'protocol_sha256':sha(HERE/'PROTOCOL.txt'),'old_helper_sha256':sha(Path(old.__file__)),
            'controls':controls,'rdkit':rdBase.rdkitVersion,'worker_cpu_cap':1630,'phase_cpu_cap':1800,
            'audit_reserved':150,'margin_reserved':20,'tag':TAG,'development301_read':False,'gpu_used':False}
    save(HERE/'FREEZE.json',freeze);save(HERE/'SYNTHETIC_CHECKS.json',toys())
    with np.load(sources['identity_metadata'],allow_pickle=False) as z:old_split=z['split'];old_component=z['component']
    wanted=set(map(int,np.flatnonzero(old_split==0)));assert len(wanted)==41854
    with np.load(sources['spectra'],allow_pickle=False) as z:vid=z['identity'];vacq=z['acquisition']
    acq=collections.defaultdict(set)
    for i,a in zip(vid,vacq):
        if int(i) in wanted:acq[int(i)].add(int(a))
    assert set(acq)==wanted
    pattern=re.compile(rb',"index":([0-9]+),"key":"[A-Z]{14}"}\s*$');parents={};skipped=0
    with sources['parents'].open('rb') as f:
        for raw in f:
            guard();m=pattern.search(raw);assert m is not None;i=int(m.group(1))
            if i not in wanted:skipped+=1;continue
            p=json.loads(raw);assert p['index']==i and p['status']=='COMPLETE';parents[i]=p
    assert set(parents)==wanted
    order=sorted(wanted,key=lambda i:digest('TC01|parent|'+parents[i]['key']))
    np.save(DATA/'prescribed_order.npy',np.asarray(order,np.int32),allow_pickle=False)
    save(DATA/'ROSTER_FREEZE.json',{'identities':len(order),'order_sha256':sha(DATA/'prescribed_order.npy'),'before_two_port_values':True})
    DB=sqlite3.connect(DATA/'inventory.sqlite');DB.execute('PRAGMA cache_size=-16384');DB.execute('PRAGMA temp_store=FILE')
    DB.set_progress_handler(lambda:int(time.process_time()-CPU0>=1630),10000)
    DB.execute('CREATE TABLE descriptions(id INTEGER,core TEXT,var TEXT,kind INTEGER,PRIMARY KEY(id,core,var))')
    counts=collections.Counter();inventories={};complete=set();oneport={}
    STATE['stage']='two_port_parent_inventory'
    with (DATA/'parents.jsonl').open('x',encoding='utf-8',buffering=1) as out:
        for ordinal,i in enumerate(order):
            guard();p=parents[i]
            one=collections.defaultdict(set)
            for c,v in p['decompositions']:one[c].add(v)
            oneport[i]=one
            try:item=describe(p['parent'])
            except (TimeoutError,MemoryError):raise
            except Exception as e:item={'status':'UNKNOWN_CHEMISTRY','error_type':type(e).__name__,'decompositions':[]}
            item.update(index=i,key=p['key'],parent=p['parent']);out.write(json.dumps(item,separators=(',',':'))+'\n')
            if item['status']=='COMPLETE':
                complete.add(i);inventories[i]={int(z):int(n) for z,n in item['elemental_inventory'].items()}
                DB.executemany('INSERT INTO descriptions VALUES(?,?,?,?)',[(i,c,v,k) for c,v,k in item['decompositions']])
            elif item['status'].startswith('UNKNOWN'):STATE['parents_unknown']+=1
            counts[item['status']]+=1;counts['descriptions']+=len(item['decompositions']);counts['parents_with_description']+=bool(item['decompositions'])
            counts['cut_pairs_examined']+=item.get('eligible_cut_pairs',0) if item['status']=='COMPLETE' else 0
            STATE['parents_completed']=ordinal+1
            if (ordinal+1)%100==0:
                DB.commit();save(HERE/'PROGRESS.json',{**STATE,'cpu_seconds':time.process_time()-CPU0,'counts':dict(counts)})
        DB.commit()
    if STATE['parents_unknown']:
        save(HERE/'SUMMARY.json',{**STATE,'status':'COMPLETE_WITH_UNKNOWN_NO_PARTITION','counts':dict(counts),'gate_pass':False,
                                 'cpu_seconds':time.process_time()-CPU0,'unknown_blocks_global_DSU_closure':True});DB.close();DB=None;return
    guard();DB.execute('CREATE INDEX desc_core ON descriptions(core,id)');DB.commit()
    dsu=old.DSU(len(old_split));initial={}
    for i in wanted:
        previous=initial.setdefault(int(old_component[i]),i);dsu.union(previous,i)
    ncores=0;shared=0;STATE['stage']='component_closure_before_fit_vocabulary'
    for core,bucket,kinds in core_groups(DB):
        guard();ncores+=1;ids=sorted(bucket)
        if len(ids)>1:shared+=1
        for i in ids[1:]:dsu.union(ids[0],i)
    components=collections.defaultdict(list)
    for i in wanted:components[dsu.find(i)].append(i)
    part={};comp={}
    for members in components.values():
        c=min(parents[i]['key'] for i in members);s=int(draw('TC01|split|'+c,5)==0)
        for i in members:comp[i]=c;part[i]=s
    save(DATA/'partition.json',{'split':part,'component':comp,'validation_code':1,'components':len(components),'closed_before_rules':True})
    DB.execute('CREATE TABLE certificates(a INTEGER,b INTEGER,core TEXT,va TEXT,vb TEXT,kind INTEGER,split INTEGER,PRIMARY KEY(a,b,core,va,vb))')
    pairs={};var_inventory={};fitcores=set();pair_iterations=0;certificate_count=0;STATE['stage']='certified_compatible_pairs'
    for core,bucket,kinds in core_groups(DB):
        guard();assert len(kinds)==1;kind=next(iter(kinds))
        for a,b in itertools.combinations(sorted(bucket),2):
            pair_iterations+=1
            if pair_iterations%128==0:guard()
            if not any(va!=vb for va in bucket[a] for vb in bucket[b]):continue
            assert part[a]==part[b] and comp[a]==comp[b]
            pair=(a,b)
            if pair not in pairs:
                if len(pairs)+1>=PAIR_LIMIT:raise MemoryError('Structural pair ceiling; remainder UNKNOWN')
                old_relation=any(any(x!=y for x in oneport[a][c] for y in oneport[b][c]) for c in oneport[a].keys()&oneport[b].keys())
                pairs[pair]=(bool(acq[a]&acq[b]),old_relation)
            compatible,old_relation=pairs[pair]
            if not compatible:continue
            if part[a]==0:fitcores.add(core)
            for va,vb in itertools.product(sorted(bucket[a]),sorted(bucket[b])):
                if va==vb:continue
                for v in (va,vb):
                    if v not in var_inventory:var_inventory[v]=inventory(Chem.MolFromSmiles(v))
                ia,qa=var_inventory[va];ib,qb=var_inventory[vb]
                assert qa==qb and delta(ia,ib)==delta(inventories[a],inventories[b]),'Certified delta changed elemental inventory'
                DB.execute('INSERT INTO certificates VALUES(?,?,?,?,?,?,?)',(a,b,core,va,vb,kind,part[a]));certificate_count+=1
        if pair_iterations%1000==0:DB.commit()
    DB.commit();STATE['stage']='fit_only_rules_then_validation_ceiling';guard()
    DB.execute('CREATE TABLE rule_support(va TEXT,vb TEXT,source INTEGER,target INTEGER,PRIMARY KEY(va,vb,source,target))')
    for a,b,va,vb in DB.execute('SELECT a,b,va,vb FROM certificates WHERE split=0'):
        guard()
        for source,target,x,y in ((a,b,va,vb),(b,a,vb,va)):
            rx,ry=rule_key(x,y)
            DB.execute('INSERT OR IGNORE INTO rule_support VALUES(?,?,?,?)',(rx,ry,source,target))
    DB.execute('CREATE TABLE rules AS SELECT va,vb,COUNT(*) AS frequency FROM rule_support GROUP BY va,vb');DB.commit()
    rules={}
    with (DATA/'fit_rules.jsonl').open('x',encoding='utf-8') as f:
        for va,vb,n in DB.execute('SELECT va,vb,frequency FROM rules ORDER BY va,vb'):
            guard();rules[va,vb]=n
            orbit=sorted({(va,vb),(swap_text(va),swap_text(vb))})
            f.write(json.dumps({'Va':va,'Vb':vb,'port_orbit':orbit,'frequency_train_pairs':n},separators=(',',':'))+'\n')
    covered=set();covered_new=set();valdirections=set()
    for a,b,va,vb in DB.execute('SELECT a,b,va,vb FROM certificates WHERE split=1'):
        guard()
        for source,target,x,y in ((a,b,va,vb),(b,a,vb,va)):
            valdirections.add((source,target))
            if rule_key(x,y) in rules:
                covered.add((source,target))
                if not pairs[min(a,b),max(a,b)][1]:covered_new.add((source,target))
    with (DATA/'validation_ceiling.jsonl').open('x',encoding='utf-8') as f:
        for a,b in sorted(valdirections):
            f.write(json.dumps({'source':a,'target':b,'component':comp[b],'two_only':not pairs[min(a,b),max(a,b)][1],
                                'fit_vocabulary_reachable':(a,b) in covered},separators=(',',':'))+'\n')
    totals=collections.Counter()
    with (DATA/'pairs.jsonl').open('x',encoding='utf-8') as f:
        for (a,b),(compatible,old_relation) in sorted(pairs.items()):
            totals['structural_pairs']+=1;totals['one_port_overlap']+=old_relation;totals['two_only']+=not old_relation
            if compatible:
                prefix='validation' if part[a] else 'fit';totals[prefix+'_compatible']+=1;totals[prefix+'_compatible_two_only']+=not old_relation
            f.write(json.dumps({'a':a,'b':b,'split':part[a],'compatible':compatible,'one_port_overlap':old_relation},separators=(',',':'))+'\n')
    targets={b for a,b in covered};newtargets={b for a,b in covered_new};newcomponents={comp[b] for b in newtargets}
    passed=totals['fit_compatible']>=300 and len(fitcores)>=50 and len(newtargets)>=100 and len(newcomponents)>=20
    DB.commit();DB.close();DB=None;guard()
    for n,p in sources.items():assert sha(p)==freeze['source_hashes'][n]
    assert sha(__file__)==freeze['code_sha256'] and sha(HERE/'PROTOCOL.txt')==freeze['protocol_sha256']
    result={'status':'COMPLETE_GATE_PASS' if passed else 'COMPLETE_OPPORTUNITY_INSUFFICIENT','gate_pass':passed,
            'prescribed_train_identities':41854,'source_parent_records_not_decoded':skipped,'counts':dict(counts),
            'unique_cores':ncores,'cores_shared_multiple_identities':shared,'components_after_two_port_union':len(components),
            'largest_component':max(map(len,components.values())),'fit_identities':sum(s==0 for s in part.values()),
            'validation_identities':sum(s==1 for s in part.values()),'pair_totals':dict(totals),'compatible_certificates':certificate_count,
            'fit_core_count':len(fitcores),'fit_rule_count':len(rules),'validation_directed_pairs':len(valdirections),
            'validation_directed_pairs_reachable':len(covered),'validation_unique_targets_reachable':len(targets),
            'validation_two_only_directed_pairs_reachable':len(covered_new),'validation_two_only_targets_reachable':len(newtargets),
            'validation_two_only_components_reachable':len(newcomponents),'oracle_neighbor_provided':True,
            'development301_read':False,'spectral_peaks_or_scores_read':False,'gpu_used':False,'new_downloads':0,
            'cpu_seconds':time.process_time()-CPU0,'wall_seconds':time.monotonic()-WALL0,'memory':limits.memory(),
            'freeze_sha256':sha(HERE/'FREEZE.json'),'outputs':{p.name:sha(p) for p in DATA.iterdir() if p.is_file()}}
    save(HERE/'SUMMARY.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':
    try:main()
    except Exception as e:
        if DB is not None:
            try:DB.set_progress_handler(None,0);DB.commit();DB.close()
            except Exception:pass
        result={**STATE,'status':'TECH_INCOMPLETE_UNKNOWN_NO_PARTITION_OR_FIT','error_type':type(e).__name__,
                'cpu_seconds':time.process_time()-CPU0,'unexamined_suffix_unknown':True,'partial_caches_preserved':True,
                'development301_read':False,'gpu_used':False}
        save(HERE/'SUMMARY.json',result);print(json.dumps(result),flush=True);raise
