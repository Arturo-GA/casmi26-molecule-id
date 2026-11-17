"""TS01 bounded structural-pair gate; no spectral scores or development301."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
import time
CPU0=time.process_time();WALL0=time.monotonic()
import collections,hashlib,itertools,json,sys
from pathlib import Path
import numpy as np
from rdkit import Chem,rdBase

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];DATA=HERE/'data'
SOURCE=ROOT/'experiments/fragment_subgraph_signal_20261117/data/curated_train.jsonl'
MANIFEST=SOURCE.parent/'curation_manifest.json'
sys.path.insert(0,str(ROOT/'experiments/pubchem_membership_20261116'))
import check_membership as limits
STATE={'stage':'initializing','parents_completed':0,'parent_unknown':0}

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()

def save(path,value):
    path=Path(path);tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(tmp,path)

def guard():
    if time.process_time()-CPU0>=175:raise TimeoutError('CPU180 budget approaching; preserve partial cache')

def draw(text,mod):return int.from_bytes(hashlib.sha256(text.encode()).digest(),'big')%mod

class DSU:
    def __init__(self,n):self.parent=list(range(n))
    def find(self,i):
        while self.parent[i]!=i:self.parent[i]=self.parent[self.parent[i]];i=self.parent[i]
        return i
    def union(self,a,b):
        a,b=self.find(a),self.find(b)
        if a!=b:self.parent[max(a,b)]=min(a,b)

def heavy(mol):return sum(a.GetAtomicNum()>1 for a in mol.GetAtoms())

def canonical(smiles):
    mol=Chem.MolFromSmiles(smiles)
    if mol is None:raise ValueError('Parent parse failed')
    Chem.RemoveStereochemistry(mol)
    for atom in mol.GetAtoms():atom.SetAtomMapNum(0)
    text=Chem.MolToSmiles(mol,canonical=True,isomericSmiles=True)
    mol=Chem.MolFromSmiles(text)
    if mol is None:raise ValueError('Canonical parent parse failed')
    if len(Chem.GetMolFrags(mol))!=1 or any(a.GetAtomicNum()==0 for a in mol.GetAtoms()):
        return text,None
    return text,mol

def reconstruct(core,variable):
    parts=[Chem.MolFromSmiles(s) for s in (core,variable)]
    if any(m is None for m in parts):raise ValueError('Cut fragment parse failed')
    joined=Chem.CombineMols(*parts);dummies=[a.GetIdx() for a in joined.GetAtoms() if a.GetAtomicNum()==0]
    assert len(dummies)==2
    neighbors=[]
    for d in dummies:
        atom=joined.GetAtomWithIdx(d);assert atom.GetIsotope()==1 and atom.GetDegree()==1
        neighbors.append(atom.GetNeighbors()[0].GetIdx())
    rw=Chem.RWMol(joined);rw.AddBond(neighbors[0],neighbors[1],Chem.BondType.SINGLE)
    for d in sorted(dummies,reverse=True):rw.RemoveAtom(d)
    rebuilt=rw.GetMol();Chem.SanitizeMol(rebuilt);Chem.RemoveStereochemistry(rebuilt)
    return Chem.MolToSmiles(rebuilt,canonical=True,isomericSmiles=True)

def describe(smiles):
    parent,mol=canonical(smiles)
    if mol is None:return {'parent':parent,'status':'OUTSIDE_CONNECTED_NON_DUMMY_DOMAIN','decompositions':[]}
    n=heavy(mol);descriptions=set();cuts=0
    for bond in mol.GetBonds():
        guard()
        if bond.GetBondType()!=Chem.BondType.SINGLE or bond.IsInRing():continue
        if min(bond.GetBeginAtom().GetAtomicNum(),bond.GetEndAtom().GetAtomicNum())<=1:continue
        cuts+=1
        cut=Chem.FragmentOnBonds(mol,[bond.GetIdx()],addDummies=True,dummyLabels=[(1,1)])
        pieces=Chem.GetMolFrags(cut,asMols=True,sanitizeFrags=True)
        assert len(pieces)==2
        for core,var in (pieces,pieces[::-1]):
            nc,nv=heavy(core),heavy(var)
            if nc<10 or nc*10<7*n or not 1<=nv<=6:continue
            cs=Chem.MolToSmiles(core,canonical=True,isomericSmiles=True)
            vs=Chem.MolToSmiles(var,canonical=True,isomericSmiles=True)
            assert reconstruct(cs,vs)==parent,'Cut reconstruction changed parent graph'
            descriptions.add((cs,vs))
    return {'parent':parent,'status':'COMPLETE','heavy_atoms':n,'cuts_examined':cuts,
            'decompositions':sorted(descriptions)}

def acquisition_and_duplicates(spectra):
    acquisitions=set();duplicates=set();counts=collections.Counter()
    for s in spectra:
        guard()
        if not s.get('usable') or s.get('adduct')!='[M+H]+':counts['unusable_or_not_Hplus']+=1;continue
        mz=np.asarray(s['mzs'],dtype='<f8');ints=np.asarray(s['intensities'],dtype='<f8')
        assert mz.shape==ints.shape and mz.ndim==1 and len(mz) and np.isfinite(mz).all() and np.isfinite(ints).all()
        assert (mz>0).all() and (ints>=0).all() and float(ints.sum())>0
        order=np.lexsort((ints,mz));pair=np.column_stack((mz[order],ints[order])).astype('<f8')
        duplicates.add('exact:'+hashlib.sha256(pair.tobytes()).hexdigest())
        pair[:,1]/=pair[:,1].sum();duplicates.add('l1:'+hashlib.sha256(pair.tobytes()).hexdigest())
        instrument=str(s.get('instrument_type') or '').strip().casefold()
        units=str(s.get('collision_energy_orig_units') or '').strip().casefold()
        ce=s.get('collision_energy_ev') or []
        if not instrument or units!='ev' or not ce or any(not np.isfinite(v) or v<0 for v in ce):
            counts['acquisition_metadata_not_eligible']+=1;continue
        acquisitions.add(json.dumps([instrument,'[M+H]+',sorted(float(v) for v in ce),'ev'],separators=(',',':')))
        counts['eligible_acquisition_views']+=1
    return sorted(acquisitions),sorted(duplicates),dict(counts)

def synthetic_checks():
    a=describe('CCCCCCCCCCO');b=describe('CCCCCCCCCCN')
    common=set(c for c,v in a['decompositions'])&set(c for c,v in b['decompositions'])
    assert common,'Known one-site O/N substitution must be representable'
    assert not describe('c1ccccc1')['decompositions'],'Six-member core is below frozen scope'
    assert reconstruct('[1*]CCCCCCCCCC','[1*]O')==canonical('CCCCCCCCCCO')[0]
    assert reconstruct('[1*]CCCCCCCCCC','[1*][18OH]')==canonical('CCCCCCCCCC[18OH]')[0]
    d=DSU(3);d.union(0,1);d.union(1,2);assert d.find(0)==d.find(2)
    return {'known_substitution_detected':True,'exact_reconstruction_and_isotope':True,
            'small_ring_not_fabricated':True,'transitive_pair_grouping':True}

def main():
    controls=limits.resource_limits();assert rdBase.rdkitVersion=='2026.03.3'
    if controls['original_mask'] & (1<<2):
        import ctypes
        k=ctypes.WinDLL('kernel32',use_last_error=True)
        k.GetCurrentProcess.restype=ctypes.c_void_p
        k.SetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
        assert k.SetProcessAffinityMask(k.GetCurrentProcess(),1<<2)
        controls['logical_cpu']=2
    assert not (HERE/'FREEZE.json').exists(),'Preserve prior attempt and CPU budget'
    DATA.mkdir(exist_ok=True)
    manifest=json.loads(MANIFEST.read_text(encoding='utf-8'));source_hash=sha(SOURCE)
    assert source_hash==manifest['artifacts']['curated_train.jsonl']['sha256']
    freeze={'before_source_values':True,'source_sha256':source_hash,'source_manifest_sha256':sha(MANIFEST),
            'protocol_sha256':sha(HERE/'PROTOCOL.txt'),'code_sha256':sha(__file__),
            'limits_helper_sha256':sha(Path(limits.__file__)),'rdkit':rdBase.rdkitVersion,
            'resources':controls,'cpu_cap_seconds':180,'synthetic_checks':synthetic_checks(),
            'development301_read':False,'spectral_scores_computed':False,'gpu_used':False}
    save(HERE/'FREEZE.json',freeze)
    rows=[json.loads(line) for line in SOURCE.read_text(encoding='utf-8').splitlines() if line]
    assert len(rows)==4096 and sum(len(r['spectra']) for r in rows)==4387
    rows.sort(key=lambda r:r['key']);assert len({r['key'] for r in rows})==len(rows)
    dsu=DSU(len(rows));registries={name:{} for name in ('murcko','parent','duplicates')}
    records=[];cores=collections.defaultdict(dict);counts=collections.Counter()
    def union_value(name,value,i):
        previous=registries[name].setdefault(value,i);dsu.union(previous,i)
    STATE['stage']='complete_parent_inventories'
    with (DATA/'parents.jsonl').open('x',encoding='utf-8',buffering=1) as cache:
        for i,row in enumerate(rows):
            guard();union_value('murcko',row.get('scaffold') or 'ACYCLIC',i)
            acq,duplicate,metadata_counts=acquisition_and_duplicates(row['spectra']);counts.update(metadata_counts)
            for value in duplicate:union_value('duplicates',value,i)
            try:item=describe(row['smiles'])
            except TimeoutError:raise
            except Exception as error:
                item={'status':'UNKNOWN','decompositions':[],'error_type':type(error).__name__};STATE['parent_unknown']+=1
            if item.get('parent'):union_value('parent',item['parent'],i)
            item.update(index=i,key=row['key'],acquisitions=acq)
            cache.write(json.dumps(item,separators=(',',':'))+'\n');records.append(item)
            for core,var in item['decompositions']:cores[core].setdefault(i,set()).add(var)
            counts['parent_status_'+item['status']]+=1;counts['decompositions']+=len(item['decompositions'])
            counts['parents_with_decomposition']+=bool(item['decompositions'])
            counts['parents_with_eligible_acquisition']+=bool(acq)
            STATE['parents_completed']=i+1
            if (i+1)%100==0:
                save(HERE/'PROGRESS.json',{**STATE,'cpu_seconds':time.process_time()-CPU0});print(json.dumps(STATE),flush=True)
    STATE['stage']='connected_components'
    for bucket in cores.values():
        guard();indices=sorted(bucket)
        for i in indices[1:]:dsu.union(indices[0],i)
    components=collections.defaultdict(list)
    for i in range(len(rows)):components[dsu.find(i)].append(i)
    split={};component_id={}
    for members in components.values():
        key=min(rows[i]['key'] for i in members);part='heldout' if draw('TS01|split|'+key,5)==0 else 'train'
        for i in members:split[i]=part;component_id[i]=key
    acquisitions=[set(r['acquisitions']) for r in records]
    positive=set();compatible=set();train_cores=set();pair_iterations=0;STATE['stage']='certified_pairs'
    for core,bucket in cores.items():
        guard()
        for i,j in itertools.combinations(sorted(bucket),2):
            pair_iterations+=1
            if pair_iterations%1000==0:guard()
            if not any(a!=b for a in bucket[i] for b in bucket[j]):continue
            assert split[i]==split[j] and component_id[i]==component_id[j]
            positive.add((i,j))
            if len(positive)>=500000:raise MemoryError('Fixed pair ceiling; remaining labels UNKNOWN')
            if acquisitions[i]&acquisitions[j]:
                compatible.add((i,j))
                if split[i]=='train':train_cores.add(core)
    train_pairs=sum(split[i]=='train' for i,j in compatible)
    heldout_pairs=len(compatible)-train_pairs
    anchors=[i for i in range(len(rows)) if split[i]=='heldout' and draw('TS01|role|'+rows[i]['key'],2)==0
             and records[i]['status']=='COMPLETE']
    queries=[i for i in range(len(rows)) if split[i]=='heldout' and draw('TS01|role|'+rows[i]['key'],2)==1
             and records[i]['status']=='COMPLETE']
    query_records=[];eligible_components=set();STATE['stage']='heldout_opportunities'
    for i in queries:
        guard();pos=[];negative=[]
        for j in anchors:
            if not acquisitions[i]&acquisitions[j]:continue
            pair=(min(i,j),max(i,j))
            (pos if pair in positive else negative).append(j)
        eligible=bool(pos) and len(negative)>=25
        if eligible:eligible_components.add(component_id[i])
        query_records.append({'index':i,'component':component_id[i],'positive_anchors':len(pos),
                              'negative_anchors':len(negative),'eligible':eligible})
    eligible_queries=sum(r['eligible'] for r in query_records)
    passed=(STATE['parent_unknown']==0 and train_pairs>=300 and len(train_cores)>=50
            and eligible_queries>=100 and len(eligible_components)>=20)
    guard()
    np.save(DATA/'positive_pairs.npy',np.asarray(sorted(positive),dtype=np.int32).reshape(-1,2),allow_pickle=False)
    save(DATA/'partition.json',{'split':split,'component':component_id,'anchors':anchors,'queries':queries})
    save(DATA/'query_opportunities.json',query_records)
    assert sha(SOURCE)==freeze['source_sha256'] and sha(__file__)==freeze['code_sha256']
    assert sha(HERE/'PROTOCOL.txt')==freeze['protocol_sha256']
    result={'status':'COMPLETE_GATE_PASS' if passed else ('COMPLETE_WITH_UNKNOWN_NO_FIT' if STATE['parent_unknown'] else 'COMPLETE_DATA_INSUFFICIENT'),
            'source_identities':4096,'source_views':4387,'counts':dict(counts),'unique_core_port_signatures':len(cores),
            'core_port_signatures_shared_by_multiple_identities':sum(len(v)>1 for v in cores.values()),
            'positive_pairs_structural':len(positive),'positive_pairs_acquisition_compatible':len(compatible),
            'train_positive_pairs_compatible':train_pairs,'train_positive_core_port_signatures':len(train_cores),
            'heldout_positive_pairs_compatible':heldout_pairs,'components':len(components),
            'largest_component':max(map(len,components.values())),
            'train_identities':sum(v=='train' for v in split.values()),'heldout_identities':sum(v=='heldout' for v in split.values()),
            'heldout_anchor_identities':len(anchors),'heldout_query_identities':len(queries),
            'heldout_queries_with_positive_anchor':sum(r['positive_anchors']>0 for r in query_records),
            'heldout_queries_with_25_negative_anchors':sum(r['negative_anchors']>=25 for r in query_records),
            'eligible_heldout_queries':eligible_queries,'eligible_heldout_components':len(eligible_components),
            'gate_pass':passed,'parent_unknown':STATE['parent_unknown'],'spectral_scores_computed':False,
            'development301_read':False,'training_run':False,'gpu_used':False,'cloud_usd':0,
            'cpu_seconds':time.process_time()-CPU0,'wall_seconds':time.monotonic()-WALL0,'memory':limits.memory(),
            'freeze_sha256':sha(HERE/'FREEZE.json'),'outputs':{p.name:sha(p) for p in DATA.iterdir() if p.is_file()}}
    save(HERE/'SUMMARY.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':
    try:main()
    except Exception as error:
        result={**STATE,'status':'TECH_INCOMPLETE_UNKNOWN_NO_FIT','error_type':type(error).__name__,
                'cpu_seconds':time.process_time()-CPU0,'wall_seconds':time.monotonic()-WALL0,
                'partial_cache_preserved':True,'development301_read':False,'training_run':False,'gpu_used':False,'cloud_usd':0}
        save(HERE/'SUMMARY.json',result);print(json.dumps(result),flush=True);raise
