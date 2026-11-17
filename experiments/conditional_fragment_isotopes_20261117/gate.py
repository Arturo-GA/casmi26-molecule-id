"""ISO02 FIT isomer/formula opportunity gate. No development or model scoring."""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_n]='1'
import collections as C,ctypes,hashlib,itertools,json,math,sys,threading,time
from pathlib import Path
CPU0=time.process_time();WALL0=time.monotonic()
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];DATA=HERE/'data'
INPUT=ROOT/'experiments/fragment_subgraph_signal_20261117/data/curated_train.jsonl'
EXPECTED='4155b772debf09aed83cd552f8e9e9121435d11ddca7fb06b998bb36556d45dd'
CPU_LIMIT=600.;PROTON=1.007276466621
SYMBOLS=('H','C','N','O','F','P','S','Cl','Br');Z=(1,6,7,8,9,15,16,17,35)
ACTIVE=(0,1,2,3,6,7,8)
DELTA=1.00335483507;TOL=.002;MAX_DELTA=DELTA+.105
sys.path.insert(0,str(ROOT/'experiments/pubchem_membership_20261116'))
import check_membership as limits
limits.MEMORY_LIMIT=2*1024**3
import numpy as np
from rdkit import Chem,RDLogger,__version__
RDLogger.DisableLog('rdApp.*');PT=Chem.GetPeriodicTable()
MASS=np.asarray([PT.GetMostCommonIsotopeMass(z) for z in Z])

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()
def hashed(value):return hashlib.sha256(value.encode()).hexdigest()
def save(path,value):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(tmp,path)
def guard():
    if time.process_time()-CPU0>=CPU_LIMIT-30:raise TimeoutError('ISO02 aggregate CPU margin')
def watch(done):
    while not done.wait(.1):
        if time.process_time()-CPU0>=CPU_LIMIT-10:
            save(HERE/'WATCHDOG.json',{'status':'INCOMPLETE','pid':os.getpid(),'cpu_seconds':time.process_time()-CPU0})
            os._exit(124)

def molecule(smiles):
    mol=Chem.MolFromSmiles(smiles)
    if mol is None:return None,None,'parse'
    if any(a.GetIsotope() for a in mol.GetAtoms()):return None,None,'isotope_label'
    if Chem.GetFormalCharge(mol)!=0 or len(Chem.GetMolFrags(mol))!=1:return None,None,'charge_or_components'
    Chem.RemoveStereochemistry(mol);mol=Chem.RemoveHs(mol)
    mol=Chem.MolFromSmiles(Chem.MolToSmiles(mol,canonical=True,isomericSmiles=False))
    if not 2<=mol.GetNumAtoms()<=100:return None,None,'size'
    if any(a.GetAtomicNum() not in Z[1:] for a in mol.GetAtoms()):return None,None,'elements'
    atom_counts=np.zeros((mol.GetNumAtoms(),len(Z)),np.int16)
    for i,atom in enumerate(mol.GetAtoms()):
        atom_counts[i,Z.index(atom.GetAtomicNum())]=1
        atom_counts[i,0]=atom.GetTotalNumHs(includeNeighbors=True)
    return mol,atom_counts,None

def inventory(mol,atoms):
    n=len(atoms);universe=frozenset(range(n));parent=atoms.sum(axis=0)
    edges=[];adj=[[] for _ in range(n)]
    for bond in mol.GetBonds():
        u,v,e=bond.GetBeginAtomIdx(),bond.GetEndAtomIdx(),bond.GetIdx()
        edges.append((e,u,v));adj[u].append((v,e));adj[v].append((u,e))
    def connected(start,removed):
        seen={start};pending=[start]
        while pending:
            for other,edge in adj[pending.pop()]:
                if edge not in removed and other not in seen:seen.add(other);pending.append(other)
        return frozenset(seen)
    formulas={};states=0
    for cut in itertools.chain(((e,) for e in edges),itertools.combinations(edges,2)):
        guard();states+=1;removed={e[0] for e in cut};side=connected(cut[0][1],removed)
        if side==universe:continue
        other=universe-side
        if connected(min(other),removed)!=other:continue
        for group in (side,other):
            base=atoms[list(group)].sum(axis=0)
            for transfer in (-2,-1,0,1,2):
                f=base.copy();f[0]+=transfer;c=parent-f
                if (f<0).any() or (c<0).any():continue
                key=tuple(map(int,f));formulas[key]=min(formulas.get(key,3),len(cut))
    ordered=sorted(formulas);f=np.asarray(ordered,dtype=np.int16).reshape(-1,len(Z));c=parent-f
    assert (f>=0).all() and (c>=0).all() and np.array_equal(f+c,np.broadcast_to(parent,f.shape))
    mass=f@MASS+PROTON;order=np.argsort(mass,kind='stable')
    return {'formulas':f[order],'complements':c[order],'masses':mass[order],'cuts':np.asarray([formulas[k] for k in ordered],np.int8)[order],
            'states':states,'expected_states':len(edges)+len(edges)*(len(edges)-1)//2,'parent':parent}

def envelopes(s):
    assert s['adduct']=='[M+H]+'
    mz=np.asarray(s['mzs'],float);it=np.asarray(s['intensities'],float);precursor=s.get('precursor_mz')
    if not len(mz) or len(mz)!=len(it) or precursor is None or not math.isfinite(float(precursor)):return []
    valid=np.isfinite(mz)&np.isfinite(it)&(mz>0)&(it>0)
    if not valid.any():return []
    maximum=it[valid].max();cutoff=float(precursor)-5;keep=valid&(mz<cutoff)
    original=np.flatnonzero(keep);mz=mz[keep];it=it[keep]/maximum;order=np.argsort(mz,kind='stable')
    mz,it,original=mz[order],it[order],original[order]
    anchors=np.flatnonzero((it>=.01)&(mz+2*MAX_DELTA+TOL<cutoff));expected=mz[anchors]+DELTA
    lo=np.searchsorted(mz,expected-TOL,'left');hi=np.searchsorted(mz,expected+TOL,'right');edges=[]
    for position in np.flatnonzero(hi>lo):
        a=int(anchors[position])
        for b in range(int(lo[position]),int(hi[position])):
            if it[b]>=.001:edges.append((abs(float(mz[b]-mz[a]-DELTA)),float(mz[a]),float(mz[b]),int(original[a]),int(original[b])))
    occupied=set();selected=[]
    for error,a,b,i,j in sorted(edges):
        if a in occupied or b in occupied:continue
        occupied.update((a,b));selected.append({'mz':a,'satellite_mz':b,'anchor_index':i,'satellite_index':j})
    return selected

def matching(inv,mz):
    tolerance=max(.002,10e-6*mz);lo=np.searchsorted(inv['masses'],mz-tolerance,'left');hi=np.searchsorted(inv['masses'],mz+tolerance,'right')
    return list(range(int(lo),int(hi)))
def active_set(inv,indices):return {tuple(map(int,inv['formulas'][i,ACTIVE])) for i in indices}

def toys():
    m,a,reason=molecule('CCO');assert reason is None and tuple(a.sum(axis=0))==(6,2,0,1,0,0,0,0,0)
    inv=inventory(m,a);assert inv['states']==inv['expected_states'] and len(inv['formulas'])
    s={'adduct':'[M+H]+','precursor_mz':500.,'mzs':[100.,100.+DELTA,200.,200.+DELTA],'intensities':[1,.1,.7,.07]}
    assert len(envelopes(s))==2
    s['mzs']=[100.,100.,100.+DELTA,100.+DELTA];assert len(envelopes(s))==1
    f=np.zeros((1,9),np.int16);g=f.copy();g[0,4]=1
    assert active_set({'formulas':f},[0])==active_set({'formulas':g},[0])

def main():
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.GetCurrentProcess.restype=ctypes.c_void_p;kernel.SetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
    assert kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(),2),'ISO02 dedicated CPU mask2 unavailable'
    controls=limits.resource_limits();DATA.mkdir(exist_ok=True);assert not (HERE/'FREEZE.json').exists()
    done=threading.Event();threading.Thread(target=watch,args=(done,),daemon=True).start()
    assert __version__=='2026.03.3';toys();assert sha(INPUT)==EXPECTED
    freeze={'before_source_values':True,'source_sha256':EXPECTED,'code_sha256':sha(__file__),'protocol_sha256':sha(HERE/'PROTOCOL.txt'),
            'resource_helper_sha256':sha(limits.__file__),'rdkit':__version__,'atom_order':SYMBOLS,'exact_masses':MASS.tolist(),
            'pid':os.getpid(),'controls':controls,'cpu_stage_cap_seconds':CPU_LIMIT,'synthetic_checks':'PASS','development_read':False}
    save(HERE/'FREEZE.json',freeze);print(json.dumps({'stage':'frozen','pid':os.getpid(),'cpu_seconds':time.process_time()-CPU0}),flush=True)
    structures={};buckets=C.defaultdict(list);reasons=C.Counter();pairs=[];inventories={};view_counts=C.Counter();pair_records=[]
    source_count=0;views=0;opportunities=[];decision=None;complete=False;error=None
    try:
        with INPUT.open(encoding='utf-8') as f:
            for line in f:
                guard();row=json.loads(line);identity=row['id'];scaffold=row['scaffold'];smiles=row['smiles'];del row;source_count+=1
                mol,atoms,reason=molecule(smiles)
                if reason:reasons[reason]+=1;continue
                parent=tuple(map(int,atoms.sum(axis=0)));assert identity not in structures
                structures[identity]={'mol':mol,'atoms':atoms,'scaffold':scaffold,'parent':parent};buckets[parent].append(identity)
        assert source_count==4096
        for formula,ids in sorted(buckets.items()):
            ordered=sorted(ids,key=lambda k:(hashed('ISO02-pair|'+k),k))
            for i in range(0,len(ordered)-1,2):pairs.append(tuple(sorted(ordered[i:i+2])))
        pairs.sort(key=lambda pair:(hashed('ISO02-order|'+'|'.join(pair)),pair))
        pair_ids={k for pair in pairs for k in pair};family_count=len({structures[k]['scaffold'] for k in pair_ids})
        save(DATA/'pairs.json',{'pairs':pairs,'parents':{k:list(structures[k]['parent']) for k in pair_ids}})
        save(HERE/'PAIR_FREEZE.json',{'pair_roster_sha256':sha(DATA/'pairs.json'),'pairs':len(pairs),'identities':len(pair_ids),
                                    'murcko_groups':family_count,'before_spectral_calculations':True,'cpu_seconds':time.process_time()-CPU0})
        print(json.dumps({'stage':'pairs_frozen','pairs':len(pairs),'murcko_groups':family_count,'cpu_seconds':time.process_time()-CPU0}),flush=True)
        if len(pairs)<50 or family_count<20:
            decision='INSUFFICIENT_ISOMER_POPULATION';complete=True
        else:
            with (DATA/'inventory_completed.jsonl').open('x',encoding='utf-8',newline='\n') as inventory_out:
                for identity in sorted(pair_ids):
                    guard();info=structures[identity];inv=inventory(info['mol'],info['atoms'])
                    assert inv['states']==inv['expected_states'];inventories[identity]=inv
                    inventory_out.write(json.dumps({'id':identity,**{name:value.tolist() if isinstance(value,np.ndarray) else value for name,value in inv.items()}},separators=(',',':'))+'\n')
                    inventory_out.flush()
            save(DATA/'inventory.json',{k:{name:value.tolist() if isinstance(value,np.ndarray) else value for name,value in inv.items()} for k,inv in inventories.items()})
            save(HERE/'INVENTORY_FREEZE.json',{'inventory_sha256':sha(DATA/'inventory.json'),'identities':len(inventories),
                 'formula_hypotheses':sum(len(v['formulas']) for v in inventories.values()),'all_one_two_cut_states_completed':True,
                 'before_spectral_calculations':True,'cpu_seconds':time.process_time()-CPU0})
            pair_for={identity:(index,pair) for index,pair in enumerate(pairs) for identity in pair};eligible=C.defaultdict(bool)
            with INPUT.open(encoding='utf-8') as f,(DATA/'views.jsonl').open('x',encoding='utf-8',newline='\n') as out:
                for line in f:
                    guard();row=json.loads(line);identity=row['id']
                    if identity not in pair_ids:continue
                    spectra=row['spectra'];del row;index,pair=pair_for[identity];a,b=(inventories[k] for k in pair)
                    for v,s in enumerate(spectra):
                        guard();views+=1;candidate_envelopes=envelopes(s);common=[]
                        for e in candidate_envelopes:
                            aa,bb=matching(a,e['mz']),matching(b,e['mz'])
                            if not aa or not bb:continue
                            sa,sb=active_set(a,aa),active_set(b,bb)
                            different=sa!=sb and len(sa|sb)>=2
                            common.append({**e,'a':aa,'b':bb,'different_active_compositions':different})
                        common.sort(key=lambda e:(hashed('ISO02-envelope|'+float(e['mz']).hex()),e['mz']))
                        for pos,e in enumerate(common):e['role']='held' if pos%4==3 else 'fit'
                        fit=sum(e['role']=='fit' for e in common);held=sum(e['role']=='held' for e in common)
                        held_different=sum(e['role']=='held' and e['different_active_compositions'] for e in common)
                        usable=fit>=3 and held>=1 and held_different>=1;eligible[identity]|=usable
                        view_counts.update(views=1,detected_envelopes=len(candidate_envelopes),common_envelopes=len(common),
                            different_composition_envelopes=sum(e['different_active_compositions'] for e in common),
                            held_different_envelopes=held_different,usable_views=int(usable))
                        out.write(json.dumps({'pair':index,'query':identity,'view':v,'common':common,'fit_count':fit,'held_count':held,
                                             'held_different':held_different,'usable':usable},separators=(',',':'))+'\n')
            for i,pair in enumerate(pairs):
                yes=all(eligible[k] for k in pair);pair_records.append({'pair':i,'identities':list(pair),'eligible':yes})
            passing=[pair for pair in pairs if all(eligible[k] for k in pair)]
            passing_families={structures[k]['scaffold'] for pair in passing for k in pair}
            save(DATA/'eligibility.json',pair_records)
            decision='GO_CONDITIONAL_DIAGNOSTIC' if len(passing)>=50 and len(passing_families)>=20 else 'INSUFFICIENT_DISTINGUISHING_ISOMER_OPPORTUNITY'
            complete=True
    except Exception as exc:error=type(exc).__name__
    summary={'status':'COMPLETE' if complete else 'INCOMPLETE','error_type':error,'decision':decision if complete else None,
             'source_identity_count':source_count,'supported_identities':len(structures),'unsupported':dict(reasons),
             'exact_parent_formula_buckets':len(buckets),'fixed_disjoint_pairs':len(pairs),
             'pair_murcko_groups':len({structures[k]['scaffold'] for pair in pairs for k in pair}),
             'completed_inventories':len(inventories),'formula_hypotheses':sum(len(v['formulas']) for v in inventories.values()),
             'paired_views_examined':views,'envelope_counts':dict(view_counts),
             'eligible_pairs':sum(r['eligible'] for r in pair_records),
             'eligible_pair_murcko_groups':len({structures[k]['scaffold'] for r in pair_records if r['eligible'] for k in r['identities']}),
             'cpu_seconds':time.process_time()-CPU0,'wall_seconds':time.monotonic()-WALL0,'memory':limits.memory(),'controls':controls,
             'pid':os.getpid(),'freeze_sha256':sha(HERE/'FREEZE.json'),'private_artifacts':{p.name:sha(p) for p in DATA.glob('*') if p.is_file()},
             'development_queries_read':0,'isotope_ratio_scores_computed':False,'certified_fragment_formulas':False,
             'dependent_phase_authorized_if_gate_passes':True}
    assert sha(__file__)==freeze['code_sha256'] and sha(HERE/'PROTOCOL.txt')==freeze['protocol_sha256']
    assert summary['cpu_seconds']<CPU_LIMIT;save(HERE/'SUMMARY.json',summary);done.set()
    print(json.dumps({k:summary[k] for k in ('status','decision','fixed_disjoint_pairs','eligible_pairs','cpu_seconds')}),flush=True)

if __name__=='__main__':main()
