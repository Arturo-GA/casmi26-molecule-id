import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[name]='1'
import sys,time,json,sqlite3,gzip
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'experiments/r49_tims_public_reliability'))
from r49_common import read,save,sha,utc,loadz,disk
import numpy as np
ARMS=('fp_mass16','fp','coarse','frequency','mass','acquisition','scratch','permuted','acquisition_mass16','permuted_mass16')
FINE=HERE/'fine_cache';OUT=HERE/'output'

def state(stage,**extra):
    p=HERE/'state.json';s=read(p);s.update(stage=stage,updated_utc=utc(),pid=os.getpid(),**extra);save(p,s)

def verify_remote():
    report=read(OUT/'COARSE_COMPLETE.json');assert report['status']=='QUERY_ONLY_COARSE_PROPOSALS_FROZEN'
    for name,v in report['files'].items():assert sha(OUT/name)==v['sha256'],name
    assert report['labels_read'] is False and report['model_updates']==0 and report['queries']==512
    assert read(OUT/'PREFLIGHT.json')['cpu_gpu_max_abs_error']<=1e-7
    assert read(OUT/'PREFLIGHT.json')['input_manifest_sha256']==sha(HERE/'upload/R58_INPUT_MANIFEST.json')
    return report

def structure_info(smiles):
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    mol=Chem.MolFromSmiles(smiles)
    if mol is None:return None,None,None,None,'parse_failure'
    Chem.RemoveStereochemistry(mol)
    normal=Chem.MolToSmiles(mol);mass=float(rdMolDescriptors.CalcExactMolWt(mol));formula=rdMolDescriptors.CalcMolFormula(mol)
    zs={a.GetAtomicNum() for a in mol.GetAtoms()}
    if len(Chem.GetMolFrags(mol))!=1:reason='multiple_components'
    elif Chem.GetFormalCharge(mol)!=0 or any(a.GetNumRadicalElectrons() for a in mol.GetAtoms()):reason='charge_or_radical'
    elif not 3<=mol.GetNumHeavyAtoms()<=100:reason='heavy_atoms_outside_3_100'
    elif 6 not in zs or not zs<={1,5,6,7,8,9,14,15,16,17,34,35,53}:reason='outside_organic_elements'
    else:reason='supported'
    return mol,normal,mass,formula,reason

def features():
    from rdkit import RDLogger,rdBase
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog('rdApp.*');assert rdBase.rdkitVersion=='2026.03.3'
    assert not (HERE/'FEATURES_COMPLETE.json').exists(),'Feature stage already complete'
    report=verify_remote();proposals=loadz(OUT/'proposals.npz');n=len(proposals['source_rows'])
    assert n==report['proposal_unique_rows'];FINE.mkdir(exist_ok=True)
    conn=sqlite3.connect(FINE/'structures.sqlite')
    conn.execute('CREATE TABLE IF NOT EXISTS structures(idx INTEGER PRIMARY KEY,source_row INTEGER,smiles TEXT,normalized TEXT,mass REAL,formula TEXT,reason TEXT)')
    begin=conn.execute('SELECT COALESCE(MAX(idx)+1,0) FROM structures').fetchone()[0]
    assert conn.execute('SELECT COUNT(*) FROM structures').fetchone()[0]==begin
    def mmap(name,dtype,shape):
        p=FINE/name
        if p.exists():
            a=np.load(p,mmap_mode='r+',allow_pickle=False);assert a.shape==shape and a.dtype==np.dtype(dtype);return a
        assert begin==0
        return np.lib.format.open_memmap(p,mode='w+',dtype=dtype,shape=shape)
    fp=mmap('fingerprints.npy',np.uint8,(n,512));masses=mmap('masses.npy',np.float64,(n,));supported=mmap('supported.npy',np.uint8,(n,))
    gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=4096,includeChirality=False)
    started=time.monotonic();pending=[];seen=0
    with gzip.open(OUT/'proposal_structures.jsonl.gz','rt',encoding='utf8') as stream:
        for i,line in enumerate(stream):
            rec=json.loads(line);assert rec['index']==i and rec['source_row']==int(proposals['source_rows'][i])
            assert rec['mass']==float(proposals['masses'][i]);seen=i+1
            if i<begin:continue
            mol,normal,mass,formula,reason=structure_info(rec['smiles']);ok=reason=='supported'
            fp[i]=np.packbits(gen.GetFingerprintAsNumPy(mol)) if ok else 0
            masses[i]=mass if mass is not None else np.nan;supported[i]=int(ok)
            pending.append((i,rec['source_row'],rec['smiles'],normal,mass,formula,reason))
            if len(pending)==1024 or i+1==n:
                fp.flush();masses.flush();supported.flush();conn.executemany('INSERT INTO structures VALUES (?,?,?,?,?,?,?)',pending);conn.commit();pending=[]
                elapsed=time.monotonic()-started;rate=(i+1-begin)/max(elapsed,.001);remaining=(n-i-1)/max(rate,.001)
                disk();state('LOCAL_FULL_FEATURES',active_process=True,remote=False,remote_status='COMPLETE',feature_rows=i+1,feature_total=n,feature_seconds=elapsed,estimated_feature_remaining_seconds=remaining)
                if i<1024 or (i+1)%10240==0 or i+1==n:print('FULL_FP',i+1,'/',n,'ETA_s',round(remaining),flush=True)
    assert seen==n and conn.execute('SELECT COUNT(*) FROM structures').fetchone()[0]==n
    counts={str(k):int(v) for k,v in conn.execute('SELECT reason,COUNT(*) FROM structures GROUP BY reason')};conn.close()
    files=['fingerprints.npy','masses.npy','supported.npy','structures.sqlite']
    save(HERE/'FEATURES_COMPLETE.json',dict(status='FULL_4096_FEATURES_READY',utc=utc(),rows=n,seconds=time.monotonic()-started,rdkit=rdBase.rdkitVersion,
        support_counts=counts,files={name:sha(FINE/name) for name in files},labels_read=False))

def score():
    assert not (HERE/'RAW_SCORE_FREEZE.json').exists(),'Raw scores already frozen'
    started=time.monotonic();feature=read(HERE/'FEATURES_COMPLETE.json')
    for name,digest in feature['files'].items():assert sha(FINE/name)==digest,name
    p=loadz(OUT/'proposals.npz');coarse=loadz(OUT/'coarse_scores.npz');q=loadz(HERE/'upload/query_logits.npz');queries=read(HERE/'upload/queries.json')
    assert np.array_equal(p['query_ids'],q['query_ids']) and np.array_equal(coarse['query_ids'],q['query_ids'])
    fp=np.load(FINE/'fingerprints.npy',mmap_mode='r',allow_pickle=False);mass=np.load(FINE/'masses.npy',allow_pickle=False);support=np.load(FINE/'supported.npy',allow_pickle=False).astype(bool)
    scores=np.lib.format.open_memmap(FINE/'scores.npy',mode='w+',dtype=np.float64,shape=(len(p['indices']),len(ARMS)))
    scales=np.zeros((512,3),dtype=np.float64)
    for query_index,query in enumerate(queries):
        a,b=map(int,p['offsets'][query_index:query_index+2]);ids=p['indices'][a:b];ok=support[ids]
        bits=np.unpackbits(np.asarray(fp[ids]),axis=1).astype(np.float64)
        weights=np.column_stack([q['pretrained'][query_index],q['prior'],q['acquisition'][query_index],q['scratch'][query_index],q['pretrained'][q['permutation'][query_index]]]).astype(np.float64)
        full=bits@weights
        ppm=np.min(abs(mass[ids,None]-np.asarray(query['neutral'])[None,:])/np.asarray(query['precursor'])[None,:]*1e6,axis=1)
        ppm=np.where(ok,ppm,1e9);assert np.isfinite(ppm).all()
        def scale(column):
            x=full[ok,column];return max(1.,float(np.quantile(x,.75)-np.quantile(x,.25))) if len(x)>1 else 1.
        scales[query_index]=[scale(j) for j in (0,2,4)]
        ca,cb=map(int,coarse['offsets'][query_index:query_index+2]);window=coarse['window_indices'][ca:cb]
        global_positions=np.searchsorted(coarse['source_rows'],p['source_rows'][ids])
        assert np.array_equal(coarse['source_rows'][global_positions],p['source_rows'][ids])
        locations=np.searchsorted(window,global_positions);assert np.array_equal(window[locations],global_positions)
        partial=coarse['scores'][ca+locations,0];penalty=(ppm/20)**2
        scores[a:b]=np.column_stack([full[:,0]-16*scales[query_index,0]*penalty,full[:,0],partial,full[:,1],-ppm,
            full[:,2],full[:,3],full[:,4],full[:,2]-16*scales[query_index,1]*penalty,full[:,4]-16*scales[query_index,2]*penalty])
        assert np.isfinite(scores[a:b]).all()
        if query_index%32==0 or query_index==511:
            scores.flush();state('LOCAL_FULL_SCORING',active_process=True,queries_done=query_index+1,queries_total=512,score_seconds=time.monotonic()-started)
    scores.flush();np.save(FINE/'score_scales.npy',scales,allow_pickle=False)
    save(HERE/'RAW_SCORE_FREEZE.json',dict(status='QUERY_ONLY_RAW_SCORES_FROZEN',utc=utc(),seconds=time.monotonic()-started,arms=list(ARMS),
        scores_sha256=sha(FINE/'scores.npy'),scales_sha256=sha(FINE/'score_scales.npy'),labels_read=False))
    print('Full raw scores frozen before metric-key ranking/answers',flush=True)

def rank():
    from rdkit import RDLogger
    import pandas as pd,pyarrow as pa
    pa.set_cpu_count(1);pa.set_io_thread_count(1);RDLogger.DisableLog('rdApp.*')
    sys.path.insert(0,str(ROOT/'tools'))
    from metric_key import metric_key
    assert not (HERE/'PREDICTION_FREEZE.json').exists(),'Predictions already frozen'
    freeze=read(HERE/'RAW_SCORE_FREEZE.json');assert sha(FINE/'scores.npy')==freeze['scores_sha256']
    p=loadz(OUT/'proposals.npz');scores=np.load(FINE/'scores.npy',mmap_mode='r',allow_pickle=False);support=np.load(FINE/'supported.npy',allow_pickle=False).astype(bool)
    sources=sqlite3.connect(FINE/'structures.sqlite');cache=sqlite3.connect(FINE/'canonical_keys.sqlite')
    cache.execute('CREATE TABLE IF NOT EXISTS keys(normalized TEXT PRIMARY KEY,metric_key TEXT)')
    known=dict(cache.execute('SELECT normalized,metric_key FROM keys'))
    public=pd.read_parquet(ROOT/'experiments/r35_open_retrieval/catalogue/representations.parquet',columns=['smiles','key'])
    public_keys=dict(zip(public.smiles,public.key));del public
    raw_public=read(ROOT/'experiments/r10_r8_confirmation_0479_gpu/post_run_candidate_keys.json')
    directory=HERE/'ranked';directory.mkdir(exist_ok=True);new_keys=0;cache_hits=0;started=time.monotonic();checks={}
    for qi,mid in enumerate(p['query_ids']):
        target=directory/f'q{qi:04d}.json'
        if target.exists():
            old=read(target);assert old['molecule_id']==str(mid);checks[target.name]=sha(target);continue
        a,b=map(int,p['offsets'][qi:qi+2]);ids=p['indices'][a:b];eligible=np.flatnonzero(support[ids]);records={};arms={}
        def record(index):
            if index not in records:
                v=sources.execute('SELECT source_row,smiles,normalized FROM structures WHERE idx=?',(int(index),)).fetchone();assert v is not None
                records[index]=v
            return records[index]
        for arm_index,arm in enumerate(ARMS):
            order=eligible[np.lexsort((p['source_rows'][ids[eligible]],-scores[a+eligible,arm_index]))]
            seen=set();ranked=[];limit=100 if arm=='fp_mass16' else 25
            for local in order:
                index=int(ids[local]);source_row,smiles,normal=record(index)
                if normal in known:key=known[normal];cache_hits+=1
                else:
                    key=public_keys.get(normal) or raw_public.get(smiles)
                    if key:cache_hits+=1
                    else:key=metric_key(normal);new_keys+=1
                    known[normal]=key;cache.execute('INSERT OR REPLACE INTO keys VALUES (?,?)',(normal,key))
                if not key or key in seen:continue
                assert len(key)==14;seen.add(key)
                ranked.append(dict(candidate_index=index,source_row=int(source_row),smiles=smiles,key=key,score=float(scores[a+local,arm_index])))
                if len(ranked)==limit:break
            arms[arm]=ranked
        cache.commit();save(target,dict(molecule_id=str(mid),query_index=qi,arms=arms,labels_read=False));checks[target.name]=sha(target)
        elapsed=time.monotonic()-started;state('LOCAL_CANONICAL_RANKING',active_process=True,queries_done=qi+1,queries_total=512,new_keys=new_keys,cache_hits=cache_hits,ranking_seconds=elapsed)
        disk()
        if qi%8==0 or qi==511:print('RANK',qi+1,'/512','new_keys',new_keys,'seconds',round(elapsed,1),flush=True)
    cache.close();sources.close();assert len(checks)==512
    save(HERE/'PREDICTION_FREEZE.json',dict(status='QUERY_ONLY_METRIC_RANKINGS_FROZEN',utc=utc(),queries=512,arms=list(ARMS),
        primary='fp_mass16',raw_score_freeze_sha256=sha(HERE/'RAW_SCORE_FREEZE.json'),files=checks,new_canonical_keys=new_keys,cache_hits=cache_hits,
        labels_read=False,oracle_candidate_injection=False,seconds=time.monotonic()-started))
    print('512 query-only rankings frozen; answer evaluation may now begin.',flush=True)

if __name__=='__main__':
    {'features':features,'score':score,'rank':rank}[sys.argv[1]]()
