from common import *
from core import np,pd,pa
from rdkit import Chem,RDLogger
RDLogger.DisableLog('rdApp.*')

def atom_counts(smiles):
    m=Chem.MolFromSmiles(smiles);assert m is not None
    nums=[a.GetAtomicNum() for a in m.GetAtoms()]
    return np.array([nums.count(e) for e in ELEMENTS],np.uint8)

def internal_split():
    out=HERE/'inputs';out.mkdir(exist_ok=True)
    ids=np.load(R34/'inputs/internal_ids.npy')
    columns=['key','scaffold_group','rare','libs','molecule_index']
    meta=pd.read_parquet(R32/'data/training_identities.parquet',columns=columns)
    frame=meta.iloc[ids].reset_index(drop=True);frame['query_index']=np.arange(len(frame))
    frame['selection_part']=frame.scaffold_group.map(lambda s:int(hashlib.sha256(('R36-A-B|'+str(s)).encode()).hexdigest(),16)%2)
    assert frame.groupby('scaffold_group').selection_part.nunique().max()==1
    fit=np.load(R34/'inputs/fit_ids.npy');assert not set(frame.scaffold_group)&set(meta.iloc[fit].scaffold_group)
    path=out/'internal_roster.parquet';frame.to_parquet(path,index=False)
    result=dict(utc=utc(),file_sha256=sha(path),selection='hash scaffold',partition_before_any_R36_scores=True,
        partitions={name:dict(n=int((frame.selection_part==p).sum()),rare=int(frame.loc[frame.selection_part==p,'rare'].sum()),
            scaffolds=int(frame.loc[frame.selection_part==p,'scaffold_group'].nunique())) for p,name in [(0,'A'),(1,'B')]})
    assert min(x['n'] for x in result['partitions'].values())>=1500
    save(out/'split_manifest.json',result);return result

def build_counts():
    start=time.monotonic();out=HERE/'inputs';out.mkdir(exist_ok=True)
    assert not (out/'counts_manifest.json').exists(),'No silent replacement of completed counts'
    table=pd.read_parquet(R35/'catalogue/representations.parquet',columns=['smiles'])
    path=out/'atom_counts.npy';tmp=out/'atom_counts.incomplete.npy'
    assert not tmp.exists(),'Preserve interrupted count attempt'
    arr=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.uint8,shape=(len(table),12))
    for i,smi in enumerate(table.smiles):
        arr[i]=atom_counts(smi)
        if (i+1)%25000==0:
            arr.flush();disk();state('BUILDING_ATOM_COUNTS',active_process=True,pid=os.getpid(),representations_done=i+1,representations_total=len(table))
            log('COUNT_PROGRESS',done=i+1,total=len(table),seconds=time.monotonic()-start)
    arr.flush();del arr;os.replace(tmp,path)
    result=dict(utc=utc(),rows=len(table),shape=[len(table),12],elements=list(ELEMENTS),sha256=sha(path),
        catalogue_sha256=sha(R35/'catalogue/representations.parquet'),seconds=time.monotonic()-start,
        input='public candidate SMILES only',query_labels_read=False)
    save(out/'counts_manifest.json',result);log('CANDIDATE_COUNTS_COMPLETE',seconds=result['seconds']);return result
