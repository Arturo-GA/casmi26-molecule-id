"""Public structures only: no query identity, formula, split, or prediction access."""
from r35_common import *
import collections, sqlite3
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq
from rdkit import Chem, RDLogger, DataStructs
from rdkit.Chem import rdMolDescriptors, rdFingerprintGenerator
sys.path.insert(0,str(ROOT/'tools'))
from metric_key import metric_key
pa.set_cpu_count(1);pa.set_io_thread_count(1);RDLogger.DisableLog('rdApp.*')
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=4096,includeChirality=False)
ELEMENTS = {1,5,6,7,8,9,14,15,16,17,34,35,53}

def parse_structure(text):
    m=Chem.MolFromSmiles(text)
    if m is None: return None,'parse_failure'
    Chem.RemoveStereochemistry(m)
    if len(Chem.GetMolFrags(m))!=1:return None,'multiple_components'
    if Chem.GetFormalCharge(m)!=0 or any(a.GetNumRadicalElectrons() for a in m.GetAtoms()):return None,'charge_or_radical'
    if not 3<=m.GetNumHeavyAtoms()<=100:return None,'heavy_atoms_outside_3_100'
    zs={a.GetAtomicNum() for a in m.GetAtoms()}
    if 6 not in zs or not zs<=ELEMENTS:return None,'outside_organic_elements'
    return m,None

def encode(m,key=None):
    smi=Chem.MolToSmiles(m)
    key=key or metric_key(smi)
    if not key or len(key)!=14: return None
    fp=np.zeros(4096,np.uint8);DataStructs.ConvertToNumpyArray(GEN.GetFingerprint(m),fp)
    return smi,key,float(rdMolDescriptors.CalcExactMolWt(m)),np.packbits(fp).tobytes()

def sources():
    # No identity-fold tables or evaluation panels used in this catalogue.
    train=pq.read_table(TRAIN_KEYS,columns=['normalized_smiles','metric_key'],use_threads=False).to_pandas()
    coco=pq.read_table(COCONUT,columns=['canonical_smiles','exact_mass'],use_threads=False).to_pandas()
    return train,coco

def check_public_train_cache():
    cached=set(pq.read_table(TRAIN_KEYS,columns=['normalized_smiles'],use_threads=False).column(0).to_pylist())
    observed=set()
    for b in pq.ParquetFile(ROOT/'data/train.parquet').iter_batches(batch_size=32768,columns=['normalized_smiles'],use_threads=False):
        observed.update(b.column(0).to_pylist())
    assert cached==observed,'Public structural cache incomplete or extra structures'
    result=dict(utc=utc(),passed=True,unique_public_train_smiles=len(observed),columns_read=['normalized_smiles'],query_label_join=False)
    save(HERE/'checks/public_train_cache.json',result)
    return result

def build():
    start=time.monotonic();disk();train,coco=sources()
    assert not (HERE/'catalogue/manifest.json').exists(),'Reconcile existing completed catalogue first'
    out=HERE/'catalogue';out.mkdir(parents=True,exist_ok=True)
    conn=sqlite3.connect(out/'representations.sqlite')
    conn.execute('CREATE TABLE IF NOT EXISTS rep (smi TEXT PRIMARY KEY, mkey TEXT NOT NULL, mass REAL NOT NULL, fp BLOB NOT NULL, source INTEGER NOT NULL)')
    conn.execute('CREATE TABLE IF NOT EXISTS progress (source TEXT PRIMARY KEY, next_row INTEGER NOT NULL, counters TEXT NOT NULL)')
    totals={}
    for name,frame,bit in [('train',train,1),('coconut',coco,2)]:
        old=conn.execute('SELECT next_row,counters FROM progress WHERE source=?',(name,)).fetchone()
        begin=int(old[0]) if old else 0;counters=collections.Counter(json.loads(old[1]) if old else {})
        for i in range(begin,len(frame)):
            row=frame.iloc[i];raw=str(row['normalized_smiles' if bit==1 else 'canonical_smiles'])
            m,reason=parse_structure(raw)
            if reason:counters[reason]+=1
            else:
                smi=Chem.MolToSmiles(m);existing=conn.execute('SELECT mkey FROM rep WHERE smi=?',(smi,)).fetchone()
                if existing:
                    if bit==1:assert existing[0]==str(row['metric_key'])
                    conn.execute('UPDATE rep SET source=source|? WHERE smi=?',(bit,smi));counters['duplicate_representation']+=1
                else:
                    encoded=encode(m,str(row['metric_key']) if bit==1 else None)
                    if encoded is None:counters['canonicalization_failure']+=1
                    else:
                        conn.execute('INSERT INTO rep VALUES (?,?,?,?,?)',(*encoded,bit));counters['new_representation']+=1
                if bit==2 and abs(rdMolDescriptors.CalcExactMolWt(m)-float(row['exact_mass']))>0.001:
                    counters['published_mass_difference_over_1mDa']+=1
            if (i+1)%1000==0 or i+1==len(frame):
                conn.execute('INSERT OR REPLACE INTO progress VALUES (?,?,?)',(name,i+1,json.dumps(counters)));conn.commit()
                disk();elapsed=time.monotonic()-start
                state('BUILDING_PUBLIC_CATALOGUE',active_process=True,pid=os.getpid(),source=name,source_rows_done=i+1,source_rows_total=len(frame),elapsed_seconds=elapsed,counters=dict(counters))
                log('CATALOGUE_PROGRESS',source=name,done=i+1,total=len(frame),elapsed_seconds=round(elapsed,2))
        totals[name]=dict(counters)
    n=conn.execute('SELECT COUNT(*) FROM rep').fetchone()[0]
    assert n>100000
    failures=sum(v.get('parse_failure',0)+v.get('canonicalization_failure',0) for v in totals.values())
    assert failures/(len(train)+len(coco))<=0.001,'Uncontrolled structural failures exceed0.1%'
    fp=np.lib.format.open_memmap(out/'fingerprints.npy',mode='w+',dtype=np.uint8,shape=(n,512))
    records=[];offset=0
    cur=conn.execute('SELECT smi,mkey,mass,fp,source FROM rep ORDER BY smi')
    while True:
        rows=cur.fetchmany(10000)
        if not rows:break
        for j,(smi,key,mass,bits,source) in enumerate(rows):
            fp[offset+j]=np.frombuffer(bits,np.uint8);records.append((smi,key,mass,source))
        offset+=len(rows)
    assert offset==n;fp.flush();del fp;conn.close()
    table=pd.DataFrame(records,columns=['smiles','key','mass','source']);table.to_parquet(out/'representations.parquet',index=False)
    grouped=table.groupby('key',sort=True)
    result=dict(status='PUBLIC_CATALOGUE_FROZEN',utc=utc(),seconds=time.monotonic()-start,
        source_rows=dict(train=len(train),coconut=len(coco)),counters=totals,representations=n,identities=int(table.key.nunique()),
        train_identities=int(table.loc[(table.source&1)!=0,'key'].nunique()),coconut_identities=int(table.loc[(table.source&2)!=0,'key'].nunique()),
        max_representations_per_key=int(grouped.size().max()),multiple_representation_keys=int((grouped.size()>1).sum()),
        max_mass_spread_per_key=float((grouped.mass.max()-grouped.mass.min()).max()),query_or_label_access=False,
        files={p.name:sha(p) for p in (out/'representations.parquet',out/'fingerprints.npy')},
        attribution='data/external/coconut/COCONUT_ATTRIBUTION.md')
    save(out/'manifest.json',result);log('CATALOGUE_FROZEN',identities=result['identities'],representations=n)
    return result
