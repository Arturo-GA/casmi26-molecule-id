"""Prepare family annotations only; no external spectrum is added to R6 training."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[name]='1'
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['PYTHONDONTWRITEBYTECODE']='1'
import ctypes
ctypes.windll.kernel32.GetCurrentProcess.restype=ctypes.c_void_p
ctypes.windll.kernel32.SetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
assert ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.windll.kernel32.GetCurrentProcess(),1)
import collections,hashlib,io,json,time
from pathlib import Path
import numpy as np
import pyarrow as pa
from rdkit import Chem,RDLogger,rdBase
RDLogger.DisableLog('rdApp.*');pa.set_cpu_count(1)
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];OUT=HERE/'input';OUT.mkdir(exist_ok=True)
START=time.monotonic()
FIELDS=('NPC_PATHWAYS','NPC_SUPERCLASSES','CHEMONT_SUPERCLASS','CHEMONT_CLASS')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def log(s):print(f'[{time.monotonic()-START:.1f}s] {s}',flush=True)
def save(n,v):(OUT/n).write_text(json.dumps(v,indent=2,allow_nan=False),encoding='utf-8')
def h(s):return hashlib.sha256(('R13-20261101:'+s).encode()).hexdigest()
def labels(m):
    return {f:sorted(set(t.strip() for t in m.get(f,'').split('|') if t.strip() and t.strip().lower() not in ('none','nan','n/a','unknown'))) for f in FIELDS}
def main():
    assert not (OUT/'manifest.json').exists(),'Frozen inputs already exist'
    source=next((ROOT/'experiments/r10_r8_confirmation_0479_gpu/cache').glob('*.mgf.zst'))
    assert sha(source)=='aee5a595960ef1284fe9977b6560a1ff771c07bb28c4a8e2e2ef47020b35724e'
    meta=json.loads((source.parent/'zenodo_metadata.json').read_text());assert meta['metadata']['license']['id']=='cc-by-4.0'
    r6=ROOT/'experiments/r6_multiview_transfer_gpu/upload'
    molecules=json.loads((r6/'molecules.json').read_text());panel=json.loads((r6/'panel.json').read_text())
    train={r['key']:i for i,r in enumerate(panel) if r['split']=='train'}
    known={r['smiles']:r['key'] for r in molecules};memo={};annot={};conflicts=set();counts=collections.Counter()
    with io.TextIOWrapper(pa.CompressedInputStream(pa.OSFile(str(source),'rb'),'zstd'),encoding='utf-8') as stream:
        m={}
        for line in stream:
            line=line.strip()
            if line=='BEGIN IONS':m={}
            elif '=' in line:
                k,v=line.split('=',1);m[k]=v
            elif line=='END IONS':
                counts['records']+=1
                if 'NIST' in '|'.join(m.values()).upper():counts['excluded_nist_metadata']+=1;continue
                smi=m.get('SMILES','')
                if smi not in memo:
                    key=known.get(smi)
                    if key is None:
                        mol=Chem.MolFromSmiles(smi)
                        if mol is not None:
                            Chem.RemoveStereochemistry(mol);key=known.get(Chem.MolToSmiles(mol))
                    memo[smi]=key
                key=memo[smi]
                if key not in train:continue
                value=labels(m)
                if not any(value.values()):continue
                if key in annot and annot[key]!=value:conflicts.add(key)
                else:annot[key]=value
                if counts['records']%50000==0:log(f'records={counts["records"]} annotations_on_R6_train={len(annot)}')
    for key in conflicts:annot.pop(key,None)
    counts['unique_source_smiles']=len(memo);counts['conflicting_training_identity_labels']=len(conflicts)
    counts['annotated_R6_training_identities']=len(annot)
    log(json.dumps(dict(counts)))
    # An independent family-head early-stopping subset is carved ONLY from R6 train.
    # Group all identities sharing scaffold OR formula together, avoiding analogue leakage.
    qids=sorted(train[k] for k in annot);parent=list(range(len(qids)));seen={}
    def root(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    for j,i in enumerate(qids):
        for field in ('scaffold','formula'):
            value=(field,panel[i][field])
            if value in seen:parent[root(j)]=root(seen[value])
            else:seen[value]=j
    grouped=collections.defaultdict(list)
    for j,i in enumerate(qids):grouped[root(j)].append(i)
    partitions={}
    for values in grouped.values():
        gid=min(panel[i]['key'] for i in values)
        split='family_validation' if int(h(gid)[:8],16)%5==0 else 'family_train'
        for i in values:partitions[i]=split
    fit=np.array([i for i in qids if partitions[i]=='family_train'],np.int64)
    val=np.array([i for i in qids if partitions[i]=='family_validation'],np.int64)
    vocab=[];group_ids=[];support=[]
    for group,f in enumerate(FIELDS):
        c=collections.Counter(x for i in fit for x in annot[panel[i]['key']][f])
        eligible=sorted(k for k,v in c.items() if v>=20 and len(fit)-v>=20)
        for label in eligible:vocab.append(f+'::'+label);group_ids.append(group);support.append(c[label])
    y=np.zeros((len(panel),len(vocab)),np.float32);mask=np.zeros_like(y)
    for i in qids:
        an=annot[panel[i]['key']]
        for j,name in enumerate(vocab):
            f,label=name.split('::',1)
            # Missing annotation level is unknown, never an all-negative training target.
            if an[f]:mask[i,j]=1.;y[i,j]=float(label in an[f])
    report=dict(status='PREPARED',counts=dict(counts),family_train=len(fit),family_validation=len(val),labels=len(vocab),
        labels_per_level={f:sum(x.startswith(f+'::') for x in vocab) for f in FIELDS},connected_groups=len(grouped),
        source_url='https://zenodo.org/records/20042904',source_sha256=sha(source),license='CC-BY-4.0',creator='Luca Cappelletti',
        external_spectra_used_for_training=0,annotation_type='computational NPClassifier and ChemOnt; not curated truth',
        supervised_identity_scope='R6 train only; held-out R6 annotations never collected; R10 queries/results never opened',
        matching='Exact SMILES or stereo-stripped canonical SMILES to known metric-key catalogue; unmatched excluded',
        rdkit=rdBase.rdkitVersion,elapsed_seconds=time.monotonic()-START)
    save('preparation.json',report);save('vocabulary.json',dict(labels=vocab,group_ids=group_ids,support_in_family_train=support))
    save('supervised_identities.json',[dict(qid=i,key=panel[i]['key'],formula=panel[i]['formula'],scaffold=panel[i]['scaffold'],split=partitions[i]) for i in qids])
    for field in ('key','formula','scaffold'):
        assert not {panel[i][field] for i in fit}&{panel[i][field] for i in val},field
    assert len(fit)>=300 and len(val)>=80 and len(vocab)>=8,('Insufficient family supervision',report)
    np.savez_compressed(OUT/'labels.npz',y=y,mask=mask,fit=fit,validation=val,group_ids=np.array(group_ids,np.int64))
    report['files']={n:sha(OUT/n) for n in ('labels.npz','vocabulary.json','supervised_identities.json','preparation.json')}
    report['r6_manifest_sha256']=sha(r6/'input_manifest.json');report['prepare_sha256']=sha(__file__)
    save('manifest.json',report);log(json.dumps(report))
if __name__=='__main__':main()
