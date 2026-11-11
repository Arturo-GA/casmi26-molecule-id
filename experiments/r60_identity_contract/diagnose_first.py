"""Bounded, answer-free reproduction of R59's first identity mismatch."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[name]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import sys,json,time,hashlib,importlib.util,sqlite3,shutil
from pathlib import Path
from datetime import datetime,timezone
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from metric_key import metric_key
from rdkit import Chem,RDLogger,rdBase
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog('rdApp.*')

def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def save(path,obj):path.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
def route(s):
    m=Chem.MolFromSmiles(s);Chem.RemoveStereochemistry(m)
    en=rdMolStandardize.TautomerEnumerator();out=en.Enumerate(m)
    can=en.Canonicalize(m)
    return dict(metric=metric_key(s),canonical_smiles=Chem.MolToSmiles(can),
                status=str(out.status),tautomers=len(out),max_tautomers=en.GetMaxTautomers(),max_transforms=en.GetMaxTransforms())

def main():
    assert shutil.disk_usage(ROOT).free>=20*1024**3
    assert rdBase.rdkitVersion=='2026.03.3'
    r59=ROOT/'experiments/r59_public_retrieval_integration'
    fpfile=ROOT/'experiments/r48_public_base_transfer/cache/public_bundle/features.py'
    spec=importlib.util.spec_from_file_location('r60_public_features',fpfile)
    feature=importlib.util.module_from_spec(spec);spec.loader.exec_module(feature)
    panels=read(r59/'inputs/panels.json');strings=read(r59/'inputs/structure_smiles.json')
    old=set(read(ROOT/'experiments/r48_public_base_transfer/inputs/public_candidate_smiles.json'))
    keys={}
    for p in panels:
        for v in p['candidates']:keys.setdefault(v['smiles'],set()).add(v['key'])
    start=int(read(r59/'state.json')['structures_done'])-1
    begun=time.monotonic();found=None
    for i in range(start,min(start+1000,len(strings))):
        s=strings[i]
        if s in old:continue
        result=feature.structure(s,2048)
        if keys[s]!={result[0]}:
            normal_m=Chem.MolFromSmiles(s);Chem.RemoveStereochemistry(normal_m)
            normal=Chem.MolToSmiles(normal_m)
            found=dict(index=i,smiles=s,normalized=normal,cached_keys=sorted(keys[s]),public_key=result[0],
                       raw=route(s),normalized_route=route(normal),repeat_public_keys=[feature.structure(s,2048)[0] for _ in range(2)],
                       memberships=[dict(query=p['molecule_id'],index=j,base=j<25,arms=[a for a,idx in p['arms'].items() if j in idx]) for p in panels for j,v in enumerate(p['candidates']) if v['smiles']==s])
            cache=sqlite3.connect(f'file:{(ROOT/"experiments/r58_two_stage_pubchem/fine_cache/canonical_keys.sqlite").as_posix()}?mode=ro',uri=True)
            row=cache.execute('SELECT metric_key FROM keys WHERE normalized=?',(normal,)).fetchone();cache.close()
            found['r58_cached_key']=row[0] if row else None
            cache=sqlite3.connect(f'file:{(r59/"cache/control_keys.sqlite").as_posix()}?mode=ro',uri=True)
            row=cache.execute('SELECT metric_key FROM keys WHERE normalized=?',(normal,)).fetchone();cache.close()
            found['r59_control_cached_key']=row[0] if row else None
            break
    result=dict(status='MISMATCH_REPRODUCED' if found else 'NOT_FOUND_IN_BOUNDED_WINDOW',utc=datetime.now(timezone.utc).isoformat(),
                seconds=time.monotonic()-begun,rdkit=rdBase.rdkitVersion,window_start=start,window_size=1000,
                found=found,labels_read=False,gpu=False,source_hashes={str(p.relative_to(ROOT)):digest(p) for p in [fpfile,ROOT/'tools/metric_key.py',r59/'inputs/panels.json',r59/'inputs/structure_smiles.json']})
    save(HERE/'FIRST_DIAGNOSTIC.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':main()
