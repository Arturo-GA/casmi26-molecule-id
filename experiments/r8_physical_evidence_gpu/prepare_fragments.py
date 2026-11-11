"""Candidate-only one/two-cut masses. CPU one thread; no model or GPU use."""
import os
for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[n]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import hashlib,json,sys,time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;R6=HERE.parent/'r6_multiview_transfer_gpu';CACHE=HERE/'cache'
sys.path.insert(0,str(HERE.parent/'r1_energy_isomers'))
import fragment_engine as engine
START=time.monotonic()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    CACHE.mkdir(parents=True,exist_ok=True)
    if (CACHE/'fragments_ready.json').exists():raise RuntimeError('Frozen fragments exist; do not regenerate')
    assert engine.HAVE_NUMBA
    molecules=json.loads((R6/'upload/molecules.json').read_text())
    with np.load(R6/'upload/arrays.npz') as a:used=np.unique(a['cand_ids'])
    wanted=set(used.tolist());one=[];two=[];o1=[0];o2=[0];structure=np.zeros((len(molecules),6),np.float32);unsupported=[]
    processed=0
    for i,m in enumerate(molecules):
        lv=None
        if i in wanted:
            lv=engine.fragment_levels(m['smiles'],max_breaks=2,max_bonds_2=65)
            if lv is None or abs(lv[0][0]-m['mass'])>.001:
                unsupported.append(i);lv=None
            processed+=1
        if lv is not None:
            f1=np.sort(np.concatenate(lv[:2]));f2=lv[2]
            one.append(f1);two.append(f2);o1.append(o1[-1]+len(f1));o2.append(o2[-1]+len(f2))
            structure[i]=[m['heavy']/55,m['bonds']/65,m['rings']/10,np.log1p(len(f1))/8,np.log1p(len(f2))/8,1.]
        else:o1.append(o1[-1]);o2.append(o2[-1])
        if i in wanted and processed%10000==0:
            elapsed=time.monotonic()-START
            print(f'Fragments {processed}/{len(used)} {elapsed:.1f}s remaining~{elapsed*(len(used)/processed-1):.0f}s',flush=True)
    np.savez_compressed(CACHE/'fragments.npz',one=np.concatenate(one),two=np.concatenate(two),one_offsets=np.array(o1,np.int64),
        two_offsets=np.array(o2,np.int64),structure=structure)
    manifest=dict(status='COMPLETE',used_molecules=len(used),unsupported=unsupported,one_masses=o1[-1],two_masses=o2[-1],
        elapsed_seconds=time.monotonic()-START,engine_sha256=sha(Path(engine.__file__)),
        molecules_sha256=sha(R6/'upload/molecules.json'),fragments_sha256=sha(CACHE/'fragments.npz'))
    (CACHE/'fragments_ready.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8');print(json.dumps(manifest),flush=True)
if __name__=='__main__':main()
