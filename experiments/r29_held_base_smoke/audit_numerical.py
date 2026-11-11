"""Recompute every Kaggle R28 score with local CPU networks; no GPU or training."""
import os,sys,json,hashlib,time
from pathlib import Path
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS']:os.environ[k]='1'
HERE=Path(__file__).resolve().parent;UP=HERE/'upload';sys.path.insert(0,str(UP))
import numpy as np,torch
from student_model import Presence

def main():
    start=time.monotonic();torch.set_num_threads(1);torch.set_num_interop_threads(1);path=HERE/'checks/numerical';z=np.load(path/'features.npz');info=json.loads((path/'expected.json').read_text(encoding='utf-8'))
    mol=np.unpackbits(z['mol'],axis=1);frag=np.unpackbits(z['frag'],axis=1);desc=z['desc'];weights=z['weights'];offsets=z['offsets'];members=np.repeat(np.arange(len(info)),np.diff(offsets));pred=[]
    manifest=json.loads((UP/'launch_manifest.json').read_text())
    for seed in [27011,27012,27013]:
        file=UP/f'r28_full_{seed}.pt';assert hashlib.sha256(file.read_bytes()).hexdigest()==manifest['files'][file.name]
        ck=torch.load(file,map_location='cpu',weights_only=True);model=Presence(ck['input_dim'],'full');model.load_state_dict(ck['state_dict']);model.eval();num=np.zeros((len(info),3));sq=np.zeros_like(num)
        for e in range(3):
            for lo in range(0,len(frag),8192):
                hi=min(lo+8192,len(frag));one=np.eye(3,dtype=np.float32)[np.full(hi-lo,e)]
                x=np.concatenate([mol[members[lo:hi]],frag[lo:hi],(desc[lo:hi,None,:]*one[:,:,None]).reshape(hi-lo,-1),one],axis=1)
                with torch.inference_mode():p=torch.sigmoid(model(torch.tensor(x))-np.log(ck['pos_weight'])).numpy().astype(float)
                num[:,e]+=np.bincount(members[lo:hi],weights=p*weights[lo:hi,e],minlength=len(info));sq[:,e]+=np.bincount(members[lo:hi],weights=p*p,minlength=len(info))
        pred.append(np.mean(num/np.sqrt(sq),axis=1))
    expected=np.array([r['seeds'] for r in info]).T;actual=np.array(pred);np.testing.assert_allclose(actual,expected,rtol=5e-5,atol=2e-6)
    ensemble=actual.mean(0);np.testing.assert_allclose(ensemble,[r['expected'] for r in info],rtol=5e-5,atol=2e-6)
    report=dict(status='PASS_ALL_NUMERICAL_SCORES',seconds=time.monotonic()-start,candidates=len(info),seed_scores=int(actual.size),max_absolute_error=float(abs(actual-expected).max()),
        source_features_sha256=hashlib.sha256((path/'features.npz').read_bytes()).hexdigest(),confirmation_read=False,gpu_used=False)
    (HERE/'checks/numerical_audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
