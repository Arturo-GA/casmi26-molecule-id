"""Bounded end-to-end synthetic training check, never opens real query labels."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import hashlib,json,subprocess,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;CHECK=HERE/'checks'/os.environ.get('CASMI_CHECK_NAME','synthetic');PAY=CHECK/'payload';WORK=CHECK/'work'
def save(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2))
def make(n,prefix,train_n):
    smiles=['C','CC','CCC','CCCC'];keys={s:'toy_'+str(i) for i,s in enumerate(smiles)};index=[];labels=[];feat=np.zeros((n,25,12));support=np.zeros((n,25),bool)
    for i in range(n):
        target=i%4;mid=prefix+str(i);index.append(dict(molecule_id=mid,smiles=smiles,formulas=['C']*4,protected=i%19==0));labels.append(dict(molecule_id=mid,key=keys[smiles[target]],split='train' if i<train_n else 'validation',scaffold=prefix+str(i),source='synthetic',formula='toy'))
        feat[i,:4,0]=.2;feat[i,:4,1]=.1;feat[i,target,1]=1.;feat[i,:4,5]=1;feat[i,:4,10]=.9;support[i,:4]=True
    return index,labels,feat,support,keys
def main():
    assert not CHECK.exists();PAY.mkdir(parents=True);WORK.mkdir()
    for name,n,train_n in [('pre',4608,4096),('adapt',512,384),('new',32,0)]:
        index,labels,f,s,keys=make(n,name,train_n)
        if name=='pre':folder=WORK/'pretrain_features';prefix='bundle';save(PAY/'r22/pretrain_labels.json',labels)
        elif name=='adapt':folder=PAY/'r22';prefix='adaptation';save(folder/'adaptation_labels.json',labels);save(folder/'adaptation_candidate_keys.json',keys)
        else:folder=WORK/'new_features';prefix='bundle';save(PAY/'r22_identity_test_labels.json',labels);save(PAY/'r22_strict_test_labels.json',labels[:16])
        folder.mkdir(parents=True,exist_ok=True);np.savez_compressed(folder/(prefix+'_features.npz'),features=f,control=f,supported=s);save(folder/(prefix+'_index.json'),index);save(folder/'candidate_keys.json',keys)
    save(WORK/'r21_decision.json',dict(status='AUDITED_SIGNAL_DECISION',allow_r22_start=True,r22_mode='synthetic_only',r22_include_connectivity=False))
    env=os.environ.copy();env['CASMI_SYNTHETIC_CHECK']='1'
    proc=subprocess.run([sys.executable,'-u',str(HERE/'train.py'),str(PAY),str(WORK)],env=env,stdout=(CHECK/'execution.log').open('w'),stderr=subprocess.STDOUT,timeout=180)
    if proc.returncode:print((CHECK/'execution.log').read_text()[-7000:]);raise RuntimeError('Synthetic check failed')
    out=json.loads((WORK/'r22_results/evaluation.json').read_text());assert out['status']=='SYNTHETIC_CHECK_ONLY' and out['models']==9
    freeze=json.loads((WORK/'r22_results/freeze.json').read_text());assert not freeze['test_labels_read'] and len(freeze['checkpoint_hashes'])==9
    save(CHECK/'check.json',dict(status='PASS',synthetic_only=True,real_R22_started=False,models=9,training_steps_per_model=8,seconds=out['seconds'],train_sha256=hashlib.sha256((HERE/'train.py').read_bytes()).hexdigest(),model_sha256=hashlib.sha256((HERE/'model.py').read_bytes()).hexdigest()))
    print(json.dumps(json.loads((CHECK/'check.json').read_text()),indent=2))
if __name__=='__main__':main()
