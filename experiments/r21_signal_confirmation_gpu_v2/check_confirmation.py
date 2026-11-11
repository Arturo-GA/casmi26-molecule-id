"""Exercise the actual R21 evaluator with known synthetic outcomes and poison R22 labels."""
import os
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
import hashlib,json,subprocess,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;OUT=HERE/'checks/confirmation_fixture'
def save(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x))
def main():
    assert not OUT.exists();payload=OUT/'payload';work=OUT/'work';features=work/'new_features';features.mkdir(parents=True);payload.mkdir()
    index=[];labels=[];ss=['candidate_'+str(i) for i in range(25)];keys={s:'key_'+s for s in ss};raw=np.zeros((256,25,12));raw[:,:,0]=.5;raw[:,:,1]=.2;raw[:,0,1]=0;raw[:,1,1]=1
    for i in range(256):
        mid='toy_'+str(i);index.append(dict(molecule_id=mid,smiles=ss,formulas=['C']*25,protected=False));labels.append(dict(molecule_id=mid,key=keys[ss[1]],scaffold='toy_scaf_'+str(i),scaffold_new=i<128))
    save(features/'bundle_index.json',index);save(features/'candidate_keys.json',keys);save(features/'feature_audit.json',dict(hashes={}))
    np.savez_compressed(features/'bundle_features.npz',features=raw,control=raw,supported=np.ones((256,25),bool))
    save(payload/'r21_confirmation_labels.json',labels);save(work/'r10_baseline_integrity.json',dict(status='PASS',faults=[]))
    for name in ('r22_identity_test_labels.json','r22_strict_test_labels.json'):(payload/name).write_text('DO NOT READ: INVALID JSON')
    with (OUT/'execution.log').open('w') as log:proc=subprocess.run([sys.executable,str(HERE/'confirm.py'),str(payload),str(work)],stdout=log,stderr=subprocess.STDOUT,timeout=60)
    assert proc.returncode==0,(OUT/'execution.log').read_text()[-4000:]
    decision=json.loads((work/'r21_decision.json').read_text());assert decision['quality_confirmed'] and not decision['connectivity_confirmed']
    assert decision['metrics']['base']['mrr25']==.5 and decision['metrics']['quality@0.2']['mrr25']==1 and decision['ranking_metric_checks']==4096
    result=dict(status='PASS',synthetic_only=True,expected_quality_confirmed=True,expected_connectivity_confirmed=False,poison_R22_labels_unread=True,metric_checks=4096,code_sha256=hashlib.sha256((HERE/'confirm.py').read_bytes()).hexdigest());save(OUT/'check.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':main()
