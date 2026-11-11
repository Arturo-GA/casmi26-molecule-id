"""Evaluate ONLY R21 reserved labels, decide feature scope, never open R22 tests."""
import os
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
import hashlib,json,sys,time
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def compound(f):
    w=np.tile([.4,.25,.25,.1],(len(f),1));w[f[:,11]==0,3]=0
    return (f[:,[1,2,3,4]]*w).sum(1)/w.sum(1)
def fuse(ss,score,support,weight,protected):
    out=ss[:]
    if protected:return out
    slots=[i for i in range(len(ss)) if support[i]];ranks={i:j+1 for j,i in enumerate(sorted(slots,key=lambda i:(-float(score[i]),i)))}
    chosen=sorted(slots,key=lambda i:(-((1-weight)/(4+i)+weight/(3+ranks[i])),i))
    for to,src in zip(slots,chosen):out[to]=ss[src]
    return out
def main():
    payload=Path(sys.argv[1]);work=Path(sys.argv[2]);features=work/'new_features';start=time.monotonic();integ=read(work/'r10_baseline_integrity.json');assert integ['status']=='PASS',integ['faults']
    index=read(features/'bundle_index.json');keys=read(features/'candidate_keys.json')
    with np.load(features/'bundle_features.npz') as z:f=z['features'];c=z['control'];supported=z['supported']
    names=['base']+[a+'@'+str(w) for a in ['coverage','quality','connected','scrambled','formula_shuffle'] for w in [.2,.1,1.]];pred=[]
    for qi,q in enumerate(index):
        ss=q['smiles'];n=len(ss);real=compound(f[qi,:n]);perm=real.copy()
        for formula in sorted(set(q['formulas'])):
            group=[i for i,x in enumerate(q['formulas']) if x==formula and supported[qi,i]]
            if len(group)>1:
                seed=int(hashlib.sha256(('21078:'+q['molecule_id']+':community:'+formula).encode()).hexdigest()[:16],16);perm[group]=perm[np.random.default_rng(seed).permutation(group)]
        signals={'coverage':f[qi,:n,0],'quality':f[qi,:n,1],'connected':real,'scrambled':compound(c[qi,:n]),'formula_shuffle':perm}
        ranks=[ss]+[fuse(ss,signals[a],supported[qi,:n],w,q['protected']) for a in signals for w in [.2,.1,1.]]
        for p in ranks:assert sorted(p)==sorted(ss) and len(p)==len(set(keys[s] for s in p))
        pred.append(ranks)
    frozen=dict(utc=datetime.now(timezone.utc).isoformat(),methods=names,ids=[q['molecule_id'] for q in index],predictions=pred,labels_read=False,feature_hashes=read(features/'feature_audit.json')['hashes'])
    save(work/'r21_predictions_frozen.json',frozen)
    # First and only reserved label file opened in this process.
    labels=read(payload/'r21_confirmation_labels.json');assert len(labels)==256
    lookup={q['molecule_id']:i for i,q in enumerate(index)};rr=np.zeros((len(labels),len(names)))
    for i,label in enumerate(labels):
        qi=lookup[label['molecule_id']]
        for j in range(len(names)):rr[i,j]=next((1/(k+1) for k,s in enumerate(pred[qi][j]) if keys[s]==label['key']),0.)
    np.testing.assert_array_equal(rr>0,np.tile(rr[:,:1]>0,(1,len(names))))
    metrics={name:dict(n=len(labels),mrr25=float(rr[:,j].mean()),top1=int((rr[:,j]==1).sum()),recall25=int((rr[:,j]>0).sum()),corrected=int(((rr[:,j]==1)&(rr[:,0]!=1)).sum()),damaged=int(((rr[:,j]!=1)&(rr[:,0]==1)).sum())) for j,name in enumerate(names)}
    groups,inv=np.unique([r['scaffold'] for r in labels],return_inverse=True);counts=np.bincount(inv);draw=np.random.default_rng(21291).integers(0,len(groups),(10000,len(groups)))
    def contrast(a,b):
        d=rr[:,names.index(a)]-rr[:,names.index(b)];s=np.bincount(inv,weights=d);v=s[draw].sum(1)/counts[draw].sum(1)
        return dict(delta=float(d.mean()),ci95=np.quantile(v,[.025,.975]).tolist(),ci975=np.quantile(v,[.0125,.9875]).tolist())
    contrasts={name:contrast(a,b) for name,a,b in [('quality_vs_base','quality@0.2','base'),('quality_vs_coverage','quality@0.2','coverage@0.2'),('connected_vs_base','connected@0.2','base'),('connected_vs_quality','connected@0.2','quality@0.2'),('connected_vs_scrambled','connected@0.2','scrambled@0.2')]}
    quality=contrasts['quality_vs_coverage']['ci975'][0]>0 and contrasts['quality_vs_base']['ci95'][0]>0 and metrics['quality@0.2']['top1']>=metrics['base']['top1']
    connected=contrasts['connected_vs_quality']['ci975'][0]>0 and contrasts['connected_vs_base']['ci95'][0]>0 and contrasts['connected_vs_scrambled']['ci95'][0]>0 and metrics['connected@0.2']['top1']>=metrics['base']['top1']
    novelty_strata={}
    for strict in (True,False):
        ix=[i for i,r in enumerate(labels) if bool(r['scaffold_new'])==strict];assert len(ix)==128
        vv=rr[ix];sg,si=np.unique([labels[i]['scaffold'] for i in ix],return_inverse=True);nc=np.bincount(si);sample=np.random.default_rng(21292).integers(0,len(sg),(10000,len(sg)))
        sm={name:dict(n=len(ix),top1=int((vv[:,j]==1).sum()),mrr25=float(vv[:,j].mean())) for j,name in enumerate(names)};cc={}
        for key,a,b in [('quality_vs_base','quality@0.2','base'),('quality_vs_coverage','quality@0.2','coverage@0.2'),('connected_vs_quality','connected@0.2','quality@0.2')]:
            d=vv[:,names.index(a)]-vv[:,names.index(b)];sums=np.bincount(si,weights=d);bb=sums[sample].sum(1)/nc[sample].sum(1);cc[key]=dict(delta=float(d.mean()),ci95=np.quantile(bb,[.025,.975]).tolist(),ci975=np.quantile(bb,[.0125,.9875]).tolist())
        novelty_strata['historically_new_scaffold' if strict else 'known_scaffold_new_identity']=dict(metrics=sm,contrasts=cc,scaffolds=len(sg))
    # Independent metric reconstruction from persisted rankings, separate implementation.
    disk=read(work/'r21_predictions_frozen.json');checks=0
    for label in labels:
        qi=lookup[label['molecule_id']]
        for method,ranking in zip(names,disk['predictions'][qi]):
            kk=[keys[s] for s in ranking];r=1/(kk.index(label['key'])+1) if label['key'] in kk else 0.;assert r==rr[labels.index(label),names.index(method)];checks+=1
    decision=dict(status='AUDITED_SIGNAL_DECISION',utc=datetime.now(timezone.utc).isoformat(),quality_confirmed=bool(quality),connectivity_confirmed=bool(connected),r22_mode='confirmed_features' if quality or connected else 'exploratory_conditional_corrections_no_signal_claim',r22_include_connectivity=bool(connected),metrics=metrics,contrasts=contrasts,baseline_integrity='PASS',ranking_metric_checks=checks,allow_r22_start=True,read_r22_test_labels=False,selection_weights_fixed=True,submission=False,seconds=time.monotonic()-start,hashes={'predictions':sha(work/'r21_predictions_frozen.json'),'labels':sha(payload/'r21_confirmation_labels.json'),'code':sha(Path(__file__))})
    decision['novelty_scope']='All256 identities new; only128 scaffolds historically new. Do not conflate these claims.';decision['novelty_strata']=novelty_strata
    save(work/'r21_decision.json',decision);np.savez_compressed(work/'r21_metric_arrays.npz',rr=rr,methods=names)
    print('R21 CONFIRMATION COMPLETE',json.dumps({k:v for k,v in decision.items() if k not in ('hashes','metrics')}),flush=True)
    print('R21 METRICS',json.dumps(metrics),flush=True)
if __name__=='__main__':main()
