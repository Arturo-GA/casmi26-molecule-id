"""Sequential R22: pretrain, adapt to cached community base, freeze, then unblind."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import hashlib,json,sys,time,copy,re
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import torch
from torch.nn import functional as F
from model import Ranker,features,order,rr
SYNTHETIC_CHECK=os.environ.get('CASMI_SYNTHETIC_CHECK')=='1'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def target(index,labels,keys):
    truth={r['molecule_id']:r['key'] for r in labels};result=[]
    for row in index:
        candidates=[keys[s] for s in row['smiles']];key=truth[row['molecule_id']];result.append(candidates.index(key) if key in candidates else -1)
    return np.asarray(result,np.int64)
def bundle(path,prefix='bundle'):
    with np.load(path/(prefix+'_features.npz')) as z:a={k:z[k] for k in z.files}
    return a,read(path/(prefix+'_index.json'))
def main():
    payload=Path(sys.argv[1]);work=Path(sys.argv[2]);out=work/'r22_results';out.mkdir(exist_ok=True);start=time.monotonic();decision=read(work/'r21_decision.json');assert decision['status']=='AUDITED_SIGNAL_DECISION' and decision['allow_r22_start']
    assert not (out/'training_start.json').exists();save(out/'training_start.json',dict(utc=datetime.now(timezone.utc).isoformat(),r21_decision_sha256=sha(work/'r21_decision.json'),mode=decision['r22_mode'],connectivity=decision['r22_include_connectivity'],test_labels_read=False))
    torch.set_num_threads(1);torch.set_num_interop_threads(1);assert torch.cuda.is_available();device='cuda';torch.cuda.set_per_process_memory_fraction(min(1.,6*1024**3/torch.cuda.get_device_properties(0).total_memory));torch.use_deterministic_algorithms(True)
    pre,preidx=bundle(work/'pretrain_features');adapt,adidx=bundle(payload/'r22','adaptation');new,newidx=bundle(work/'new_features')
    prelabels=read(payload/'r22/pretrain_labels.json');adlabels=read(payload/'r22/adaptation_labels.json');pl={r['molecule_id']:r for r in prelabels};al={r['molecule_id']:r for r in adlabels}
    pt=target(preidx,prelabels,read(work/'pretrain_features/candidate_keys.json'));at=target(adidx,adlabels,read(payload/'r22/adaptation_candidate_keys.json'))
    pretrain=np.array([i for i,r in enumerate(preidx) if pl[r['molecule_id']]['split']=='train']);preval=np.array([i for i,r in enumerate(preidx) if pl[r['molecule_id']]['split']=='validation']);adtrain=np.array([i for i,r in enumerate(adidx) if al[r['molecule_id']]['split']=='train']);adval=np.array([i for i,r in enumerate(adidx) if al[r['molecule_id']]['split']=='validation'])
    assert len(pretrain)==4096 and len(preval)==512 and len(adtrain)==384 and len(adval)==128
    assert not {al[adidx[i]['molecule_id']]['scaffold'] for i in adtrain}&{al[adidx[i]['molecule_id']]['scaffold'] for i in adval}
    scores={};cal=[];history=[];reload_checks=[];baseline=-np.log(1+np.arange(1,26,dtype=np.float32));grid=[0.,.25,.5,1.]
    def fit(model,x,valid,y,index,sup,tr,va,epochs,lr,tag):
        good=tr[(y[tr]>=0)&np.array([not index[i]['protected'] and sup[i,y[i]] if y[i]>=0 else False for i in tr])];assert len(good)>50
        opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.001);tx=torch.tensor(x,device=device);vm=torch.tensor(valid,device=device);ty=torch.tensor(y,device=device);base=torch.tensor(baseline,device=device)
        best=None;best_mrr=-1.;best_alpha=0.;stall=0
        for epoch in range(min(2,epochs) if SYNTHETIC_CHECK else epochs):
            if time.monotonic()-start>5000:raise TimeoutError('R22 training budget exceeded; checkpoint preserved')
            model.train();losses=[]
            permutation=np.random.permutation(good)
            for j in range(0,min(128,len(permutation)) if SYNTHETIC_CHECK else len(permutation),64):
                ids=permutation[j:j+64];res=model(tx[ids]);res=res.masked_fill(~torch.tensor(sup[ids],device=device),0.);logits=(base+res).masked_fill(~vm[ids],-1e4);loss=F.cross_entropy(logits,ty[ids]);assert torch.isfinite(loss)
                opt.zero_grad(set_to_none=True);loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.);assert torch.isfinite(norm);opt.step();losses.append(float(loss))
            model.eval()
            with torch.inference_mode():res=model(tx[va]).cpu().numpy()
            values={alpha:float(rr(baseline[None,:]+alpha*res,y[va],[index[i] for i in va],sup[va]).mean()) for alpha in grid};alpha=max(grid,key=lambda a:values[a]);mrr=values[alpha]
            if mrr>best_mrr+1e-12 or (abs(mrr-best_mrr)<1e-12 and alpha<best_alpha):best_mrr=mrr;best_alpha=alpha;best={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};stall=0
            else:stall+=1
            history.append(dict(tag=tag,epoch=epoch,loss=float(np.mean(losses)),validation_mrr=mrr,alpha=alpha))
            if epoch%4==0:print('R22 TRAIN',tag,'epoch',epoch,'valMRR',round(mrr,6),'alpha',alpha,flush=True)
            if stall>=6:break
        model.load_state_dict(best);return best_alpha,best_mrr
    for arm in ('linear','neural','scrambled'):
        for seed in (22101,22102,22103):
            torch.manual_seed(seed);np.random.seed(seed);scramble=arm=='scrambled';use=decision['r22_include_connectivity']
            px,pv=features(pre['features'],preidx,pre['supported'],use,scramble,seed);ax,av=features(adapt['features'],adidx,adapt['supported'],use,scramble,seed);nx,nv=features(new['features'],newidx,new['supported'],use,scramble,seed)
            obs=px[pretrain][pv[pretrain]];mean=obs.mean(0);std=np.maximum(obs.std(0),.05);px=np.clip((px-mean)/std,-10,10);ax=np.clip((ax-mean)/std,-10,10);nx=np.clip((nx-mean)/std,-10,10)
            model=Ranker(px.shape[-1],'linear' if arm=='linear' else 'neural').to(device)
            _,pm=fit(model,px,pv,pt,preidx,pre['supported'],pretrain,preval,24,.001,arm+str(seed)+'_pretrain')
            alpha,am=fit(model,ax,av,at,adidx,adapt['supported'],adtrain,adval,24,.0002,arm+str(seed)+'_adapt')
            model.eval();output=[]
            with torch.inference_mode():
                for j in range(0,len(nx),128):output.append(model(torch.tensor(nx[j:j+128],device=device)).cpu().numpy())
            residual=np.concatenate(output);key=arm+'_'+str(seed);scores[key]=baseline[None,:]+alpha*residual
            checkpoint=dict(state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},kind='linear' if arm=='linear' else 'neural',mean=torch.tensor(mean),std=torch.tensor(std),alpha=alpha,seed=seed,r21_decision_sha256=sha(work/'r21_decision.json'),connectivity=bool(use))
            torch.save(checkpoint,out/(key+'.pt'))
            restored=torch.load(out/(key+'.pt'),map_location='cpu',weights_only=True);verify=Ranker(nx.shape[-1],restored['kind']).to(device);verify.load_state_dict(restored['state_dict']);verify.eval();reloaded=[]
            with torch.inference_mode():
                for j in range(0,len(nx),128):reloaded.append(verify(torch.tensor(nx[j:j+128],device=device)).cpu().numpy())
            reloaded=np.concatenate(reloaded);np.testing.assert_array_equal(reloaded,residual);del verify
            reload_checks.append(dict(model=key,queries=len(nx),exact=True))
            cal.append(dict(arm=arm,seed=seed,alpha=alpha,pretraining_validation_mrr=pm,community_validation_mrr=am,checkpoint_sha256=sha(out/(key+'.pt'))));print('R22 MODEL COMPLETE',key,'seconds',round(time.monotonic()-start,1),flush=True)
            del model;torch.cuda.empty_cache()
    scores['base']=np.tile(baseline,(len(newidx),1))
    for arm in ('linear','neural','scrambled'):scores[arm+'_ensemble']=np.mean([scores[arm+'_'+str(seed)] for seed in (22101,22102,22103)],0)
    save(out/'calibration.json',cal);save(out/'training_history.json',history);np.savez_compressed(out/'scores_frozen.npz',**scores)
    ranked={name:[[q['smiles'][j] for j in order(sc,new['supported'][i],len(q['smiles']),q['protected'])] for i,(q,sc) in enumerate(zip(newidx,value))] for name,value in scores.items()};save(out/'predictions_frozen.json',ranked)
    freeze=dict(utc=datetime.now(timezone.utc).isoformat(),test_labels_read=False,calibration_sha256=sha(out/'calibration.json'),predictions_sha256=sha(out/'predictions_frozen.json'),scores_sha256=sha(out/'scores_frozen.npz'),checkpoint_hashes={p.name:sha(p) for p in out.glob('*.pt')},decision_sha256=sha(work/'r21_decision.json'));save(out/'freeze.json',freeze)
    # New held-out labels are opened only after the complete freeze above.
    keys=read(work/'new_features/candidate_keys.json');lookup={q['molecule_id']:i for i,q in enumerate(newidx)};reports={};allrows={};metric_checks=0;slices={};persisted=read(out/'predictions_frozen.json')
    for split in ('r22_strict_test','r22_identity_test'):
        labels=read(payload/(split+'_labels.json'));ids=[lookup[r['molecule_id']] for r in labels];targets=target([newidx[i] for i in ids],labels,keys);metrics={};vals={}
        for name,value in scores.items():
            v=rr(value[ids],targets,[newidx[i] for i in ids],new['supported'][ids]);vals[name]=v;metrics[name]=dict(n=len(ids),mrr25=float(v.mean()),top1=int((v==1).sum()),recall25=int((v>0).sum()))
            for j,(idx,label) in enumerate(zip(ids,labels)):
                predkeys=[keys[s] for s in persisted[name][idx]];truth=label['key'];independent=1/(predkeys.index(truth)+1) if truth in predkeys else 0.
                assert independent==v[j];metric_checks+=1
        memberships={}
        for j,label in enumerate(labels):
            rare=bool(set(re.findall(r'[A-Z][a-z]?',label.get('formula','')))&{'P','B','Si','Se','I'})
            for group in ('source:'+label.get('source','unknown'),'rare_P_B_Si_Se_I' if rare else 'other_elements'):
                memberships.setdefault(group,[]).append(j)
        slices[split]={group:{name:dict(n=len(ix),mrr25=float(v[ix].mean()),top1=int((v[ix]==1).sum()),recall25=int((v[ix]>0).sum())) for name,v in vals.items()} for group,ix in memberships.items()}
        groups,inv=np.unique([r['scaffold'] for r in labels],return_inverse=True);count=np.bincount(inv);draw=np.random.default_rng(22291).integers(0,len(groups),(10000,len(groups)));contrasts={}
        for other in ('base','linear_ensemble','scrambled_ensemble'):
            delta=vals['neural_ensemble']-vals[other];s=np.bincount(inv,weights=delta);d=s[draw].sum(1)/count[draw].sum(1);contrasts[other]=dict(delta=float(delta.mean()),ci975=np.quantile(d,[.0125,.9875]).tolist(),ci95=np.quantile(d,[.025,.975]).tolist(),corrected=int(((vals['neural_ensemble']==1)&(vals[other]!=1)).sum()),damaged=int(((vals['neural_ensemble']!=1)&(vals[other]==1)).sum()))
        reports[split]=dict(metrics=metrics,contrasts=contrasts,scaffolds=len(groups),seed_deltas=[float((vals['neural_'+str(seed)]-vals['base']).mean()) for seed in (22101,22102,22103)]);allrows[split]=dict(ids=[r['molecule_id'] for r in labels],values={k:v.tolist() for k,v in vals.items()})
    primary=reports['r22_identity_test'];passed=all(primary['contrasts'][a]['ci975'][0]>0 for a in ('base','linear_ensemble')) and min(primary['seed_deltas'])>=0 and primary['metrics']['neural_ensemble']['top1']>=primary['metrics']['base']['top1']
    result=dict(status='CONFIRMED_CANDIDATE_REQUIRES_REVIEW' if passed else 'NOT_CONFIRMED',mode=decision['r22_mode'],metrics=reports,seconds=time.monotonic()-start,models=9,training_queries=4096,calibration_queries=128,test_freeze_sha256=sha(out/'freeze.json'),submission=False,peak_gpu_gib=torch.cuda.max_memory_allocated()/1024**3)
    result['primary_panel']='r22_identity_test';result['strict_panel_is_subset_not_independent']=True;result['synthetic_check_only']=SYNTHETIC_CHECK
    assert sha(out/'predictions_frozen.json')==freeze['predictions_sha256'] and sha(out/'scores_frozen.npz')==freeze['scores_sha256']
    assert all(sha(out/name)==digest for name,digest in freeze['checkpoint_hashes'].items())
    save(out/'audit.json',dict(status='PASS',checkpoint_reload=reload_checks,independent_metric_checks=metric_checks,freeze_files_unchanged=True,script_sha256=sha(Path(__file__))))
    result['diagnostic_slices']=slices;result['audit_sha256']=sha(out/'audit.json')
    if SYNTHETIC_CHECK:result['status']='SYNTHETIC_CHECK_ONLY'
    save(out/'evaluation.json',result);save(out/'per_query.json',allrows);print('R22 COMPLETE',json.dumps(result),flush=True)
if __name__=='__main__':main()
