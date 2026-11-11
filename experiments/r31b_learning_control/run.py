"""FP32 and reciprocal-real-pair controls. No R31 evaluation outcomes."""
import sys,os,json,time,traceback
from pathlib import Path
OUT=Path(__file__).resolve().parent;R31=OUT.parent/'r31_spectrum_structure_pilot'
sys.path.insert(0,str(R31))
from utils import read,save,sha,h,utc,np
from train import setup,Data,seed_all,validate,EPOCHS,STEPS,BATCH,SEEDS
from model import Compatibility
from evaluate import metrics
import torch
from torch.nn import functional as F

def pair_data(data):
    p=data.parts['fit'];lookup={int(m):i for i,m in enumerate(p['molecule'])};pairs={True:set(),False:set()}
    for i in range(len(p['query'])):
        hard=bool(p['hard'][i]);mine=int(p['molecule'][i])
        for c in p['candidates'][i]:
            if c<0 or c==mine or int(c) not in lookup:continue
            j=lookup[int(c)]
            if bool(p['hard'][j])!=hard:continue
            pairs[hard].add(tuple(sorted([i,j])))
    records=[];part={k:[] for k in ['query','candidates','gold','molecule','hard']};groups={}
    for hard in [True,False]:
        ids=[]
        for a,b in sorted(pairs[hard],key=lambda ab:h('pair:'+str(ab))):
            ids.append(len(records));records.append(dict(a=a,b=b,hard=hard))
            candidates=[int(p['molecule'][a]),int(p['molecule'][b])]+[-1]*7
            for row,gold in [(a,0),(b,1)]:
                part['query'].append(p['query'][row]);part['candidates'].append(candidates);part['gold'].append(gold);part['molecule'].append(p['molecule'][row]);part['hard'].append(hard)
        groups[hard]=np.array(ids)
    assert len(groups[True])>=100 and len(groups[False])>=100
    data.parts['paired']={k:np.array(v,dtype=bool if k=='hard' else np.int64) for k,v in part.items()}
    save(OUT/'pairs.json',records)
    return groups

def step(model,opt,b):
    opt.zero_grad(set_to_none=True);s,fp=model(b)
    loss=F.cross_entropy(s,b['gold'])+.1*F.binary_cross_entropy_with_logits(fp,b['target_fp'],pos_weight=torch.tensor(5.,device='cuda'))
    loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True);opt.step()
    return float(loss.detach().cpu())

@torch.inference_mode()
def learning(model,data):
    model.eval();records={};hard=sorted(data.hard.tolist(),key=lambda i:h('fit_audit:'+str(data.parts['fit']['query'][i])))[:256]
    for role,indices in [('fit',np.array(hard)),('validation',np.arange(len(data.parts['validation']['query'])))]:
        rr=[];top=[];ce=0.
        for lo in range(0,len(indices),BATCH):
            ix=indices[lo:lo+BATCH];b=data.batch(role,ix);s=model(b)[0];ce+=float(F.cross_entropy(s,b['gold'],reduction='sum'))
            for x,g,v in zip(s.cpu().numpy(),b['gold'].cpu().numpy(),b['valid'].cpu().numpy()):
                r,t,_,_=metrics(x,int(g),v);rr.append(r);top.append(t)
        records[role]=dict(n=len(indices),ce=ce/len(indices),mrr=float(np.mean(rr)),top1_expected=float(sum(top)))
    return records

def main():
    setup();data=Data();groups=pair_data(data)
    with (OUT/'RUN.lock').open('x',encoding='utf-8') as f:json.dump(dict(pid=os.getpid(),utc=utc()),f)
    frozen=dict(utc=utc(),code={str(p):sha(p) for p in [Path(__file__),OUT/'PROTOCOL.txt',R31/'model.py',R31/'train.py',R31/'utils.py']},
        data_sha256=sha(R31/'prepared_manifest.json'),pairs_sha256=sha(OUT/'pairs.json'),hard_pairs=len(groups[True]),general_pairs=len(groups[False]),evaluation_read=False)
    save(OUT/'freeze.json',frozen);start=time.monotonic();completed=[];state=dict(status='TRAINING',pid=os.getpid(),started_utc=utc(),active_process=True,completed_models=completed)
    save(OUT/'state.json',state);(OUT/'models').mkdir(exist_ok=True)
    try:
        for seed in SEEDS:
            for arm in ['fp32_original','fp32_pairs']:
                seed_all(seed);rng=np.random.default_rng(seed);model=Compatibility('graph').cuda();opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
                initial=learning(model,data);best=float('inf');bad=0;history=[];dest=OUT/f'models/{arm}_{seed}.pt'
                for epoch in range(1,EPOCHS+1):
                    model.train();losses=[];t=time.monotonic()
                    for _ in range(STEPS):
                        if epoch<=2:b=data.batch('fit',rng.choice(len(data.parts['fit']['query']),BATCH))
                        elif arm=='fp32_original':b=data.batch('fit',np.r_[rng.choice(data.hard,BATCH//2),rng.choice(data.warm,BATCH-BATCH//2)])
                        else:
                            ids=np.r_[rng.choice(groups[True],BATCH//4),rng.choice(groups[False],BATCH//4)]
                            b=data.batch('paired',np.stack([ids*2,ids*2+1],axis=1).ravel())
                        losses.append(step(model,opt,b));assert time.monotonic()-start<7200,'Two-hour budget exceeded'
                    val=validate(model,data);history.append(dict(epoch=epoch,seconds=time.monotonic()-t,train_loss=float(np.mean(losses)),**val))
                    if val['ce']<best:
                        best=val['ce'];bad=0;temp=dest.with_suffix('.tmp')
                        torch.save(dict(state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},arm=arm,seed=seed,epoch=epoch,validation=val),temp);os.replace(temp,dest)
                    else:bad+=1
                    save(OUT/f'history_{arm}_{seed}.json',history);state.update(arm=arm,seed=seed,epoch=epoch,seconds=time.monotonic()-start,updated_utc=utc());save(OUT/'state.json',state)
                    print(json.dumps(dict(arm=arm,seed=seed,**history[-1])),flush=True)
                    if epoch>=8 and bad>=5:break
                ck=torch.load(dest,map_location='cpu',weights_only=True);model.load_state_dict(ck['state_dict']);after=learning(model,data)
                completed.append(dict(arm=arm,seed=seed,best_epoch=ck['epoch'],path=str(dest.relative_to(OUT)),sha256=sha(dest),initial=initial,after=after))
                save(OUT/'state.json',state);del model,opt;torch.cuda.empty_cache()
        for p,digest in frozen['code'].items():assert sha(p)==digest
        result=dict(status='COMPLETE_FIT_VALIDATION_CONTROL',utc=utc(),seconds=time.monotonic()-start,models=completed,
            peak_gpu_gib=torch.cuda.max_memory_allocated()/1024**3,evaluation128_read=False,confirmation_reserved_read=False,submission=False)
        save(OUT/'results.json',result);state.update(status=result['status'],active_process=False,seconds=time.monotonic()-start,updated_utc=utc());save(OUT/'state.json',state)
        print(json.dumps({k:v for k,v in result.items() if k!='models'},indent=2),flush=True)
    except Exception as e:
        state.update(status='ERROR_NO_AUTOMATIC_RETRY',active_process=False,error=repr(e),traceback=traceback.format_exc(),updated_utc=utc());save(OUT/'state.json',state);raise

if __name__=='__main__':main()
