"""One bounded paired control run, with discarded preflight and fixed endpoint."""
import sys,os,time,gc,traceback,subprocess,msvcrt
from pathlib import Path
HERE=Path(__file__).resolve().parent;R63=HERE.parent/'r63_matched_rivals_pilot'
sys.path.insert(0,str(R63))
import common as c
import gpu as old
import numpy as np,torch
from transfer_run import external_batch
ARMS=('legacy8','mass8');R37=HERE.parent/'r37_strong_base_transfer'
os.environ['CUDA_CACHE_PATH']=str(HERE/'cache/cuda')

def state(stage,**kw):c.save(HERE/'state.json',dict(experiment='R63-D',utc=c.utc(),stage=stage,**kw))
def verify():
    prep=c.read(HERE/'PREPARED.json');assert prep['status']=='PASS_MATCHED_INPUT_AUDIT'
    for n,h in prep['source_pins'].items():assert c.sha(c.ROOT/n)==h,n
    for n,h in prep['input_pins'].items():assert c.sha(HERE/'inputs'/n)==h,n
    for n,h in prep['r63_input_pins'].items():assert c.sha(R63/'inputs'/n)==h,n
    return prep
def load():
    cfg=c.read(HERE/'config.json');oldcfg,data,contract,nets=old.load()
    for k in ('model','optimizer','seed','ranking_weight','ranking_temperature'):assert cfg[k]==oldcfg[k],k
    return cfg,data,contract,dict(zip(ARMS,nets.values()))
def inputs():
    return (np.load(R63/'inputs/train_pairs.npy'),np.load(R63/'inputs/train_bounds.npy'),
            {a:np.load(HERE/f'inputs/{a}_candidates.npy') for a in ARMS},
            {a:np.load(HERE/f'inputs/{a}_positive.npy') for a in ARMS})

def preflight():
    assert not(HERE/'PREFLIGHT.json').exists();began=time.monotonic();verify()
    cfg,data,contract,nets=load();pairs,bounds,candidates,pos=inputs()
    pp=np.load(R63/'inputs/internal_pairs.npy')[:8];positions=np.load(R63/'inputs/internal_positions.npy')[:8]
    expected=np.load(c.R34/'evaluation/internal/epoch08_pretrained_logits.npy',mmap_mode='r')[positions]
    errors={a:float(np.max(abs(old.predict(n,data,contract,pp)-expected))) for a,n in nets.items()}
    assert max(errors.values())<2e-4,errors
    lo,hi=map(int,bounds[:2]);b=old.batch(data,pairs[lo:hi],fit=True);loss_errors={};gradient={}
    for a,net in nets.items():
        t=old.target(contract,data,pairs[lo:hi],candidates[a][lo:hi],pos[a][lo:hi])
        net.eval();out=net(b,decode_masked=False);loss,_=old.loss_terms(out,t,contract,cfg)
        # Independent replay of R34's archived objective after undoing candidate permutation.
        v=t.copy();order=torch.stack([torch.cat([p[None],torch.arange(9,device='cuda')[torch.arange(9,device='cuda')!=p]]) for p in t['positive']])
        rows=torch.arange(hi-lo,device='cuda')[:,None]
        v['candidates']=t['candidates'][rows,order];v['candidate_valid']=t['candidate_valid'][rows,order]
        v['has_rival']=v['candidate_valid'][:,1:].any(1)
        legacy,_=old.old.loss_terms(out,v,contract,cfg);loss_errors[a]=float(abs(loss.detach()-legacy.detach()))
        assert loss_errors[a]<1e-5
        del loss,legacy,out,v,t
        gradient[a]=old.grad_audit(net,b,old.target(contract,data,pairs[lo:hi],candidates[a][lo:hi],pos[a][lo:hi]),contract,cfg)
    costs=np.array([((data.lengths[pairs[lo:hi]]+127)//128).sum() for lo,hi in zip(bounds[:-1],bounds[1:])]);times=[]
    for bi in (0,int(costs.argmax())):
        lo,hi=map(int,bounds[bi:bi+2]);b=old.batch(data,pairs[lo:hi],fit=True);start=time.monotonic()
        for a,net in nets.items():
            net.train();opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],**cfg['optimizer']);opt.zero_grad(set_to_none=True)
            t=old.target(contract,data,pairs[lo:hi],candidates[a][lo:hi],pos[a][lo:hi]);out=net(b,decode_masked=False)
            loss,terms=old.loss_terms(out,t,contract,cfg);assert torch.isfinite(loss);loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in net.parameters() if p.requires_grad],1,error_if_nonfinite=True);opt.step()
            del t,out,loss,terms,opt
        torch.cuda.synchronize();times.append(time.monotonic()-start)
    peak=torch.cuda.max_memory_reserved()/1024**3;assert peak<=6
    result=dict(status='PASS_DISCARDED_TECHNICAL_UPDATES',utc=c.utc(),seconds=time.monotonic()-began,initial_replay_errors=errors,
        old_objective_permutation_replay_errors=loss_errors,gradients=gradient,peak_gpu_gib=peak,worst_batch_blocks=int(costs.max()),
        paired_step_seconds=times,files={p.name:c.sha(p) for p in (Path(__file__),HERE/'evaluate_run.py',HERE/'PREPARED.json',HERE/'config.json',HERE/'PROTOCOL.txt')})
    c.save(HERE/'PREFLIGHT.json',result);state('PREFLIGHT_PASSED',active_process=False);print(result,flush=True)

def predict_panels(nets,data,contract,step):
    out=HERE/'predictions';out.mkdir(exist_ok=True);files=[]
    for panel in ('internal','fit_check','swap'):
        pairs=np.load(R63/f'inputs/{panel}_pairs.npy')
        for a,n in nets.items():
            p=out/f'{step:04d}_{a}_{panel}.npy';assert not p.exists();np.save(p,old.predict(n,data,contract,pairs));files.append(p)
    return files

@torch.no_grad()
def transfer(nets,data,contract):
    files=[];out=HERE/'predictions';pairs=np.load(c.R34/'inputs/development_pairs.npy')
    with np.load(R37/'inputs/spectra.npz') as z:x={k:z[k] for k in z.files}
    for a,net in nets.items():
        state('FROZEN_TRANSFER_INFERENCE',active_process=True,pid=os.getpid(),arm=a)
        net.eval();path=out/f'{a}_outer.npy';np.save(path,old.predict(net,data,contract,pairs));files.append(path)
        spectral=np.empty((len(x['query']),4096),np.float32)
        for lo in range(0,len(spectral),16):
            rows=np.arange(lo,min(lo+16,len(spectral)));_,z,_=contract.outputs(net(external_batch(x,rows),decode_masked=False));spectral[rows]=z.cpu().numpy()
        sums=np.zeros((512,4096),float);np.add.at(sums,x['query'],spectral.astype(float));counts=np.bincount(x['query'],minlength=512)
        assert (counts>0).all()
        for tag,value in [('external_spectral',spectral),('external_query',(sums/counts[:,None]).astype(np.float32))]:
            assert np.isfinite(value).all();path=out/f'{a}_{tag}.npy';np.save(path,value);files.append(path)
    return files

def train():
    lock=(HERE/'training.lock').open('a+b');lock.seek(0)
    if not lock.read(1):lock.write(b'0');lock.flush()
    lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    assert not(HERE/'STARTED.json').exists(),'Do not restart completed/interrupted work'
    for n,h in c.read(HERE/'RUN_FREEZE.json')['files'].items():assert c.sha(c.ROOT/n)==h,n
    assert c.read(HERE/'PREFLIGHT.json')['status']=='PASS_DISCARDED_TECHNICAL_UPDATES';verify()
    cfg,data,contract,nets=load();pairs,bounds,candidates,pos=inputs();began=time.monotonic()
    c.save(HERE/'STARTED.json',dict(utc=c.utc(),pid=os.getpid(),run_freeze_sha256=c.sha(HERE/'RUN_FREEZE.json')))
    opts={a:torch.optim.AdamW([p for p in n.parameters() if p.requires_grad],**cfg['optimizer']) for a,n in nets.items()}
    state('TRAINING',active_process=True,pid=os.getpid(),step=0,total_steps=2400)
    outputs=[];presentations=0
    with (HERE/'training.jsonl').open('x',encoding='utf-8') as log:
        for step,(lo,hi) in enumerate(zip(bounds[:-1],bounds[1:]),1):
            assert time.monotonic()-began<5400,'90min cap: preserve and inspect'
            b=old.batch(data,pairs[lo:hi],fit=True);record=dict(step=step)
            for a,net in nets.items():
                torch.manual_seed(cfg['seed']+step);torch.cuda.manual_seed_all(cfg['seed']+step);net.train();opt=opts[a];opt.zero_grad(set_to_none=True)
                t=old.target(contract,data,pairs[lo:hi],candidates[a][lo:hi],pos[a][lo:hi]);out=net(b,decode_masked=False);loss,terms=old.loss_terms(out,t,contract,cfg)
                assert torch.isfinite(loss);loss.backward();norm=torch.nn.utils.clip_grad_norm_([p for p in net.parameters() if p.requires_grad],1,error_if_nonfinite=True);opt.step()
                record[a]={k:float(v.detach()) for k,v in terms.items()};record[a].update(total=float(loss.detach()),gradient_norm=float(norm.detach()))
                del t,out,loss,terms
            presentations+=int((hi-lo)*2);record.update(elapsed_seconds=time.monotonic()-began,views_per_arm=presentations);log.write(c.json.dumps(record)+'\n')
            if step%50==0:
                log.flush();c.disk();state('TRAINING',active_process=True,pid=os.getpid(),step=step,total_steps=2400,elapsed_seconds=record['elapsed_seconds'],views_per_arm=presentations)
                print(c.json.dumps(dict(step=step,seconds=record['elapsed_seconds'])),flush=True)
            if step in (1200,2400):outputs+=predict_panels(nets,data,contract,step)
    assert step==2400 and presentations==2*len(pairs)
    models=HERE/'models';models.mkdir(exist_ok=True)
    for a,n in nets.items():
        path=models/f'{a}_step2400.pt';torch.save(dict(model=n.state_dict(),arm=a,step=2400,run_freeze_sha256=c.sha(HERE/'RUN_FREEZE.json')),path);outputs.append(path)
    c.save(HERE/'TRAINING_ENDPOINT.json',dict(utc=c.utc(),seconds=time.monotonic()-began,steps=step,views_per_arm=presentations,checkpoint_files={str(p.relative_to(HERE)):c.sha(p) for p in outputs if p.suffix=='.pt'}))
    outputs+=transfer(nets,data,contract)
    c.save(HERE/'PREDICTION_FREEZE.json',dict(status='FROZEN_ENDPOINT_AND_TRANSFER',utc=c.utc(),seconds=time.monotonic()-began,files={str(p.relative_to(HERE)):c.sha(p) for p in outputs},peak_gpu_gib=torch.cuda.max_memory_reserved()/1024**3,no_label_join=True))
    del nets,opts,contract,data,b,net,n,opt;gc.collect();torch.cuda.empty_cache()
    state('CPU_EVALUATION',active_process=True,pid=os.getpid())
    subprocess.run([str(c.CPU),'-X','utf8','-I','-B',str(HERE/'evaluate_run.py')],cwd=c.ROOT,check=True,timeout=900)
    state('COMPLETE_AUDITED_CONTINUATION_CONTROL',active_process=False,pid=os.getpid(),results='RESULTS.json')

if __name__=='__main__':
    try:
        if sys.argv[1]=='preflight':preflight()
        elif sys.argv[1]=='train':train()
        else:raise ValueError('preflight or train required')
    except Exception as exc:
        state('FAILED_INSPECT_NO_AUTORETRY',active_process=False,pid=os.getpid(),error=repr(exc),traceback=traceback.format_exc());raise
