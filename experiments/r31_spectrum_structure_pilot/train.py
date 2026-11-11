"""Bounded local pilot, train and checkpoint selection use fit/validation only."""
import sys,os,copy,random,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from utils import *
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import torch
from torch.nn import functional as F
from model import Compatibility
SEEDS=[31011,31012,31013];KINDS=['linear','descriptors','graph','graph_aug']
EPOCHS=16;STEPS=192;BATCH=16

def setup():
    torch.set_num_threads(1);torch.set_num_interop_threads(1);assert torch.cuda.is_available()
    torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(6*1024**3/torch.cuda.get_device_properties(0).total_memory)
def seed_all(s):random.seed(s);np.random.seed(s);torch.manual_seed(s);torch.cuda.manual_seed_all(s)

class Data:
    def __init__(self):
        self.manifest=read(HERE/'prepared_manifest.json')
        for name,digest in self.manifest['files'].items():assert sha(HERE/'inputs'/name)==digest,name
        self.parts={role:dict(np.load(HERE/f'inputs/{role}.npz')) for role in ['fit','validation']}
        self.aug=read(HERE/'augmentation.json');self.offsets=np.load(HERE/'inputs/spectrum_offsets.npy')
        self.arrays={}
        for name in ['spectra','histograms','numbers','atoms','bonds','atom_mask','descriptors']:
            self.arrays[name]=torch.tensor(np.load(HERE/f'inputs/{name}.npy'),device='cuda')
        self.arrays['fingerprints']=torch.tensor(np.unpackbits(np.load(HERE/'inputs/fingerprints.npy'),axis=1),device='cuda',dtype=torch.uint8)
        self.hard=np.flatnonzero(self.parts['fit']['hard']);self.warm=np.flatnonzero(~self.parts['fit']['hard'])
    def batch(self,role,indices,augment=False):
        part=self.parts[role];q=part['query'][indices];cs=part['candidates'][indices];valid=cs>=0
        starts=self.offsets[q];lengths=self.offsets[q+1]-starts;positions=np.arange(int(lengths.max()))[None,:]
        mask=positions<lengths[:,None];ix=np.where(mask,starts[:,None]+positions,0)
        b={'spectra':self.arrays['spectra'][torch.tensor(ix,device='cuda')].clone(),'peak_mask':torch.tensor(mask,device='cuda'),
           'hist':self.arrays['histograms'][torch.tensor(q,device='cuda')],'valid':torch.tensor(valid,device='cuda')}
        c=torch.tensor(np.maximum(cs,0),device='cuda')
        for name in ['numbers','atoms','bonds','atom_mask','descriptors','fingerprints']:b[name]=self.arrays[name][c]
        b['fingerprints']=b['fingerprints'].float();b['atom_mask']=b['atom_mask']&b['valid'][:,:,None]
        if 'gold' in part:
            b['gold']=torch.tensor(part['gold'][indices],device='cuda');b['target_fp']=self.arrays['fingerprints'][torch.tensor(part['molecule'][indices],device='cuda')].float()
        if augment:
            x=b['spectra'];x[:,:,0]*=1+torch.randn_like(x[:,:,0])*self.aug['ppm_sigma']*1e-6
            drop=(x[:,:,1]<.1)&(torch.rand_like(x[:,:,1])<self.aug['weak_peak_drop'])
            b['peak_mask']&=~drop;x[:,:,1]*=torch.exp(torch.randn_like(x[:,:,1])*self.aug['log_intensity_sigma'])
            for e in [20,40,60]:
                sel=(x[:,:,2]==e)&b['peak_mask'];maximum=x[:,:,1].masked_fill(~sel,0).amax(1).clamp_min(1e-12)
                x[:,:,1]=torch.where(sel,x[:,:,1]/maximum[:,None],x[:,:,1])
        return b

def loss_for(model,b):
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=torch.cuda.is_bf16_supported()):
        scores,fp=model(b)
        loss=F.cross_entropy(scores.float(),b['gold'])+.1*F.binary_cross_entropy_with_logits(fp.float(),b['target_fp'],pos_weight=torch.tensor(5.,device='cuda'))
    return loss

@torch.inference_mode()
def validate(model,data):
    model.eval();loss=0.;rr=[];top=[]
    for start in range(0,len(data.parts['validation']['query']),BATCH):
        ix=np.arange(start,min(start+BATCH,len(data.parts['validation']['query'])));b=data.batch('validation',ix)
        scores,_=model(b)
        loss+=float(F.cross_entropy(scores.float(),b['gold'],reduction='sum').cpu())
        s=scores.float().cpu().numpy();g=b['gold'].cpu().numpy();v=b['valid'].cpu().numpy()
        for row,truth,valid in zip(s,g,v):
            others=[row[j] for j in range(len(row)) if valid[j] and j!=truth]
            better=sum(z>row[truth]+1e-7 for z in others);ties=sum(abs(z-row[truth])<=1e-7 for z in others)
            rr.append(float(np.mean([1/(better+j+1) for j in range(ties+1)])));top.append(1/(ties+1) if better==0 else 0.)
    return dict(ce=loss/len(rr),mrr=float(np.mean(rr)),top1_expected=float(sum(top)),n=len(rr))

def step(model,opt,scaler,b):
    opt.zero_grad(set_to_none=True);loss=loss_for(model,b);scaler.scale(loss).backward();scaler.unscale_(opt)
    grad=torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True);scaler.step(opt);scaler.update()
    return float(loss.detach().cpu()),float(grad)

def preflight(data):
    seed_all(31001);report={};b=data.batch('fit',data.hard[:4])
    for kind in ['linear','descriptors','graph']:
        print('PREFLIGHT',kind,flush=True)
        model=Compatibility(kind).cuda().eval();cpu=copy.deepcopy(model).cpu()
        gpu=model(b)[0].detach().float().cpu();cpu_b={k:v.cpu() for k,v in b.items()}
        torch.testing.assert_close(gpu,cpu(cpu_b)[0].detach(),atol=5e-5,rtol=1e-4)
        perm=torch.arange(8,-1,-1,device='cuda');other={k:(v[:,perm] if k in ['numbers','atoms','bonds','atom_mask','descriptors','fingerprints','valid'] else v) for k,v in b.items()}
        torch.testing.assert_close(model(other)[0][:,perm],model(b)[0],atol=2e-5,rtol=1e-4)
        sp=torch.arange(b['spectra'].shape[1]-1,-1,-1,device='cuda');other=dict(b,spectra=b['spectra'][:,sp],peak_mask=b['peak_mask'][:,sp])
        torch.testing.assert_close(model(other)[0],model(b)[0],atol=2e-5,rtol=1e-4)
        if kind=='graph':
            atomperm=torch.arange(59,-1,-1,device='cuda');other=dict(b)
            for k in ['numbers','atoms','atom_mask']:other[k]=b[k][:,:,atomperm]
            other['bonds']=b['bonds'][:,:,atomperm][:,:,:,atomperm]
            torch.testing.assert_close(model(other)[0],model(b)[0],atol=2e-5,rtol=1e-4)
        state=copy.deepcopy(model.state_dict());reloaded=Compatibility(kind).cuda();reloaded.load_state_dict(state);reloaded.eval()
        torch.testing.assert_close(model(b)[0],reloaded(b)[0],rtol=0,atol=0)
        model.train();opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4);scaler=torch.amp.GradScaler('cuda',enabled=False)
        fixed=data.batch('fit',data.hard[:16]);before=float(loss_for(model,fixed).detach().cpu())
        for _ in range(100):loss,grad=step(model,opt,scaler,fixed)
        assert loss<before*.95,(kind,'no learning',before,loss);assert grad>0
        torch.cuda.synchronize();begin=time.monotonic()
        for _ in range(20):step(model,opt,scaler,data.batch('fit',data.hard[:BATCH],kind=='graph'))
        torch.cuda.synchronize();elapsed=(time.monotonic()-begin)/20
        if kind=='graph':
            q=data.parts['fit']['query'];lengths=np.diff(data.offsets)[q];worst=np.argsort(lengths)[-BATCH:]
            worst_batch=data.batch('fit',worst,True);step(model,opt,scaler,worst_batch);torch.cuda.synchronize()
            assert int(worst_batch['peak_mask'].sum())>0
        report[kind]=dict(seconds_per_step=elapsed,loss_before=before,loss_after=loss,parameters=sum(p.numel() for p in model.parameters()))
        del model,opt,scaler,cpu,reloaded;torch.cuda.empty_cache()
    estimate=sum(report[k]['seconds_per_step'] for k in ['linear','descriptors','graph','graph'])*3*EPOCHS*STEPS/60
    result=dict(status='PASS_GPU_PREFLIGHT',utc=utc(),arms=report,estimated_train_minutes=estimate,peak_gpu_gib=torch.cuda.max_memory_allocated()/1024**3,
        checks=['CPU_GPU','candidate_order','peak_order','atom_order','checkpoint_reload','real_batch_loss_decrease','finite_gradients'],
        code={n:sha(HERE/n) for n in ['train.py','model.py','utils.py']},prepared_manifest_sha256=sha(HERE/'prepared_manifest.json'),evaluation_labels_read=False)
    save(HERE/'checks/preflight.json',result);print(json.dumps(result,indent=2),flush=True)

def train_all(data):
    pre=read(HERE/'checks/preflight.json');assert pre['status']=='PASS_GPU_PREFLIGHT'
    for n,digest in pre['code'].items():assert sha(HERE/n)==digest
    assert pre['prepared_manifest_sha256']==sha(HERE/'prepared_manifest.json')
    assert read(HERE/'checks/input_audit.json')['status']=='PASS_INPUT_AUDIT'
    with (HERE/'TRAIN.lock').open('x',encoding='utf-8') as f:json.dump(dict(pid=os.getpid(),utc=utc()),f)
    begin=time.monotonic();completed=[];state=dict(status='TRAINING',pid=os.getpid(),started_utc=utc(),completed_models=completed,evaluation_labels_read=False)
    frozen=dict(utc=utc(),code={n:sha(HERE/n) for n in ['train.py','model.py','utils.py','PROTOCOL.txt','DESIGN.txt']},
        prepared_manifest_sha256=sha(HERE/'prepared_manifest.json'),augmentation_sha256=sha(HERE/'augmentation.json'),epochs=EPOCHS,steps=STEPS,batch=BATCH,seeds=SEEDS,kinds=KINDS)
    save(HERE/'training_freeze.json',frozen);(HERE/'models').mkdir(exist_ok=True)
    for seed in SEEDS:
        for kind in KINDS:
            seed_all(seed);rng=np.random.default_rng(seed);model=Compatibility('graph' if kind=='graph_aug' else kind).cuda()
            opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4);scaler=torch.amp.GradScaler('cuda',enabled=False);best=float('inf');bad=0;history=[]
            for epoch in range(1,EPOCHS+1):
                model.train();losses=[];t=time.monotonic()
                for s in range(STEPS):
                    if epoch<=2:indices=rng.choice(len(data.parts['fit']['query']),BATCH)
                    else:indices=np.r_[rng.choice(data.hard,BATCH//2),rng.choice(data.warm,BATCH-BATCH//2)]
                    loss,grad=step(model,opt,scaler,data.batch('fit',indices,kind=='graph_aug'));losses.append(loss)
                    assert time.monotonic()-begin<4*3600,'Four-hour pilot budget exceeded'
                val=validate(model,data);history.append(dict(epoch=epoch,seconds=time.monotonic()-t,train_loss=float(np.mean(losses)),**val))
                if val['ce']<best:
                    best=val['ce'];bad=0;dest=HERE/f'models/{kind}_{seed}.pt';temp=dest.with_suffix('.tmp')
                    torch.save(dict(state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},kind=kind,seed=seed,epoch=epoch,validation=val,
                                    training_manifest_sha256=frozen['prepared_manifest_sha256']),temp);os.replace(temp,dest)
                else:bad+=1
                save(HERE/f'results/history_{kind}_{seed}.json',history)
                state.update(kind=kind,seed=seed,epoch=epoch,updated_utc=utc(),seconds=time.monotonic()-begin,peak_gpu_gib=torch.cuda.max_memory_allocated()/1024**3)
                save(HERE/'state.json',state);print(json.dumps(dict(kind=kind,seed=seed,**history[-1])),flush=True)
                if epoch>=8 and bad>=5:break
            ck=torch.load(dest,map_location='cpu',weights_only=True);completed.append(dict(kind=kind,seed=seed,path=str(dest.relative_to(HERE)),sha256=sha(dest),best_epoch=ck['epoch'],validation=ck['validation']))
            save(HERE/'state.json',state);del model,opt,scaler;torch.cuda.empty_cache()
    for n,digest in frozen['code'].items():assert sha(HERE/n)==digest
    result=dict(status='TRAINING_COMPLETE_PENDING_EVALUATION',utc=utc(),seconds=time.monotonic()-begin,models=completed,
        peak_gpu_gib=torch.cuda.max_memory_allocated()/1024**3,evaluation_labels_read=False,confirmation_reserved_read=False,submission=False)
    save(HERE/'training_result.json',result);state.update(status=result['status'],active_process=False,updated_utc=utc());save(HERE/'state.json',state)
    print(json.dumps({k:v for k,v in result.items() if k!='models'},indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--preflight',action='store_true');args=p.parse_args();setup();data=Data()
    if args.preflight:preflight(data)
    else:train_all(data)
