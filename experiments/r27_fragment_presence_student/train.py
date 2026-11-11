"""Nine bounded local GPU training runs; no confirmation outcomes or cloud actions."""
import sys,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import argparse,copy,random
import torch
from torch.nn import functional as F
from model import Presence

SEEDS=[27011,27012,27013];KINDS=['linear','descriptors','full'];EPOCHS=12;STEPS=256;BATCH_MOLECULES=64;IONS_PER_MOLECULE=64
def seed_all(s):random.seed(s);np.random.seed(s);torch.manual_seed(s);torch.cuda.manual_seed_all(s)
def setup():
    assert torch.cuda.is_available(),'GPU required; do not silently train on CPU'
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    torch.cuda.set_per_process_memory_fraction(6*1024**3/torch.cuda.get_device_properties(0).total_memory)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False

class Data:
    def __init__(self):
        self.root=HERE/'inputs';self.structures=read(self.root/'structures.json');self.prepared=read(HERE/'prepared_manifest.json')
        release=read(HERE/'checks/input_audit.json');assert release['status']=='PASS_INPUT_RELEASE'
        assert release['prepared_manifest_sha256']==sha(HERE/'prepared_manifest.json')
        for name,digest in self.prepared['files'].items():assert sha(HERE/name)==digest,name
        for name,digest in self.prepared['code'].items():assert sha(HERE/name)==digest,name
        self.offsets_np=np.load(self.root/'offsets.npy');self.desc_np=np.load(self.root/'descriptors.npy',mmap_mode='r');self.target_np=np.load(self.root/'targets.npy',mmap_mode='r')
        self.mol_packed=np.load(self.root/'molecule_fp.npy');self.ion_packed=np.load(self.root/'ion_fp.npy',mmap_mode='r')
        self.fit_ids=np.array([i for i,s in enumerate(self.structures) if s['role']=='fit'],np.int64)
        self.val_ids=np.array([i for i,s in enumerate(self.structures) if s['role']=='validation'],np.int64)
        assert len(self.fit_ids)==8192 and len(self.val_ids)==1024 and not set(self.fit_ids)&set(self.val_ids)
        assert all(self.structures[i]['fold'] in [2,3,4] for i in np.r_[self.fit_ids,self.val_ids])
        assert not {self.structures[i]['scaffold'] for i in self.fit_ids}&{self.structures[i]['scaffold'] for i in self.val_ids}
        positives=[]
        for i in self.fit_ids:
            y=np.asarray(self.target_np[self.offsets_np[i]:self.offsets_np[i+1]])
            assert np.all(y<=1);positives.append(float(y.mean()))
        self.positive_fraction=float(np.mean(positives));self.pos_weight=float(np.clip((1-self.positive_fraction)/max(self.positive_fraction,1e-8),1,20))
        for i in self.val_ids:assert np.all(self.target_np[self.offsets_np[i]:self.offsets_np[i+1]]<=1)
        self.mfp=torch.as_tensor(np.unpackbits(self.mol_packed,axis=1),device='cuda',dtype=torch.uint8)
        self.ifp=torch.as_tensor(np.unpackbits(self.ion_packed,axis=1),device='cuda',dtype=torch.uint8)
        self.desc=torch.tensor(np.asarray(self.desc_np),device='cuda',dtype=torch.float32)
        self.target=torch.tensor(np.asarray(self.target_np),device='cuda',dtype=torch.uint8)
        self.offsets=torch.as_tensor(self.offsets_np,device='cuda');self.fit=torch.as_tensor(self.fit_ids,device='cuda')
        self.members=torch.repeat_interleave(torch.arange(len(self.structures),device='cuda'),self.offsets[1:]-self.offsets[:-1])
        self.input_dim=1280+self.desc.shape[1]*3+3
        self.sampler=torch.Generator(device='cuda');self.sampler.manual_seed(27001)
        rng=np.random.default_rng(27000);vi=[];ve=[]
        for i in self.val_ids:
            a,b=self.offsets_np[i:i+2];chosen=rng.integers(a,b,64)
            for e in range(3):vi.extend(chosen.tolist());ve.extend([e]*64)
        self.val_ion=np.array(vi,np.int64);self.val_energy=np.array(ve,np.int64)
    def features(self,ion,energy):
        one=F.one_hot(energy,num_classes=3).float();d=(self.desc[ion][:,None,:]*one[:,:,None]).flatten(1)
        return torch.cat((self.mfp[self.members[ion]].float(),self.ifp[ion].float(),d,one),dim=1)
    def draw(self):
        mid=self.fit[torch.randint(len(self.fit),(BATCH_MOLECULES,),device='cuda',generator=self.sampler)]
        starts=self.offsets[mid,None];length=(self.offsets[mid+1]-self.offsets[mid])[:,None]
        ion=(starts+(torch.rand((BATCH_MOLECULES,IONS_PER_MOLECULE),device='cuda',generator=self.sampler)*length).long()).flatten()
        energy=torch.randint(3,ion.shape,device='cuda',generator=self.sampler);return ion,energy,self.target[ion,energy].float()

def average_precision(y,score):
    order=np.argsort(-score,kind='stable');y=y[order];s=score[order];ends=np.r_[np.flatnonzero(s[1:]!=s[:-1]),len(s)-1]
    tp=np.cumsum(y)[ends];previous=np.r_[0,tp[:-1]]
    return float(np.sum((tp-previous)*tp/(ends+1))/max(1,float(tp[-1])))

@torch.inference_mode()
def validate(model,data):
    model.eval();losses=[];targets=[];scores=[];pw=torch.tensor(data.pos_weight,device='cuda')
    for start in range(0,len(data.val_ion),8192):
        ion=torch.tensor(data.val_ion[start:start+8192],device='cuda');energy=torch.tensor(data.val_energy[start:start+8192],device='cuda');y=data.target[ion,energy].float()
        with torch.autocast('cuda',dtype=torch.float16):logits=model(data.features(ion,energy))
        losses.append(float(F.binary_cross_entropy_with_logits(logits.float(),y,pos_weight=pw,reduction='sum').cpu()))
        targets.append(y.cpu().numpy());scores.append(logits.float().cpu().numpy())
    y=np.concatenate(targets);p=np.concatenate(scores)
    return dict(weighted_bce=sum(losses)/len(y),average_precision=average_precision(y,p),positive_fraction=float(y.mean()),observations=len(y))

def one_step(model,opt,scaler,data,pw):
    ion,energy,y=data.draw();opt.zero_grad(set_to_none=True)
    with torch.autocast('cuda',dtype=torch.float16):
        logits=model(data.features(ion,energy));loss=F.binary_cross_entropy_with_logits(logits,y,pos_weight=pw)
    scaler.scale(loss).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
    scaler.step(opt);scaler.update();return loss

def preflight(data):
    seed_all(27001);model=Presence(data.input_dim,'full').cuda();model.eval()
    ion=torch.tensor(data.val_ion[:128],device='cuda');energy=torch.tensor(data.val_energy[:128],device='cuda')
    actual=data.features(ion,energy).cpu().numpy();ix=data.val_ion[:128];ee=data.val_energy[:128];members=np.searchsorted(data.offsets_np,ix,side='right')-1
    one=np.eye(3,dtype=np.float32)[ee];expected=np.concatenate((np.unpackbits(data.mol_packed[members],axis=1),np.unpackbits(data.ion_packed[ix],axis=1),
        (np.asarray(data.desc_np[ix])[:,None,:]*one[:,:,None]).reshape(len(ix),-1),one),axis=1)
    np.testing.assert_array_equal(actual,expected)
    cpu=copy.deepcopy(model).cpu();gpu_out=model(torch.tensor(actual,device='cuda')).detach().cpu().numpy();cpu_out=cpu(torch.tensor(expected)).detach().numpy()
    np.testing.assert_allclose(gpu_out,cpu_out,rtol=2e-4,atol=2e-5)
    # Checkpoint round trip only uses our own tensors and metadata.
    path=HERE/'checks/preflight_model.pt';path.parent.mkdir(exist_ok=True);torch.save(model.state_dict(),path)
    second=Presence(data.input_dim,'full').cuda();second.load_state_dict(torch.load(path,weights_only=True,map_location='cuda'));second.eval()
    np.testing.assert_array_equal(second(torch.tensor(actual,device='cuda')).detach().cpu().numpy(),gpu_out)
    assert average_precision(np.array([0,1,0,1]),np.ones(4))==.5
    # Software learning fixture, unrelated to the scientific panel.
    toy=torch.nn.Linear(2,1).cuda();opt=torch.optim.Adam(toy.parameters(),lr=.05)
    x=torch.tensor([[-2.,-1.],[-1.,-2.],[1.,2.],[2.,1.]],device='cuda');y=torch.tensor([0.,0.,1.,1.],device='cuda')
    for _ in range(120):opt.zero_grad();loss=F.binary_cross_entropy_with_logits(toy(x).squeeze(),y);loss.backward();opt.step()
    assert float(loss.detach().cpu())<.01
    model.train();opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4);scaler=torch.amp.GradScaler('cuda');pw=torch.tensor(data.pos_weight,device='cuda')
    for _ in range(5):one_step(model,opt,scaler,data,pw)
    torch.cuda.synchronize();start=time.monotonic()
    for _ in range(30):loss=one_step(model,opt,scaler,data,pw)
    torch.cuda.synchronize();step=(time.monotonic()-start)/30
    report=dict(status='PASS_GPU_PREFLIGHT',utc=utc(),gpu=torch.cuda.get_device_name(0),torch=torch.__version__,input_dim=data.input_dim,
        positive_fraction_fit=data.positive_fraction,pos_weight=data.pos_weight,step_seconds=step,
        estimated_training_minutes=step*EPOCHS*STEPS*len(SEEDS)*len(KINDS)/60*1.25,
        peak_gpu_gib=torch.cuda.max_memory_allocated()/1024**3,
        checks=['exact CPU/GPU feature assembly','CPU/GPU forward agreement','checkpoint exact reload','tie-aware AP fixture','synthetic optimizer learns','real training gradients finite'],
        training_code_sha256=sha(Path(__file__)),model_sha256=sha(HERE/'model.py'),prepared_manifest_sha256=sha(HERE/'prepared_manifest.json'),confirmation_read=False)
    save(HERE/'checks/preflight.json',report);print(json.dumps(report,indent=2),flush=True)

def train_all(data):
    pre=read(HERE/'checks/preflight.json');assert pre['status']=='PASS_GPU_PREFLIGHT'
    assert pre['training_code_sha256']==sha(Path(__file__)) and pre['model_sha256']==sha(HERE/'model.py')
    assert pre['prepared_manifest_sha256']==sha(HERE/'prepared_manifest.json')
    lock=HERE/'TRAIN.lock'
    with lock.open('x',encoding='utf-8') as f:json.dump(dict(pid=os.getpid(),utc=utc()),f)
    (HERE/'models').mkdir(exist_ok=True);deadline=time.monotonic()+90*60;began=time.monotonic();finished=[]
    frozen=dict(utc=utc(),code={n:sha(HERE/n) for n in ['PROTOCOL.txt','model.py','train.py','common.py']},prepared_manifest_sha256=sha(HERE/'prepared_manifest.json'),
        kinds=KINDS,seeds=SEEDS,epochs=EPOCHS,steps=STEPS,local_only=True,submission=False)
    save(HERE/'training_freeze.json',frozen)
    status=dict(status='TRAINING',utc=utc(),pid=os.getpid(),gpu=torch.cuda.get_device_name(0),cpu_threads=1,completed_models=finished,total_models=9,
        estimated_minutes=pre['estimated_training_minutes'],R21_R22='PAUSED',confirmation_read=False)
    save(HERE/'state.json',status)
    for seed in SEEDS:
        for kind in KINDS:
            if time.monotonic()>=deadline:break
            seed_all(seed);data.sampler.manual_seed(seed);model=Presence(data.input_dim,kind).cuda();opt=torch.optim.AdamW(model.parameters(),lr=1e-3 if kind=='linear' else 3e-4,weight_decay=1e-4)
            scaler=torch.amp.GradScaler('cuda');pw=torch.tensor(data.pos_weight,device='cuda');history=[];best=float('inf');bad=0;best_epoch=0
            dest=HERE/'models'/f'{kind}_{seed}.pt';assert not dest.exists()
            for ep in range(1,EPOCHS+1):
                model.train();losses=[];epstart=time.monotonic();steps=0
                for s in range(STEPS):
                    if time.monotonic()>=deadline:break
                    loss=one_step(model,opt,scaler,data,pw);steps+=1
                    if s%32==0:losses.append(float(loss.detach().cpu()))
                if not steps:break
                val=validate(model,data);entry=dict(epoch=ep,train_loss_sample=float(np.mean(losses)),steps=steps,seconds=time.monotonic()-epstart,**val);history.append(entry)
                if val['weighted_bce']<best:
                    best=val['weighted_bce'];best_epoch=ep;bad=0
                    checkpoint=dict(state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},kind=kind,seed=seed,input_dim=data.input_dim,epoch=ep,
                        pos_weight=data.pos_weight,validation=val,training_data_sha256=frozen['prepared_manifest_sha256'])
                    temp=dest.with_suffix('.tmp');torch.save(checkpoint,temp);os.replace(temp,dest)
                else:bad+=1
                save(HERE/'results'/f'history_{kind}_{seed}.json',history)
                status.update(current_kind=kind,current_seed=seed,current_epoch=ep,updated_utc=utc(),elapsed_seconds=time.monotonic()-began,
                    peak_gpu_gib=torch.cuda.max_memory_allocated()/1024**3);save(HERE/'state.json',status)
                print(json.dumps(dict(kind=kind,seed=seed,epoch=ep,val_loss=round(val['weighted_bce'],5),val_AP=round(val['average_precision'],5),seconds=round(entry['seconds'],1))),flush=True)
                if ep>=6 and bad>=4:break
            assert dest.exists();loaded=torch.load(dest,weights_only=True,map_location='cpu');assert loaded['epoch']==best_epoch
            finished.append(dict(kind=kind,seed=seed,epochs_completed=len(history),best_epoch=best_epoch,validation=loaded['validation'],path=str(dest.relative_to(HERE)),sha256=sha(dest)))
            status['completed_models']=finished;save(HERE/'state.json',status);del model,opt,scaler,loaded;torch.cuda.empty_cache()
    for n,d in frozen['code'].items():assert sha(HERE/n)==d
    report=dict(status='TRAINING_COMPLETE_PENDING_DEVELOPMENT' if len(finished)==9 else 'BUDGET_STOPPED_PARTIAL',utc=utc(),seconds=time.monotonic()-began,
        models=finished,peak_gpu_gib=torch.cuda.max_memory_allocated()/1024**3,confirmation_read=False,neural_training=True,submission=False)
    save(HERE/'training_result.json',report);status.update(status=report['status'],updated_utc=utc(),active_training_process=False);save(HERE/'state.json',status)
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--preflight',action='store_true');args=parser.parse_args();setup();data=Data()
    if args.preflight:preflight(data)
    else:train_all(data)
