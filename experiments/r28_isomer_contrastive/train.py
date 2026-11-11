"""Fine-tune fragment predictors directly on within-formula candidate discrimination."""
import sys,os,importlib.util
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import argparse,random,copy
import torch
from torch.nn import functional as F
spec=importlib.util.spec_from_file_location('r27_model',R27/'model.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);Presence=module.Presence
SEEDS=[27011,27012,27013];KINDS=['linear','descriptors','full'];EPOCHS=8;STEPS=256;BATCH=4;TEMPERATURE=.10

def setup():
    assert torch.cuda.is_available();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(6*1024**3/torch.cuda.get_device_properties(0).total_memory)

def seed_all(s):random.seed(s);np.random.seed(s);torch.manual_seed(s);torch.cuda.manual_seed_all(s)

class Data:
    def __init__(self):
        self.manifest=read(HERE/'prepared_manifest.json');assert self.manifest['status']=='PASS_PREPARED_PAIRS'
        for name,digest in self.manifest['files'].items():assert sha(HERE/name)==digest,name
        for name,digest in self.manifest['code'].items():assert sha(HERE/name)==digest,name
        assert self.manifest['source_manifest_sha256']==sha(R27/'prepared_manifest.json')
        for name,digest in read(R27/'prepared_manifest.json')['files'].items():assert sha(R27/name)==digest,name
        self.tasks=read(HERE/'inputs/tasks.json');self.fit=np.array([i for i,q in enumerate(self.tasks) if q['role']=='fit']);self.val=np.array([i for i,q in enumerate(self.tasks) if q['role']=='validation'])
        assert len(self.fit)==5373 and len(self.val)==670
        self.offsets=np.load(R27/'inputs/offsets.npy');self.qo=np.load(HERE/'inputs/query_offsets.npy');self.po=np.load(HERE/'inputs/pair_offsets.npy')
        self.pm=np.load(HERE/'inputs/pair_molecules.npy');self.peaks=np.load(HERE/'inputs/query_peaks.npy');self.gold=np.load(HERE/'inputs/gold.npy')
        self.ion_ids=torch.tensor(np.load(HERE/'inputs/ion_ids.npy'),device='cuda',dtype=torch.int64)
        self.hits=torch.tensor(np.load(HERE/'inputs/hits.npy'),device='cuda',dtype=torch.uint8)
        self.mfp=torch.tensor(np.unpackbits(np.load(R27/'inputs/molecule_fp.npy'),axis=1),device='cuda',dtype=torch.uint8)
        self.ifp=torch.tensor(np.unpackbits(np.load(R27/'inputs/ion_fp.npy'),axis=1),device='cuda',dtype=torch.uint8)
        self.desc=torch.tensor(np.load(R27/'inputs/descriptors.npy'),device='cuda',dtype=torch.float32)
        self.member=torch.repeat_interleave(torch.arange(len(self.offsets)-1,device='cuda'),torch.tensor(np.diff(self.offsets),device='cuda'))
        self.input_dim=1280+3*self.desc.shape[1]+3
        self.initial={f"{r['kind']}_{r['seed']}":r for r in read(R27/'training_result.json')['models']}

    def load_model(self,kind,seed):
        rec=self.initial[f'{kind}_{seed}'];path=R27/rec['path'];assert sha(path)==rec['sha256']
        ck=torch.load(path,map_location='cpu',weights_only=True);model=Presence(self.input_dim,kind).cuda();model.load_state_dict(ck['state_dict'])
        return model,ck

    def features(self,ions,energy):
        one=F.one_hot(energy,num_classes=3).float();return torch.cat([self.mfp[self.member[ions]].float(),self.ifp[ions].float(),
            (self.desc[ions,None,:]*one[:,:,None]).flatten(1),one],dim=1)

    def batch(self,queries):
        pairs=np.concatenate([np.arange(*self.qo[q:q+2]) for q in queries]);lens=np.diff(self.po)[pairs]
        entries=np.concatenate([np.arange(*self.po[p:p+2]) for p in pairs]);ix=torch.tensor(entries,device='cuda')
        ions=self.ion_ids[ix].repeat_interleave(3);energy=torch.arange(3,device='cuda').repeat(len(entries))
        group=torch.repeat_interleave(torch.arange(len(pairs),device='cuda'),torch.tensor(lens,device='cuda')).repeat_interleave(3)*3+energy
        nq=np.diff(self.qo)[queries];rows=np.repeat(np.arange(len(queries)),nq);cols=np.concatenate([np.arange(n) for n in nq])
        return dict(ions=ions,energy=energy,group=group,hits=self.hits[ix].flatten().float(),groups=len(pairs)*3,
            peaks=torch.tensor(np.maximum(1,self.peaks[queries][rows]),device='cuda'),rows=torch.tensor(rows,device='cuda'),cols=torch.tensor(cols,device='cuda'),
            n=len(queries),gold=torch.tensor(self.gold[queries],device='cuda'),queries=np.array(queries),pairs=pairs)

    def score(self,model,batch,pos_weight,amp=True):
        with torch.autocast('cuda',dtype=torch.float16,enabled=amp):logits=model(self.features(batch['ions'],batch['energy']))
        p=torch.sigmoid(logits.float()-np.log(pos_weight));squared=torch.zeros(batch['groups'],device='cuda').index_add(0,batch['group'],p.square())
        numerator=torch.zeros_like(squared).index_add(0,batch['group'],p*batch['hits'])
        score=(numerator/torch.sqrt(squared.clamp_min(1e-30)*batch['peaks'].flatten())).reshape(-1,3).mean(1)
        output=torch.full((batch['n'],9),-1e4,device='cuda');output[batch['rows'],batch['cols']]=score/TEMPERATURE
        return output

@torch.inference_mode()
def validate(model,data,pw):
    model.eval();loss=0.;ranks=[]
    for start in range(0,len(data.val),BATCH):
        batch=data.batch(data.val[start:start+BATCH]);scores=data.score(model,batch,pw);loss+=float(F.cross_entropy(scores,batch['gold'],reduction='sum').cpu())
        values=scores.cpu().numpy()
        for j,q in enumerate(batch['queries']):
            k=int(data.qo[q+1]-data.qo[q]);truth=int(data.gold[q]);ranks.append(1+int(np.sum(np.delete(values[j,:k],truth)>=values[j,truth]-1e-12)))
    ranks=np.array(ranks);return dict(cross_entropy=loss/len(ranks),mrr=float(np.mean(1/ranks)),top1=int(np.sum(ranks==1)),n=len(ranks))

def step(model,opt,scaler,data,queries,pw):
    batch=data.batch(queries);opt.zero_grad(set_to_none=True);scores=data.score(model,batch,pw);loss=F.cross_entropy(scores,batch['gold'])
    scaler.scale(loss).backward();scaler.unscale_(opt);norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True)
    scaler.step(opt);scaler.update();return loss,float(norm)

def preflight(data):
    seed_all(28001);model,ck=data.load_model('full',27011);model.eval();batch=data.batch(data.fit[:4]);gpu=data.score(model,batch,ck['pos_weight'],amp=False).detach().cpu().numpy()
    # Independent CPU network and per-pair cosine from stored mass masks.
    cpu=copy.deepcopy(model).cpu();ions=batch['ions'];energy=batch['energy'];features=data.features(ions,energy).cpu()
    with torch.inference_mode():p=torch.sigmoid(cpu(features)-np.log(ck['pos_weight'])).numpy()
    groups=batch['group'].cpu().numpy();hit=batch['hits'].cpu().numpy();den=batch['peaks'].cpu().numpy().flatten()
    cos=np.array([np.dot(p[groups==g],hit[groups==g])/np.sqrt(np.square(p[groups==g].astype(float)).sum()*den[g]) for g in range(batch['groups'])]).reshape(-1,3).mean(1)
    expected=np.full(gpu.shape,-1e4);expected[batch['rows'].cpu().numpy(),batch['cols'].cpu().numpy()]=cos/TEMPERATURE
    np.testing.assert_allclose(gpu,expected,rtol=1e-3,atol=5e-5)
    gold=batch['gold'];order=torch.arange(8,-1,-1,device='cuda');scores=torch.tensor(gpu,device='cuda');original=F.cross_entropy(scores,gold);permuted=F.cross_entropy(scores[:,order],8-gold)
    torch.testing.assert_close(original,permuted,rtol=1e-6,atol=1e-6)
    path=HERE/'checks/preflight.pt';path.parent.mkdir(exist_ok=True);torch.save(model.state_dict(),path);reload=Presence(data.input_dim,'full').cuda();reload.load_state_dict(torch.load(path,map_location='cuda',weights_only=True));reload.eval()
    np.testing.assert_array_equal(data.score(reload,batch,ck['pos_weight'],amp=False).detach().cpu().numpy(),gpu)
    model.train();opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4);scaler=torch.amp.GradScaler('cuda');rng=np.random.default_rng(28001)
    for _ in range(5):step(model,opt,scaler,data,rng.choice(data.fit,BATCH),ck['pos_weight'])
    torch.cuda.synchronize();begin=time.monotonic()
    for _ in range(20):loss,grad=step(model,opt,scaler,data,rng.choice(data.fit,BATCH),ck['pos_weight'])
    torch.cuda.synchronize();elapsed=(time.monotonic()-begin)/20;assert grad>0 and float(loss.detach().cpu())>0
    result=dict(status='PASS_GPU_PREFLIGHT',utc=utc(),seconds_per_step=elapsed,naive_training_minutes=elapsed*EPOCHS*STEPS*9/60,
        peak_gpu_gib=torch.cuda.max_memory_allocated()/1024**3,code_sha256=sha(Path(__file__)),data_manifest_sha256=sha(HERE/'prepared_manifest.json'),
        checks=['CPU_GPU_network_and_cosine','candidate_order_invariance','checkpoint_exact_reload','real_contrastive_gradient_finite_nonzero'],confirmation_queries_read=False)
    save(HERE/'checks/preflight.json',result);print(json.dumps(result,indent=2),flush=True)

def train_all(data):
    pre=read(HERE/'checks/preflight.json');assert pre['status']=='PASS_GPU_PREFLIGHT' and pre['code_sha256']==sha(Path(__file__)) and pre['data_manifest_sha256']==sha(HERE/'prepared_manifest.json')
    with (HERE/'TRAIN.lock').open('x',encoding='utf-8') as f:json.dump(dict(pid=os.getpid(),utc=utc()),f)
    started=time.monotonic();deadline=started+60*60;completed=[];(HERE/'models').mkdir(exist_ok=True)
    frozen=dict(utc=utc(),code={n:sha(HERE/n) for n in ['train.py','common.py','PROTOCOL.txt']},model_code_sha256=sha(R27/'model.py'),data_sha256=sha(HERE/'prepared_manifest.json'))
    save(HERE/'training_freeze.json',frozen);state=dict(status='TRAINING',pid=os.getpid(),started_utc=utc(),completed_models=completed,confirmation_queries_read=False)
    for seed in SEEDS:
        for kind in KINDS:
            if time.monotonic()>=deadline:break
            seed_all(seed);rng=np.random.default_rng(seed);model,initial=data.load_model(kind,seed);pw=initial['pos_weight'];initial_val=validate(model,data,pw)
            opt=torch.optim.AdamW(model.parameters(),lr=3e-4 if kind=='linear' else 1e-4,weight_decay=1e-4);scaler=torch.amp.GradScaler('cuda')
            best=float('inf');bad=0;history=[];dest=HERE/f'models/{kind}_{seed}.pt'
            for epoch in range(1,EPOCHS+1):
                model.train();losses=[];begin=time.monotonic();done=0
                for s in range(STEPS):
                    if time.monotonic()>=deadline:break
                    loss,grad=step(model,opt,scaler,data,rng.choice(data.fit,BATCH),pw);done+=1
                    if s%32==0:losses.append(float(loss.detach().cpu()))
                if done==0:break
                val=validate(model,data,pw);history.append(dict(epoch=epoch,steps=done,seconds=time.monotonic()-begin,train_ce_sample=float(np.mean(losses)),**val))
                if val['cross_entropy']<best:
                    best=val['cross_entropy'];bad=0
                    ck=dict(state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},kind=kind,seed=seed,input_dim=data.input_dim,pos_weight=pw,
                        epoch=epoch,validation=val,initial_validation=initial_val,initial_checkpoint_sha256=data.initial[f'{kind}_{seed}']['sha256'],training_data_sha256=frozen['data_sha256'])
                    tmp=dest.with_suffix('.tmp');torch.save(ck,tmp);os.replace(tmp,dest)
                else:bad+=1
                save(HERE/f'results/history_{kind}_{seed}.json',history)
                state.update(current_kind=kind,current_seed=seed,current_epoch=epoch,elapsed_seconds=time.monotonic()-started,updated_utc=utc(),peak_gpu_gib=torch.cuda.max_memory_allocated()/1024**3)
                save(HERE/'state.json',state);print(json.dumps(dict(kind=kind,seed=seed,epoch=epoch,seconds=round(history[-1]['seconds'],2),**val)),flush=True)
                if epoch>=4 and bad>=3:break
            if not dest.exists():break
            ck=torch.load(dest,map_location='cpu',weights_only=True);completed.append(dict(kind=kind,seed=seed,path=str(dest.relative_to(HERE)),sha256=sha(dest),best_epoch=ck['epoch'],initial_validation=initial_val,validation=ck['validation']))
            state['completed_models']=completed;save(HERE/'state.json',state);del model,opt,scaler;torch.cuda.empty_cache()
    for n,d in frozen['code'].items():assert sha(HERE/n)==d,n
    status='TRAINING_COMPLETE_PENDING_DEVELOPMENT' if len(completed)==9 else 'BUDGET_STOPPED_PARTIAL'
    result=dict(status=status,utc=utc(),seconds=time.monotonic()-started,models=completed,peak_gpu_gib=torch.cuda.max_memory_allocated()/1024**3,confirmation_queries_read=False,submission=False)
    save(HERE/'training_result.json',result);state.update(status=status,updated_utc=utc(),active_training_process=False);save(HERE/'state.json',state);print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--preflight',action='store_true');args=parser.parse_args();setup();data=Data()
    if args.preflight:preflight(data)
    else:train_all(data)
