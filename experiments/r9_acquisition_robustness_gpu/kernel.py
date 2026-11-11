"""R9 ACQUISITION ROBUSTNESS. Preregistro 2026-10-30.
Hipótesis exploratoria: entrenar el encoder espectral con degradaciones moderadas
que conservan identidad química ayuda frente a fuentes/condiciones distintas.
No aumentar capacidad ni cambiar el encoder molecular.

Partir de los tres checkpoints lateR6, congelar encoder molecular y afinar solo
encoder espectral+auxiliarFP. Datos/splits/candidatos R6 sin cambios. Tresbrazos:
clean: mismo afinamiento con adquisiciones originales (control de más entrenamiento).
quality: perturbación de intensidades, eliminación parcial de picos y jitterm/z.
quality_views: lo anterior y eliminación aleatoria de una de las dos vistas.
Tressemillas,9modelos, inicialización y negativos pareados; conservar R6sinajuste.

Quality train: potencia intensidadU[.7,1.3], ruido multiplicativo exp(N(0,.15)),
20%dropout de picos manteniendo al menos5; jitter normal1ppm truncado±3ppm.
Renormalizar intensidad y recalcular todas las columnas dependientes de m/z,
intensidad y número de picos. No cambiar precursor, aducto ni energía original.
Views: probabilidad.5 de ocultar una vista completa; conservar siempre otra.
No introducir adquisición con metadatos falsos ni transformar energía por pico.

Mismo loss local1+global.5+FP.1, molecular embeddings congelados. AdamW3e-5,wd.01,
batch32,clip1,AMP con skip/backoff auditadoR6. Hasta8épocas según benchmark,
earlystop3trasmínimo4, época0 R6 también elegible. Mejor MRRval limpio1000;
test solo después de terminar todos los modelos. Checkpoints completos cada500
pasos/época con RNG/optim/scaler. Si falla unworker se preserva comparación parcial
y no hay relanzamientoautomático.

Evaluación primaria exploratoria: quality_views-clean MRR externo741, peso igual
por fuenteGNPS/MassBank/RIKEN; gruposbootstrap fórmulaOscaffold,3semillas.
Secundarias:quality-clean,quality_views-quality,contraR6,Enveda1000,top1/recall25.
Evaluar también estrés sintético fijo (semilla8800) sobre test, separado de limpio;
no confundir resistencia a corrupción inventada con generalización real.
Gate:ICprimario>0,3semillas>0,mejora>=2fuentes, no caída Enveda ni contraR6externo.
PanelR6ya inspeccionado: desarrollo exploratorio; confirmación nueva antes de adoptar.

Preflight de gradientes, invariantes de transformación, candidato/vista/pico,
checkpoint completo y no modificación de encoder molecular. Datos oficiales,
pesos propios, sin NIST ni molecule_id predictor. No submissions.
Kaggle privado2workersT4,estimación1-3h,timeout4h(3h30training+30minevaluación).
GPUlocal autorizada para preflight;CPUlocal1hilo y respetar trabajos ajenos.

"""
"""R9 spectral-only adaptation with chemically consistent observation corruption."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ.setdefault(name,'2')
import argparse,copy,hashlib,importlib.util,json,math,multiprocessing,random,time,traceback
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
ARMS=('clean','quality','quality_views');SEEDS=(8601,8602,8603);BATCH=32
START=time.monotonic();OUT=Path(os.environ.get('CASMI_OUTPUT','/kaggle/working'))
def log(s):print(f'[{time.monotonic()-START:.1f}s] {s}',flush=True)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()
def save(name,v):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(v,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(p)
def checkpoint(path,value):
    tmp=path.with_suffix('.tmp');torch.save(value,tmp);tmp.replace(path)
def seed_all(seed):random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
def rr(r):return np.where(r<=25,1./r,0.)
def module(path):
    spec=importlib.util.spec_from_file_location('r6frozen',Path(path)/'r6_frozen.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def augment(peaks,metadata,views,arm,generator):
    if arm=='clean':return peaks,metadata,views
    p=peaks.clone().float();m=metadata.clone().float();v=views.clone();valid=(p[:,:,:,2]>0)&v[:,:,None]
    shape=valid.shape;device=p.device
    def rand(size):return torch.rand(size,device=device,generator=generator)
    def normal(size):return torch.randn(size,device=device,generator=generator)
    intensity=p[:,:,:,2].square()
    power=.7+.6*rand(shape[:2]+(1,));noisy=intensity.clamp_min(1e-12).pow(power)*torch.exp(.15*normal(shape))
    keep=valid&(rand(shape)>=.2)
    strongest=torch.topk(intensity,k=5,dim=2).indices
    protect=torch.zeros_like(keep).scatter_(2,strongest,True)&valid;keep=keep|protect
    noisy=noisy*keep;noisy=noisy/noisy.amax(2,keepdim=True).clamp_min(1e-12)
    mz=p[:,:,:,0]*1000*(1+normal(shape).clamp(-3,3)*1e-6)
    precursor=m[:,:,0:1]*1000;neutral=m[:,:,1:2]*1000
    p=torch.stack([mz/1000,mz/precursor.clamp_min(1),noisy.sqrt(),torch.log1p(100*noisy)/math.log(101),
        (precursor-mz)/1000,mz/neutral.clamp_min(1)],-1)*keep[:,:,:,None]
    m[:,:,6]=torch.log1p(keep.sum(2).float())/5
    if arm=='quality_views':
        selected=rand(v.shape).masked_fill(~v,-1).argmax(1)
        drop=(rand((len(v),))<.5)&(v.sum(1)>1)
        v[torch.arange(len(v),device=device)[drop],selected[drop]]=False
    p=p*v[:,:,None,None];m=m*v[:,:,None]
    return p,m,v

class Adapter(nn.Module):
    def __init__(self,env):
        super().__init__();self.spectrum=env.r6.SpectrumEncoder('late');self.aux=nn.Linear(384,2048)
        self.spectrum.load_state_dict(env.spectrum_state);self.aux.load_state_dict(env.aux_state)
    def forward(self,p,m,v):
        raw,_=self.spectrum(p,m,v);return F.normalize(raw.float(),dim=-1),self.aux(raw)

class Env:
    def __init__(self,config,seed,device,small=False):
        self.config=config;self.seed=seed;self.device=device;self.r6=module(config['dependency']);self.data=self.r6.Data(config['data'],device)
        manifest=read(Path(config['dependency'])/'r7_manifest.json');path=Path(config['weights'])/f'model_late_{seed}.pt'
        assert sha(path)==manifest['weights'][path.name]
        ck=torch.load(path,map_location='cpu',weights_only=True)
        self.spectrum_state={k.removeprefix('spectrum.'):v for k,v in ck['state_dict'].items() if k.startswith('spectrum.')}
        self.aux_state={k.removeprefix('aux.'):v for k,v in ck['state_dict'].items() if k.startswith('aux.')}
        self.mol=torch.zeros(self.data.n_mol,384,device=device,dtype=torch.float32)
        cache=Path(config['cache'])/f'molecular_{seed}.npy';cached_meta=cache.with_suffix('.json')
        if not small and cache.exists() and cached_meta.exists():
            pin=read(cached_meta);assert pin['checkpoint_sha256']==sha(path)
            self.mol.copy_(torch.tensor(np.load(cache),device=device));del ck;return
        model=self.r6.Model('late').to(device);model.load_state_dict(ck['state_dict']);model.eval();del ck
        ids=self.data.splits['train'][:8] if small else np.arange(len(self.data.panel))
        flat=np.concatenate([np.arange(self.data.offsets[i],self.data.offsets[i+1]) for i in ids])
        mids=np.unique(np.r_[self.data.a['cand_ids'][flat],self.data.query_mol[ids],self.data.a['negative_ids'][ids].ravel()]);mids=mids[mids>=0]
        with torch.no_grad():
            for start in range(0,len(mids),96):
                part=mids[start:start+96]
                with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=='cuda'):
                    self.mol[part]=model.molecules(self.data.fp[part].float(),self.data.graphs(part))
        assert torch.isfinite(self.mol).all()
        if not small:
            cache.parent.mkdir(parents=True,exist_ok=True);np.save(cache,self.mol.cpu().numpy())
            cached_meta.write_text(json.dumps(dict(checkpoint_sha256=sha(path),kernel_sha256=sha(__file__))),encoding='utf-8')
        del model;torch.cuda.empty_cache() if device.type=='cuda' else None
    def training_batch(self,ids,rng,arm,aug):
        p,m,v=self.data.views(ids,rng=rng);p,m,v=augment(p,m,v,arm,aug)
        mids=np.c_[self.data.query_mol[ids],self.data.a['negative_ids'][ids]];valid=mids>=0
        mids=np.where(valid,mids,mids[:,:1])
        return p,m,v,torch.tensor(mids,device=self.device,dtype=torch.long),torch.tensor(valid,device=self.device)

def take_step(model,opt,scaler,env,ids,rng,arm,aug):
    model.train();opt.zero_grad(set_to_none=True);p,m,v,mids,valid=env.training_batch(ids,rng,arm,aug)
    with torch.autocast(device_type=env.device.type,dtype=torch.float16,enabled=env.device.type=='cuda'):
        z,logits=model(p,m,v);local=(z[:,None,:]*env.mol[mids]).sum(-1)/.07
        global_scores=z@env.mol[mids[:,0]].T/.07
        zeros=torch.zeros(len(ids),device=env.device,dtype=torch.long);labels=torch.arange(len(ids),device=env.device)
        loss=F.cross_entropy(local.masked_fill(~valid,-1e4),zeros)+.5*F.cross_entropy(global_scores,labels)
        loss=loss+.1*F.binary_cross_entropy_with_logits(logits,env.data.fp[env.data.query_mol[ids]].float(),pos_weight=env.data.pos_weight)
    update=env.r6.optimizer_step(loss,model,opt,scaler);return float(loss.detach()),update

@torch.inference_mode()
def predict(model,env,ids,stress=False):
    model.eval();zlist=[]
    for start in range(0,len(ids),BATCH):
        part=ids[start:start+BATCH];p,m,v=env.data.views(part)
        if stress:
            pp=[];mm=[];vv=[]
            for j,i in enumerate(part):
                gen=torch.Generator(device=env.device).manual_seed(8800+int(i))
                p1,m1,v1=augment(p[j:j+1],m[j:j+1],v[j:j+1],'quality_views',gen);pp.append(p1);mm.append(m1);vv.append(v1)
            p,m,v=torch.cat(pp),torch.cat(mm),torch.cat(vv)
        with torch.autocast(device_type=env.device.type,dtype=torch.float16,enabled=env.device.type=='cuda'):z,_=model(p,m,v)
        zlist.append(z)
    zs=torch.cat(zlist);flat=np.concatenate([np.arange(env.data.offsets[i],env.data.offsets[i+1]) for i in ids])
    qids=np.repeat(np.arange(len(ids)),env.data.counts[ids]);scores=[]
    for start in range(0,len(flat),4096):
        q=torch.tensor(qids[start:start+4096],device=env.device);mid=torch.tensor(env.data.a['cand_ids'][flat[start:start+4096]],device=env.device,dtype=torch.long)
        scores.append(((zs[q]*env.mol[mid]).sum(-1)/.07).cpu().numpy())
    scores=np.concatenate(scores);ranks=[];offset=0
    for i in ids:
        s=scores[offset:offset+env.data.counts[i]];t=env.data.truth[i]
        ranks.append(1+int(np.sum(np.delete(s,t)>=s[t]-1e-6)) if t>=0 else 10**9);offset+=env.data.counts[i]
    assert np.isfinite(scores).all();return dict(ids=ids,ranks=np.array(ranks,np.int64),scores=scores)

def bundle(model,opt,scaler,env,rng,aug,state):
    return dict(model=model.state_dict(),optimizer=opt.state_dict(),scaler=scaler.state_dict(),
        rng=env.r6.rng_snapshot(rng,env.device),augmentation_rng=aug.get_state(),progress=copy.deepcopy(state),
        consecutive_amp_overflows=getattr(model,'_consecutive_amp_overflows',0),kernel_sha256=sha(__file__))
def restore(ck,model,opt,scaler,env,rng,aug):
    assert ck['kernel_sha256']==sha(__file__);model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);scaler.load_state_dict(ck['scaler'])
    env.r6.rng_restore(ck['rng'],rng,env.device);aug.set_state(ck['augmentation_rng'].cpu())
    model._consecutive_amp_overflows=ck['consecutive_amp_overflows'];return ck['progress']

def preflight(config,device):
    env=Env(config,8601,device,small=True);ids=env.data.splits['train'][:2];reports={}
    p,m,v=env.data.views(ids);p0,m0,v0=p.clone(),m.clone(),v.clone()
    for arm in ARMS:
        gen=torch.Generator(device=device).manual_seed(8801);ap,am,av=augment(p,m,v,arm,gen)
        assert torch.isfinite(ap).all() and torch.isfinite(am).all() and av.any(1).all()
        valid=ap[:,:,:,2]>0
        assert ((valid.sum(2)>=5)|(~av)).all()
        torch.testing.assert_close(am[av,:6],m[av,:6])
        mz=ap[:,:,:,0]*1000;pr=am[:,:,0,None]*1000
        torch.testing.assert_close(ap[:,:,:,4][valid],((pr-mz)/1000)[valid],atol=1e-6,rtol=1e-6)
        torch.testing.assert_close(ap[:,:,:,3][valid],(torch.log1p(100*ap[:,:,:,2].square())/math.log(101))[valid],atol=1e-6,rtol=1e-6)
        torch.testing.assert_close(p,p0);torch.testing.assert_close(m,m0);torch.testing.assert_close(v,v0)
        seed_all(8801);rng=np.random.default_rng(8801);aug=torch.Generator(device=device).manual_seed(18801)
        model=Adapter(env).to(device);opt=torch.optim.AdamW(model.parameters(),lr=3e-5,weight_decay=.01)
        scaler=torch.amp.GradScaler(device.type,enabled=device.type=='cuda',init_scale=128.)
        first,update=take_step(model,opt,scaler,env,ids,rng,arm,aug);assert update['updated']
        path=OUT/f'preflight_{arm}.pt';checkpoint(path,bundle(model,opt,scaler,env,rng,aug,dict(epoch=1)))
        expected_loss,_=take_step(model,opt,scaler,env,ids,rng,arm,aug);expected={k:x.detach().cpu().clone() for k,x in model.state_dict().items()}
        other=Adapter(env).to(device);oo=torch.optim.AdamW(other.parameters(),lr=3e-5,weight_decay=.01)
        ss=torch.amp.GradScaler(device.type,enabled=device.type=='cuda',init_scale=128.);rg=np.random.default_rng(1);ag=torch.Generator(device=device)
        ck=torch.load(path,map_location=device,weights_only=False);restore(ck,other,oo,ss,env,rg,ag)
        repeated,_=take_step(other,oo,ss,env,ids,rg,arm,ag)
        assert abs(repeated-expected_loss)<.003
        for k,x in other.state_dict().items():torch.testing.assert_close(x.cpu(),expected[k],atol=.003,rtol=.003)
        model.eval()
        with torch.no_grad():
            z,_=model(p,m,v);zr,_=model(p.flip(2),m,v);torch.testing.assert_close(z,zr,atol=2e-4,rtol=2e-4)
            zs,_=model(p.flip(1),m.flip(1),v.flip(1));torch.testing.assert_close(z,zs,atol=2e-4,rtol=2e-4)
        path.unlink();reports[arm]=dict(loss=first,resume_loss_difference=abs(repeated-expected_loss),parameters=sum(x.numel() for x in model.parameters()))
        del model,opt,scaler,other,oo,ss,ck,expected;torch.cuda.empty_cache() if device.type=='cuda' else None
    assert len({x['parameters'] for x in reports.values()})==1
    save('preflight_'+str(device).replace(':','_')+'.json',dict(status='PASS',device=str(device),arms=reports,chemical_feature_consistency=True))
    log('PREFLIGHT '+str(device)+' PASS '+json.dumps(reports));del env

"""Primary source-weighted paired evaluation; test is never used to select epochs."""
def dependency_groups(rows):
    parent=list(range(len(rows)));seen={}
    def root(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    for i,r in enumerate(rows):
        for field in ('formula','scaffold'):
            k=(field,r[field])
            if k in seen:parent[root(i)]=root(seen[k])
            else:seen[k]=i
    return np.unique([root(i) for i in range(len(rows))],return_inverse=True)[1]

def paired_interval(differences,rows,equal_source=False):
    # Same Poisson weight for every query in a dependent formula/scaffold group,
    # including groups crossing sources. Normalize within each source, then average.
    groups=dependency_groups(rows);ng=int(groups.max())+1
    sources=sorted({r['source'] for r in rows}) if equal_source else ['all'];means=[];sums=[];counts=[]
    for src in sources:
        mask=np.array([r['source']==src or src=='all' for r in rows]);means.append(differences[:,mask].mean(1))
        sums.append(np.bincount(groups[mask],weights=differences[:,mask].mean(0),minlength=ng));counts.append(np.bincount(groups[mask],minlength=ng))
    sums=np.stack(sums);counts=np.stack(counts);rng=np.random.default_rng(20261029);draws=[]
    while sum(map(len,draws))<2000:
        weights=rng.poisson(1.,size=(2200,ng));den=weights@counts.T;ok=(den>0).all(1)
        draws.append(((weights[ok]@sums.T)/den[ok]).mean(1))
    boot=np.concatenate(draws)[:2000];means=np.stack(means)
    return dict(delta_mrr25=float(means.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),
        per_seed_delta=means.mean(0).tolist(),per_source_delta={s:float(v.mean()) for s,v in zip(sources,means)},
        n=len(rows),dependency_groups=ng,bootstrap='Poisson grouped, source-normalized' if equal_source else 'Poisson grouped')


def fit(env,arm,epochs,deadline):
    name=f'{arm}_{env.seed}';seed_all(env.seed+300);rng=np.random.default_rng(env.seed+300)
    aug=torch.Generator(device=env.device).manual_seed(env.seed+10300)
    model=Adapter(env).to(env.device);opt=torch.optim.AdamW(model.parameters(),lr=3e-5,weight_decay=.01)
    scaler=torch.amp.GradScaler(env.device.type,enabled=env.device.type=='cuda',init_scale=128.)
    initial=predict(model,env,env.data.splits['validation']);initial_mrr=float(rr(initial['ranks']).mean())
    state=dict(epoch=1,cursor=0,order=None,steps=0,loss_sum=0.,loss_n=0,best=initial_mrr,best_epoch=0,bad=0,overflows=0,
        history=[dict(epoch=0,validation_mrr25=initial_mrr,seconds=0.,overflows=0)])
    best=OUT/f'model_{name}.pt';last=OUT/f'last_{name}.pt'
    if last.exists():
        ck=torch.load(last,map_location=env.device,weights_only=False);state=restore(ck,model,opt,scaler,env,rng,aug);del ck
    else:checkpoint(best,dict(state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},arm=arm,seed=env.seed,epoch=0,kernel_sha256=sha(__file__)))
    def keep():checkpoint(last,bundle(model,opt,scaler,env,rng,aug,state))
    while state['epoch']<=epochs:
        ep=state['epoch'];t=time.monotonic()
        if state['order'] is None:
            state['order']=rng.permutation(env.data.splits['train']);state['cursor']=0;state['loss_sum']=0.;state['loss_n']=0
        while state['cursor']<len(state['order']):
            if time.time()>deadline:keep();raise RuntimeError('Training deadline reached; complete state retained')
            ids=state['order'][state['cursor']:state['cursor']+BATCH]
            try:loss,update=take_step(model,opt,scaler,env,ids,rng,arm,aug)
            except Exception as exc:
                checkpoint(OUT/f'failure_context_{name}.pt',dict(indices=ids,error=str(exc),state=bundle(model,opt,scaler,env,rng,aug,state)));raise
            state['cursor']+=len(ids);state['steps']+=1;state['loss_sum']+=loss;state['loss_n']+=1
            if not update['updated']:
                state['overflows']+=1;log('AMP_BACKOFF '+name+' '+json.dumps(update))
            if state['steps']%250==0:log(f'TRAIN GPU{env.device.index} {name} epoch{ep} {state["cursor"]}/{len(state["order"])} loss{state["loss_sum"]/state["loss_n"]:.5f}')
            if state['steps']%500==0:keep()
        result=predict(model,env,env.data.splits['validation']);metric=float(rr(result['ranks']).mean())
        if metric>state['best']+1e-12:
            state['best']=metric;state['best_epoch']=ep;state['bad']=0
            checkpoint(best,dict(state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},arm=arm,seed=env.seed,epoch=ep,kernel_sha256=sha(__file__)))
        else:state['bad']+=1
        row=dict(epoch=ep,loss=state['loss_sum']/state['loss_n'],validation_mrr25=metric,seconds=time.monotonic()-t,overflows=state['overflows'])
        state['history'].append(row);save(f'history_{name}.json',state['history']);log('EPOCH '+name+' '+json.dumps(row))
        state['epoch']+=1;state['order']=None;state['cursor']=0;keep()
        if ep>=4 and state['bad']>=3:break
    save(f'selection_{name}.json',dict(arm=arm,seed=env.seed,best_epoch=state['best_epoch'],validation_mrr25=state['best'],
        epochs_run=len(state['history'])-1,overflows=state['overflows'],finished_unix=time.time()))
    del model,opt,scaler;torch.cuda.empty_cache()

def probe(config,deadline,workers):
    torch.set_num_threads(2);torch.cuda.set_device(0);device=torch.device('cuda',0);preflight(config,device)
    start=time.monotonic();env=Env(config,8601,device);setup=time.monotonic()-start;measurements={}
    for arm in ARMS:
        seed_all(8800);rng=np.random.default_rng(8800);aug=torch.Generator(device=device).manual_seed(18800)
        model=Adapter(env).to(device);opt=torch.optim.AdamW(model.parameters(),lr=3e-5,weight_decay=.01);scaler=torch.amp.GradScaler('cuda',init_scale=128.)
        ids=env.data.splits['train'][:BATCH]
        for _ in range(2):take_step(model,opt,scaler,env,ids,rng,arm,aug)
        torch.cuda.synchronize();t=time.monotonic()
        for _ in range(6):take_step(model,opt,scaler,env,ids,rng,arm,aug)
        torch.cuda.synchronize();step_seconds=(time.monotonic()-t)/6
        t=time.monotonic();predict(model,env,env.data.splits['validation']);torch.cuda.synchronize();validation=time.monotonic()-t
        measurements[arm]=dict(step_seconds=step_seconds,validation_seconds=validation,
            epoch_seconds=1.35*(math.ceil(len(env.data.splits['train'])/BATCH)*step_seconds+validation))
        del model,opt,scaler;torch.cuda.empty_cache()
    waves=math.ceil(len(SEEDS)/workers);worst=max(x['epoch_seconds'] for x in measurements.values())
    epochs=min(8,int((deadline-time.time()-900-waves*setup)/(waves*len(ARMS)*worst)))
    assert epochs>=3,('Not enough matched training time',epochs)
    plan=dict(status='PASS',workers=workers,models=9,max_epochs=epochs,measurements=measurements,
        estimated_upper_remaining_seconds=waves*(len(ARMS)*epochs*worst+setup)+300,deadline_unix=deadline,hard_timeout_seconds=14400)
    save('resource_plan.json',plan);log('RESOURCE PLAN '+json.dumps(plan))

def worker(config,gpu,tasks,epochs,deadline):
    torch.set_num_threads(2);torch.cuda.set_device(gpu);device=torch.device('cuda',gpu)
    while True:
        seed=tasks.get()
        if seed is None:return
        try:
            env=Env(config,seed,device)
            for arm in ARMS:fit(env,arm,epochs,deadline)
            del env;torch.cuda.empty_cache()
        except Exception as exc:
            save(f'failure_seed_{seed}.json',dict(error=repr(exc),traceback=traceback.format_exc()));raise

def evaluator(config,gpu,seeds):
    torch.set_num_threads(2);torch.cuda.set_device(gpu);device=torch.device('cuda',gpu)
    for seed in seeds:
        env=Env(config,seed,device);ids=np.array([i for i,r in enumerate(env.data.panel) if r['split'] not in ('train','validation')])
        for arm in ('frozen',)+ARMS:
            model=Adapter(env).to(device)
            if arm!='frozen':
                ck=torch.load(OUT/f'model_{arm}_{seed}.pt',map_location=device,weights_only=True)
                assert ck['kernel_sha256']==sha(__file__);model.load_state_dict(ck['state_dict']);del ck
            for mode,stress in [('clean',False),('stress',True)]:
                result=predict(model,env,ids,stress=stress);np.savez_compressed(OUT/f'evaluation_{arm}_{seed}_{mode}.npz',**result)
            del model;torch.cuda.empty_cache();log('EVALUATED '+arm+' '+str(seed))
        del env;torch.cuda.empty_cache()

def aggregate(config):
    panel=read(Path(config['data'])/'panel.json');ids=None;values={mode:{} for mode in ('clean','stress')};ranks={mode:{} for mode in values}
    for mode in values:
        for arm in ('frozen',)+ARMS:
            matrices=[]
            for seed in SEEDS:
                with np.load(OUT/f'evaluation_{arm}_{seed}_{mode}.npz') as a:
                    if ids is None:ids=a['ids'].copy()
                    else:np.testing.assert_array_equal(ids,a['ids'])
                    matrices.append(a['ranks'])
            ranks[mode][arm]=np.stack(matrices);values[mode][arm]=rr(ranks[mode][arm])
    rows=[panel[i] for i in ids];source=np.array([r['source'] for r in rows]);enveda=source=='enveda-180'
    masks=dict(enveda=enveda,ood=~enveda)
    for src in sorted(set(source)):masks['source_'+src]=source==src
    panels={}
    for mode in values:
        for name,mask in masks.items():
            selected=[r for r,k in zip(rows,mask) if k];comparisons={}
            for arm,base in [('quality_views','clean'),('quality','clean'),('quality_views','quality'),('quality_views','frozen'),('clean','frozen')]:
                comparisons[arm+'_minus_'+base]=paired_interval(values[mode][arm][:,mask]-values[mode][base][:,mask],selected,equal_source=name=='ood')
            arms={a:dict(mrr25=float(v[:,mask].mean()),per_seed=v[:,mask].mean(1).tolist(),top1=float((ranks[mode][a][:,mask]==1).mean()),recall25=float((ranks[mode][a][:,mask]<=25).mean())) for a,v in values[mode].items()}
            panels[mode+'/'+name]=dict(n=int(mask.sum()),arms=arms,comparisons=comparisons)
    primary=panels['clean/ood']['comparisons']['quality_views_minus_clean']
    gate=dict(primary_ci_positive=primary['ci95'][0]>0,three_seeds_positive=all(v>0 for v in primary['per_seed_delta']),
        two_sources_positive=sum(v>0 for v in primary['per_source_delta'].values())>=2,
        enveda_nondegrading=panels['clean/enveda']['comparisons']['quality_views_minus_clean']['delta_mrr25']>=0,
        exceeds_frozen_ood=panels['clean/ood']['comparisons']['quality_views_minus_frozen']['delta_mrr25']>0)
    gate['prioritize_for_fresh_confirmation']=all(gate.values())
    result=dict(status='COMPLETE',experiment='R9-ACQUISITION-ROBUSTNESS',primary=primary,gate=gate,panels=panels,
        selection=[read(OUT/f'selection_{a}_{s}.json') for a in ARMS for s in SEEDS],kernel_sha256=sha(__file__),
        r6_input_manifest_sha256=sha(Path(config['data'])/'input_manifest.json'),exploratory_reused_test=True,
        independent_confirmation=False,oracle_formula=False,competition_submission=False,elapsed_seconds=time.monotonic()-START)
    save('metrics.json',result);save('evaluation_ids.json',rows);log('COMPLETE '+json.dumps(dict(primary=primary,gate=gate)))

def main():
    p=argparse.ArgumentParser();p.add_argument('--preflight-only',action='store_true');p.add_argument('--data');p.add_argument('--dependency');p.add_argument('--weights');p.add_argument('--cpu',action='store_true');args=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if args.preflight_only:
        torch.set_num_threads(1);device=torch.device('cpu' if args.cpu else 'cuda');config=dict(data=args.data,dependency=args.dependency,weights=args.weights,cache=str(OUT/'cache'))
        preflight(config,device);return
    assert torch.cuda.is_available(),'GPU required'
    assert not (OUT/'metrics.json').exists(),'Already complete'
    root=Path('/kaggle/input');dep=next(p.parent for p in root.rglob('r7_manifest.json') if read(p).get('experiment')=='R7-PEAK-MOTIF-RESIDUAL')
    manifest=read(dep/'r7_manifest.json');data=next(p.parent for p in root.rglob('input_manifest.json') if sha(p)==manifest['r6_input_manifest_sha256'])
    assert sha(dep/'r6_frozen.py')==manifest['frozen_r6_kernel_sha256']
    weights=next(p.parent for p in root.rglob('model_late_8601.pt') if sha(p)==manifest['weights']['model_late_8601.pt'])
    for name,h in manifest['weights'].items():assert sha(weights/name)==h
    config=dict(data=str(data),dependency=str(dep),weights=str(weights),cache='/kaggle/temp/r9_molecular_cache')
    deadline=time.time()+12600;workers=min(2,torch.cuda.device_count())
    save('run_identity.json',dict(kernel_sha256=sha(__file__),started_unix=time.time(),deadline_unix=deadline,workers=workers,
        gpus=[torch.cuda.get_device_name(i) for i in range(workers)],config=config,torch_version=torch.__version__))
    ctx=multiprocessing.get_context('spawn');probe_process=ctx.Process(target=probe,args=(config,deadline,workers));probe_process.start();probe_process.join()
    if probe_process.exitcode:raise RuntimeError('Preflight/benchmark failed; no full training')
    epochs=read(OUT/'resource_plan.json')['max_epochs'];tasks=ctx.Queue()
    for seed in SEEDS:tasks.put(seed)
    for _ in range(workers):tasks.put(None)
    jobs=[ctx.Process(target=worker,args=(config,i,tasks,epochs,deadline)) for i in range(workers)]
    for job in jobs:job.start()
    while any(j.is_alive() for j in jobs):
        if any(j.exitcode not in (None,0) for j in jobs) or time.time()>deadline+30:
            for j in jobs:
                if j.is_alive():j.terminate()
            for j in jobs:j.join()
            raise RuntimeError('Training incomplete; no automatic retry')
        time.sleep(5)
    for j in jobs:j.join()
    assert all(j.exitcode==0 for j in jobs)
    assert all((OUT/f'selection_{a}_{s}.json').exists() for a in ARMS for s in SEEDS)
    save('training_complete.json',dict(models=9,test_evaluation_starts_now=True,updated_unix=time.time()))
    jobs=[ctx.Process(target=evaluator,args=(config,i,SEEDS[i::workers])) for i in range(workers)]
    for j in jobs:j.start()
    for j in jobs:j.join()
    assert all(j.exitcode==0 for j in jobs),'Evaluation failed'
    aggregate(config)
if __name__=='__main__':
    try:main()
    except Exception as exc:
        OUT.mkdir(parents=True,exist_ok=True);save('failure.json',dict(error=repr(exc),traceback=traceback.format_exc(),elapsed_seconds=time.monotonic()-START));raise
