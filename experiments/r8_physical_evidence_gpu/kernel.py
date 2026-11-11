"""R8 PHYSICAL EVIDENCE. Preregistro 2026-10-30, antes de entrenamiento/evaluación.
Pregunta: evidencia de fragmentación explícita y discriminante entre candidatos
mejora al encoder R6 congelado, más que cobertura total de intensidad solamente?

Reusar catálogo/panel R6, tres checkpoints late propios. Train42998, val1000,
evaluación Enveda1000 y externa741. Test previamente inspeccionado: exploratorio,
no confirmación independiente. No NIST, datos externos ni predictor molecule_id.

Enumerar componentes conectados después de cortar1o2enlaces, hidrógenos implícitos
retenidos. Fragmentos son posibilidades geométricas, NO espectros predichos.
Matching m/z con portadores compatibles H+,H-,Na+,NH4+ y desplazamientos de H
-2..+3; tolerancia max(0.005Da,5ppm). Preservar fragmentos0/1/2cortes. Desactivar
evidencia si masa del grafo no concuerda con estructura; informar cobertura.
Calcular matching también con masas desplazadas+0.371 y-0.413Da como control
de coincidencias accidentales. No deducir presencia de un enlace de un solo pico.

Base8rasgos/vista: intensidad lineal/raíz explicada por1y2cortes, fracción de
picos y explicación ponderada por m/z. Diferenciales8: rareza dentro del grupo
de fórmula candidato, exclusividad, rareza de1corte, coincidencias señuelo,
real-señuelo, evidencia que favorece rivales, coincidencias corroboradas en otra
adquisición de mismo aducto y evidencia diferencial no corroborada.
Descriptores de estructura y CE/aducto/calidad por vista. Usar solo información
observable/candidata, no fórmula verdadera de la consulta.

Tres cabezas iguales sobre R6 congelado, tres semillas:
coverage: rasgos base; diferenciales en cero.
differential: todos los rasgos.
scrambled: diferenciales permutados entre candidatos del mismo grupo de fórmula,
con permutación fija independiente de etiquetas. Mantener restantes rasgos.
MLP compartida por vista y agregación con pesos aprendidos por metadatos.
Score residual acotado±4 añadido al score R6. Se permite cambiar fórmula,
a diferencia deR7; reportar aciertos corregidos y destruidos, también por fórmula.
Negativos hasta16porquery seleccionados por R6 congelado solo en train.
Loss CE(base+residual)+.25CE(residual)+.001media(residual²). AdamW1e-3,wd.01,
batch128,clip1,FP32. Max24épocas,parada4trasmínimo5; seleccionar solo MRRval.
Tres semillas pareadas con R6,9cabezas. DosworkersKaggle,uno porGPU.

Primaria exploratoria: differential-coverage MRR completo Enveda1000. Bootstrap
2000 por grupos unidos por fórmula O scaffold. Gate:ICinferior>0,3semillas>0,
superarR6ycontrolbarajado, sin caída externa. Aun pasando exige evaluación nueva
y aporte a un pipeline comunitario sin contaminación de consultas.
Guardar scores, modelos y rangos; verificar hashes, matching GPU vsCPU,
permutaciones, invariancia escala de intensidad, pérdidas finitas y checkpoint.

Preparación local CPU1hilo; matching en RTX5070Ti autorizado por Arturo. No
modificar entorno RSNA ni procesos ajenos. Kaggle privado, estimación30-90min,
timeout3h,parada temprana. No submissions ni automatizaciones recurrentes.

"""
"""R8 learns how to weight explicit physical evidence; R6 remains frozen."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ.setdefault(name,'2')
import argparse,copy,hashlib,importlib.util,json,math,multiprocessing,random,time,traceback
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
ARMS=('coverage','differential','scrambled');SEEDS=(8601,8602,8603);BATCH=128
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
def rank(s,t):return 1+int(np.sum(np.delete(s,t)>=s[t]-1e-6)) if t>=0 else 10**9
def dependency(path):
    spec=importlib.util.spec_from_file_location('r6_frozen',Path(path)/'r6_frozen.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.evidence=nn.Sequential(nn.Linear(33,128),nn.GELU(),nn.Dropout(.1),nn.Linear(128,64),nn.GELU(),nn.Linear(64,1))
        self.quality=nn.Sequential(nn.Linear(11,32),nn.GELU(),nn.Linear(32,1))
    def forward(self,b):
        x=torch.cat([b['phase'],b['meta'],b['structure'][:,None,:].expand(-1,4,-1)],-1)
        score=self.evidence(x).squeeze(-1);gate=self.quality(b['meta']).squeeze(-1).masked_fill(~b['valid'],-1e4)
        weights=gate.softmax(-1);raw=(score*weights).sum(-1)
        return 4*torch.tanh(raw/4)*b['structure'][:,-1]

def preflight(device):
    seed_all(8800);model=Head().to(device)
    b=dict(phase=torch.rand(6,4,16,device=device),meta=torch.rand(6,4,11,device=device),
        structure=torch.rand(6,6,device=device),valid=torch.ones(6,4,device=device,dtype=torch.bool))
    b['structure'][:,-1]=1;b['valid'][:,-1]=False;model.eval()
    with torch.no_grad():
        score=model(b);assert torch.isfinite(score).all() and score.abs().max()<=4
        torch.testing.assert_close(model({k:v.flip(0) for k,v in b.items()}),score.flip(0),atol=1e-6,rtol=1e-6)
        changed={k:(v.flip(1) if k!='structure' else v) for k,v in b.items()}
        torch.testing.assert_close(model(changed),score,atol=1e-6,rtol=1e-6)
        changed={k:v.clone() for k,v in b.items()};changed['phase'][:,-1]=100;changed['meta'][:,-1]=100
        torch.testing.assert_close(model(changed),score,atol=1e-6,rtol=1e-6)
        changed={k:v.clone() for k,v in b.items()};changed['structure'][:,-1]=0
        assert (model(changed)==0).all()
    opt=torch.optim.AdamW(model.parameters(),lr=.001);model.train()
    def run(m,o):
        o.zero_grad(set_to_none=True);loss=F.cross_entropy(m(b).reshape(2,3),torch.zeros(2,device=device,dtype=torch.long))
        loss.backward();assert torch.isfinite(loss)
        nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);o.step();return float(loss.detach())
    first=run(model,opt);path=OUT/'preflight.pt'
    checkpoint(path,dict(model=model.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(device) if device.type=='cuda' else None))
    loss=run(model,opt);expected={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    other=Head().to(device);oo=torch.optim.AdamW(other.parameters(),lr=.001);ck=torch.load(path,map_location=device,weights_only=True)
    other.load_state_dict(ck['model']);oo.load_state_dict(ck['optimizer']);torch.set_rng_state(ck['rng'].cpu())
    if device.type=='cuda':torch.cuda.set_rng_state(ck['cuda'].cpu(),device)
    repeated=run(other,oo);assert abs(loss-repeated)<1e-5
    for k,v in other.state_dict().items():torch.testing.assert_close(v.cpu(),expected[k],atol=1e-5,rtol=1e-5)
    path.unlink();result=dict(status='PASS',device=str(device),parameters=sum(p.numel() for p in model.parameters()),
        first_loss=first,resume_next_loss_delta=abs(loss-repeated),invariants=['candidate','view','masked_view','unsupported_zero'])
    save('preflight_'+str(device).replace(':','_')+'.json',result);log('PREFLIGHT '+json.dumps(result))

@torch.inference_mode()
def build_cache(config,seed,device,deadline):
    path=Path(config['cache'])/str(seed);path.mkdir(parents=True,exist_ok=True)
    if (path/'READY.json').exists():assert read(path/'READY.json')['kernel_sha256']==sha(__file__);return
    t=time.monotonic();r6=dependency(config['r8']);data=r6.Data(config['r6'],device)
    manifest=read(Path(config['r8'])/'r8_manifest.json');wp=Path(config['weights'])/f'model_late_{seed}.pt'
    assert sha(wp)==manifest['weights'][wp.name]
    ck=torch.load(wp,map_location=device,weights_only=True);model=r6.Model('late').to(device);model.load_state_dict(ck['state_dict']);model.eval();del ck
    mol=torch.zeros(data.n_mol,384,device=device);unique=np.unique(data.a['cand_ids'])
    for start in range(0,len(unique),96):
        mids=unique[start:start+96]
        with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=='cuda'):mol[mids]=model.molecules(data.fp[mids].float(),data.graphs(mids))
    zs=[]
    for start in range(0,len(data.panel),32):
        if time.time()>deadline:raise RuntimeError('Cache deadline')
        ids=np.arange(start,min(start+32,len(data.panel)));p,m,v=data.views(ids)
        with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=='cuda'):q,_=model.spectrum(p,m,v)
        zs.append(F.normalize(q.float(),dim=-1))
    zs=torch.cat(zs);qid=np.repeat(np.arange(len(data.panel)),data.counts);base=np.empty(len(qid),np.float32)
    for start in range(0,len(qid),4096):
        q=torch.tensor(qid[start:start+4096],device=device);mid=torch.tensor(data.a['cand_ids'][start:start+4096],device=device,dtype=torch.long)
        base[start:start+4096]=((zs[q]*mol[mid]).sum(-1)/.07).cpu().numpy()
    assert np.isfinite(base).all();np.save(path/'base.npy',base)
    audit=dict(status='COMPLETE',seed=seed,elapsed_seconds=time.monotonic()-t,kernel_sha256=sha(__file__),frozen_checkpoint_sha256=sha(wp))
    (path/'READY.json').write_text(json.dumps(audit,indent=2),encoding='utf-8');save(f'cache_audit_{seed}.json',audit);log('CACHE COMPLETE '+json.dumps(audit))
    del data,model,mol,zs;torch.cuda.empty_cache() if device.type=='cuda' else None

class Cache:
    def __init__(self,config,seed,device):
        self.config=config;self.seed=seed;self.device=device;self.path=Path(config['cache'])/str(seed)
        assert read(self.path/'READY.json')['kernel_sha256']==sha(__file__)
        self.base=np.load(self.path/'base.npy',mmap_mode='r');self.panel=read(Path(config['r6'])/'panel.json')
        with np.load(Path(config['r6'])/'arrays.npz') as a:
            self.offsets=a['offsets'];self.cids=a['cand_ids'];self.truth=a['truth'];self.hard=a['hard']
            self.meta=torch.tensor(a['metadata'],device=device);self.valid=torch.tensor(a['view_valid'],device=device)
        with np.load(Path(config['r8'])/'physical.npz') as a:
            self.phase=torch.tensor(a['phase'],device=device);self.structure=torch.tensor(a['structure'],device=device)
            self.shuffle=torch.tensor(a['shuffle'].astype(np.int64),device=device)
        self.counts=np.diff(self.offsets);self.splits={s:np.array([i for i,r in enumerate(self.panel) if r['split']==s],np.int64) for s in sorted({r['split'] for r in self.panel})}
        self.train_rows=np.full((len(self.panel),17),-1,np.int64)
        for i in self.splits['train']:
            lo,hi=self.offsets[i:i+2];t=self.truth[i]
            if t<0:continue
            rows=np.arange(lo,hi);neg=rows[rows!=lo+t];neg=neg[np.argsort(-self.base[neg],kind='stable')][:16]
            if len(neg):self.train_rows[i,:len(neg)+1]=np.r_[lo+t,neg]
        self.train_ids=self.splits['train'][self.train_rows[self.splits['train'],1]>=0]
    def batch(self,qids,rows,arm):
        q=torch.tensor(qids,device=self.device,dtype=torch.long);ix=torch.tensor(rows,device=self.device,dtype=torch.long)
        phase=self.phase[ix].float()
        if arm=='coverage':phase[:,:,8:]=0
        if arm=='scrambled':phase[:,:,8:]=self.phase[self.shuffle[ix],:,8:].float()
        mid=torch.tensor(self.cids[rows],device=self.device,dtype=torch.long)
        return dict(phase=phase,meta=self.meta[q],valid=self.valid[q],structure=self.structure[mid])
    def training_batch(self,ids,arm):
        rows=self.train_rows[ids];valid=rows>=0;safe=np.where(valid,rows,rows[:,:1])
        return self.batch(np.repeat(ids,17),safe.ravel(),arm),torch.tensor(np.array(self.base[safe]),device=self.device),torch.tensor(valid,device=self.device)

@torch.inference_mode()
def predict(model,cache,ids,arm):
    model.eval();flat=np.concatenate([np.arange(cache.offsets[i],cache.offsets[i+1]) for i in ids]);qids=np.repeat(ids,cache.counts[ids])
    residual=np.empty(len(flat),np.float32)
    for start in range(0,len(flat),2048):residual[start:start+2048]=model(cache.batch(qids[start:start+2048],flat[start:start+2048],arm)).cpu().numpy()
    assert np.isfinite(residual).all() and np.abs(residual).max()<=4.00001
    base=np.array(cache.base[flat]);scores=base+residual;ranks=[];baseline=[];offset=0
    for i in ids:
        end=offset+cache.counts[i];ranks.append(rank(scores[offset:end],cache.truth[i]));baseline.append(rank(base[offset:end],cache.truth[i]));offset=end
    return dict(ids=ids,ranks=np.array(ranks,np.int64),baseline_ranks=np.array(baseline,np.int64),scores=scores,base_scores=base,residual=residual)

def objective(model,batch,base,valid):
    residual=model(batch).reshape(base.shape);target=torch.zeros(len(base),device=base.device,dtype=torch.long)
    combined=(base+residual).masked_fill(~valid,-1e4)
    local=residual.masked_fill(~valid,-1e4)
    return F.cross_entropy(combined,target)+.25*F.cross_entropy(local,target)+.001*residual[valid].square().mean()

def step(model,opt,cache,ids,arm):
    model.train();opt.zero_grad(set_to_none=True);b,base,valid=cache.training_batch(ids,arm)
    loss=objective(model,b,base,valid)
    if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss; preserve checkpoint and stop')
    loss.backward();norm=nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    opt.step();return float(loss.detach()),float(norm)

def snapshot(model,opt,rng,state,cache):
    return dict(model=model.state_dict(),optimizer=opt.state_dict(),rng=copy.deepcopy(rng.bit_generator.state),
        torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(cache.device),state=copy.deepcopy(state),
        kernel_sha256=sha(__file__),seed=cache.seed)

def fit(cache,arm,epochs,deadline):
    seed=cache.seed;name=f'{arm}_{seed}';seed_all(seed+100);rng=np.random.default_rng(seed+100)
    model=Head().to(cache.device);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    state=dict(epoch=1,cursor=0,order=None,steps=0,loss_sum=0.,loss_n=0,history=[],best=-1.,best_epoch=0,bad=0)
    last=OUT/f'last_{name}.pt'
    if last.exists():
        ck=torch.load(last,map_location=cache.device,weights_only=False)
        assert ck['kernel_sha256']==sha(__file__) and ck['seed']==seed
        model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);rng.bit_generator.state=ck['rng']
        torch.set_rng_state(ck['torch_rng'].cpu());torch.cuda.set_rng_state(ck['cuda_rng'].cpu(),cache.device);state=ck['state'];del ck
    def keep():checkpoint(last,snapshot(model,opt,rng,state,cache))
    while state['epoch']<=epochs:
        ep=state['epoch'];t=time.monotonic()
        if state['order'] is None:
            state['order']=rng.permutation(cache.train_ids);state['cursor']=0;state['loss_sum']=0.;state['loss_n']=0
        while state['cursor']<len(state['order']):
            if time.time()>deadline:keep();raise RuntimeError('Training deadline; incomplete comparison preserved')
            ids=state['order'][state['cursor']:state['cursor']+BATCH]
            # Constant LR makes early stopping/continuation interpretable across caps.
            try:loss,norm=step(model,opt,cache,ids,arm)
            except Exception as exc:
                checkpoint(OUT/f'failure_context_{name}.pt',dict(indices=ids,error=str(exc),checkpoint=snapshot(model,opt,rng,state,cache)))
                raise
            state['cursor']+=len(ids);state['steps']+=1;state['loss_sum']+=loss;state['loss_n']+=1
            if state['steps']%250==0:
                keep();log(f'TRAIN {name} epoch{ep} {state["cursor"]}/{len(state["order"])} loss{state["loss_sum"]/state["loss_n"]:.5f}')
        result=predict(model,cache,cache.splits['validation'],arm);metric=float(rr(result['ranks']).mean())
        if metric>state['best']+1e-12:
            state['best']=metric;state['best_epoch']=ep;state['bad']=0
            checkpoint(OUT/f'model_{name}.pt',dict(state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},
                arm=arm,seed=seed,epoch=ep,kernel_sha256=sha(__file__)))
        else:state['bad']+=1
        row=dict(epoch=ep,loss=state['loss_sum']/state['loss_n'],validation_mrr25=metric,
            frozen_validation_mrr25=float(rr(result['baseline_ranks']).mean()),seconds=time.monotonic()-t)
        state['history'].append(row);save(f'history_{name}.json',state['history']);log('EPOCH '+name+' '+json.dumps(row))
        state['epoch']+=1;state['order']=None;state['cursor']=0;keep()
        if ep>=5 and state['bad']>=4:break
    selection=dict(arm=arm,seed=seed,best_epoch=state['best_epoch'],validation_mrr25=state['best'],epochs_run=len(state['history']),
        training_queries=len(cache.train_ids),finished_unix=time.time())
    save(f'selection_{name}.json',selection);del model,opt;torch.cuda.empty_cache()

def probe(config,deadline,workers):
    torch.set_num_threads(2);torch.cuda.set_device(0);device=torch.device('cuda',0)
    preflight(device);build_cache(config,SEEDS[0],device,deadline);cache=Cache(config,SEEDS[0],device)
    measured={}
    for arm in ARMS:
        seed_all(8700);model=Head().to(device);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
        ids=cache.train_ids[:BATCH]
        for _ in range(2):step(model,opt,cache,ids,arm)
        torch.cuda.synchronize();t=time.monotonic()
        for _ in range(6):step(model,opt,cache,ids,arm)
        torch.cuda.synchronize();seconds=(time.monotonic()-t)/6
        t=time.monotonic();predict(model,cache,cache.splits['validation'],arm);torch.cuda.synchronize();validation=time.monotonic()-t
        measured[arm]=dict(step_seconds=seconds,validation_seconds=validation,
            epoch_seconds=1.35*(math.ceil(len(cache.train_ids)/BATCH)*seconds+validation))
        del model,opt;torch.cuda.empty_cache()
    worst=max(v['epoch_seconds'] for v in measured.values());waves=math.ceil(len(SEEDS)/workers)
    cache_time=read(OUT/f'cache_audit_{SEEDS[0]}.json')['elapsed_seconds']
    epochs=min(24,int((deadline-time.time()-900-waves*cache_time)/(waves*len(ARMS)*worst)))
    assert epochs>=3,('Insufficient useful matched training within budget',epochs)
    result=dict(status='PASS',workers=workers,measurements=measured,max_epochs=epochs,models=9,
        estimated_upper_remaining_seconds=waves*(len(ARMS)*epochs*worst+cache_time)+300,
        hard_timeout_seconds=10800,deadline_unix=deadline)
    save('resource_plan.json',result);log('RESOURCE PLAN '+json.dumps(result))

def training_worker(config,gpu,tasks,epochs,deadline):
    torch.set_num_threads(2);torch.cuda.set_device(gpu);device=torch.device('cuda',gpu)
    while True:
        seed=tasks.get()
        if seed is None:return
        try:
            build_cache(config,seed,device,deadline);cache=Cache(config,seed,device)
            for arm in ARMS:fit(cache,arm,epochs,deadline)
            del cache;torch.cuda.empty_cache()
        except Exception as exc:
            save(f'failure_seed_{seed}.json',dict(error=repr(exc),traceback=traceback.format_exc()));raise

def evaluation_worker(config,gpu,seeds):
    torch.set_num_threads(2);torch.cuda.set_device(gpu);device=torch.device('cuda',gpu)
    for seed in seeds:
        cache=Cache(config,seed,device)
        ids=np.array([i for i,r in enumerate(cache.panel) if r['split'] not in ('train','validation')],np.int64)
        for arm in ARMS:
            model=Head().to(device);ck=torch.load(OUT/f'model_{arm}_{seed}.pt',map_location=device,weights_only=True)
            assert ck['kernel_sha256']==sha(__file__);model.load_state_dict(ck['state_dict'])
            result=predict(model,cache,ids,arm);np.savez_compressed(OUT/f'evaluation_{arm}_{seed}.npz',**result)
            log('EVALUATED '+arm+' '+str(seed));del model,ck
        del cache;torch.cuda.empty_cache()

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


def aggregate(config):
    panel=read(Path(config['r6'])/'panel.json');ids=None;ranked={a:[] for a in ('frozen',)+ARMS}
    for seed in SEEDS:
        base=None
        for arm in ARMS:
            with np.load(OUT/f'evaluation_{arm}_{seed}.npz') as a:
                if ids is None:ids=a['ids'].copy()
                else:np.testing.assert_array_equal(ids,a['ids'])
                if base is None:base=a['baseline_ranks'].copy()
                else:np.testing.assert_array_equal(base,a['baseline_ranks'])
                ranked[arm].append(a['ranks'].copy())
        ranked['frozen'].append(base)
    ranked={a:np.stack(v) for a,v in ranked.items()};values={a:rr(v) for a,v in ranked.items()}
    rows=[panel[i] for i in ids];source=np.array([r['source'] for r in rows]);enveda=source=='enveda-180'
    with np.load(Path(config['r6'])/'arrays.npz') as a:hard=a['hard'][ids]
    masks=dict(enveda=enveda,ood=~enveda,hard=hard,enveda_hard=enveda&hard)
    for s in sorted(set(source)):masks['source_'+s]=source==s
    panels={}
    for name,mask in masks.items():
        selected=[r for r,k in zip(rows,mask) if k];comparisons={}
        for arm,base in [('differential','coverage'),('differential','scrambled'),('differential','frozen'),('coverage','frozen')]:
            report=paired_interval(values[arm][:,mask]-values[base][:,mask],selected)
            report.update(top1_fixed_per_seed=(((ranked[arm][:,mask]==1)&(ranked[base][:,mask]!=1)).sum(1)).tolist(),
                top1_lost_per_seed=(((ranked[arm][:,mask]!=1)&(ranked[base][:,mask]==1)).sum(1)).tolist())
            comparisons[arm+'_minus_'+base]=report
        panels[name]=dict(n=int(mask.sum()),comparisons=comparisons,arms={a:dict(mrr25=float(v[:,mask].mean()),per_seed=v[:,mask].mean(1).tolist(),
            top1=float((ranked[a][:,mask]==1).mean()),recall25=float((ranked[a][:,mask]<=25).mean())) for a,v in values.items()})
    primary=panels['enveda']['comparisons']['differential_minus_coverage']
    gate=dict(primary_ci_positive=primary['ci95'][0]>0,three_seeds_positive=all(v>0 for v in primary['per_seed_delta']),
        frozen_ci_positive=panels['enveda']['comparisons']['differential_minus_frozen']['ci95'][0]>0,
        exceeds_scrambled=panels['enveda']['comparisons']['differential_minus_scrambled']['delta_mrr25']>0,
        other_sources_nondegrading=panels['ood']['comparisons']['differential_minus_frozen']['delta_mrr25']>=0)
    gate['prioritize_for_fresh_confirmation']=all(gate.values())
    result=dict(status='COMPLETE',experiment='R8-PHYSICAL-EVIDENCE',primary=primary,gate=gate,panels=panels,
        selection=[read(OUT/f'selection_{a}_{s}.json') for a in ARMS for s in SEEDS],kernel_sha256=sha(__file__),
        r8_manifest_sha256=sha(Path(config['r8'])/'r8_manifest.json'),r6_manifest_sha256=sha(Path(config['r6'])/'input_manifest.json'),
        exploratory_reused_test=True,independent_confirmation=False,oracle_formula=False,competition_submission=False,elapsed_seconds=time.monotonic()-START)
    save('metrics.json',result);save('evaluation_ids.json',rows);log('COMPLETE '+json.dumps(dict(primary=primary,gate=gate)))

def main():
    p=argparse.ArgumentParser();p.add_argument('--preflight-only',action='store_true');p.add_argument('--cpu',action='store_true');args=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if args.preflight_only:torch.set_num_threads(1);preflight(torch.device('cpu' if args.cpu else 'cuda'));return
    assert torch.cuda.is_available(),'GPU required';assert not (OUT/'metrics.json').exists(),'Already complete'
    root=Path('/kaggle/input');p8=next(p for p in root.rglob('r8_manifest.json') if read(p).get('experiment')=='R8-PHYSICAL-EVIDENCE');manifest=read(p8)
    for name,h in manifest['files'].items():assert sha(p8.parent/name)==h
    p6=next(p for p in root.rglob('input_manifest.json') if sha(p)==manifest['r6_manifest_sha256'])
    weights=next(p.parent for p in root.rglob('model_late_8601.pt') if sha(p)==manifest['weights']['model_late_8601.pt'])
    for name,h in manifest['weights'].items():assert sha(weights/name)==h
    config=dict(r6=str(p6.parent),r8=str(p8.parent),weights=str(weights),cache='/kaggle/temp/r8_cache')
    workers=min(2,torch.cuda.device_count());deadline=time.time()+9000
    save('run_identity.json',dict(kernel_sha256=sha(__file__),config=config,workers=workers,gpus=[torch.cuda.get_device_name(i) for i in range(workers)],started_unix=time.time(),deadline_unix=deadline))
    ctx=multiprocessing.get_context('spawn');job=ctx.Process(target=probe,args=(config,deadline,workers));job.start();job.join()
    if job.exitcode:raise RuntimeError('GPU preflight/benchmark failed')
    epochs=read(OUT/'resource_plan.json')['max_epochs'];tasks=ctx.Queue()
    for seed in SEEDS:tasks.put(seed)
    for _ in range(workers):tasks.put(None)
    jobs=[ctx.Process(target=training_worker,args=(config,i,tasks,epochs,deadline)) for i in range(workers)]
    for j in jobs:j.start()
    while any(j.is_alive() for j in jobs):
        if any(j.exitcode not in (None,0) for j in jobs) or time.time()>deadline+30:
            for j in jobs:
                if j.is_alive():j.terminate()
            for j in jobs:j.join()
            raise RuntimeError('Bounded comparison incomplete; checkpoints preserved')
        time.sleep(5)
    for j in jobs:j.join()
    assert all(j.exitcode==0 for j in jobs)
    assert all((OUT/f'selection_{a}_{s}.json').exists() for a in ARMS for s in SEEDS)
    save('training_complete.json',dict(models=9,test_evaluation_starts_now=True,updated_unix=time.time()))
    jobs=[ctx.Process(target=evaluation_worker,args=(config,i,SEEDS[i::workers])) for i in range(workers)]
    for j in jobs:j.start()
    for j in jobs:j.join()
    assert all(j.exitcode==0 for j in jobs)
    aggregate(config)
if __name__=='__main__':
    try:main()
    except Exception as exc:
        OUT.mkdir(parents=True,exist_ok=True);save('failure.json',dict(error=repr(exc),traceback=traceback.format_exc(),elapsed_seconds=time.monotonic()-START));raise
