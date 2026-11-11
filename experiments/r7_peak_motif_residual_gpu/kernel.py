"""R7 PEAK-MOTIF RESIDUAL. Preregistro 2026-10-30.

Hipótesis exploratoria: relacionar picos contextualizados con motivos que varían
entre estructuras de igual fórmula aporta más que usar solo resúmenes globales.
R4 cambió una pérdida auxiliar; R7 cambia la función de compatibilidad candidato-
espectro y conserva un encoder R6 congelado. No volver a entrenar R6 desde cero.

CONTROL Y COMPARACIÓN
Reusar dataset privado R6 y sus tres modelos late seleccionados por validación,
semillas8601/8602/8603, sin seleccionar la mejor semilla por test.
Encoder molecular/espectral R6 congelado; 3 parejas de cabezas nuevas:
global: atención de motivos sobre los CLS de cada adquisición, repetidos en los
mismos slots que los picos del otro brazo; misma máscara y capacidad.
peaks: atención de motivos sobre CLS y los ocho picos más intensos por vista,
con representaciones contextuales de las seis capas R6. Hasta cuatro vistas.
Ambos reciben también embeddings globales del espectro y candidato congelados.
Mismos parámetros, negativos, semillas y presupuesto. Control adicional R6 puro.

Cada candidato aporta hasta64 bits MorganR2 cuya presencia/ausencia más difiere
de la frecuencia entre estructuras del catálogo con la MISMA fórmula. Incluir
signo y magnitud, no solo motivos presentes. Descriptores calculados solo de
estructuras candidatas, sin conocer la fórmula verdadera de la consulta.
No interpretar atención como explicación causal ni predicción de fragmentación.

PROTECCIÓN DE FÓRMULAS
El módulo solo reordena candidatos DENTRO de su grupo de fórmula: conservar
exactamente las puntuaciones/posiciones asignadas a cada fórmula por R6, y
reasignarlas según base+residual dentro de cada grupo. No filtrar por fórmula
verdadera. Candidatos únicos en su grupo quedan sin cambio. Residual acotado±3.
Esto no puede resolver el fallo de fórmula externa visto en R6; es a propósito
un módulo para discriminar conectividad que pueda evaluarse después sobre otras bases.

ENTRENAMIENTO
Solo consultas trainR6 con al menos un rival de igual fórmula. Positivo y hasta16
negativos de igual fórmula con mayor score del encoder R6 congelado. Selección
de negativos solo train; no usar respuestas de evaluación para crear candidatos.
Loss CE(base+residual)+0.5CE(residual)+0.001media(residual²).
AdamW1e-3,weight_decay.01,batch32,clip1; FP32 en las cabezas, sin AMP en gradientes.
Hasta16épocas iguales por brazo según benchmark, mínimo3; earlystop4 trasmínimo5,
mejor época por MRR completo de las1000consultas valR6. Guardar modelo, optimizador,
orden/cursor, RNG y estado al menos cada250pasos y cadaépoca.
Dos T4, un worker porGPU; trabajo por semilla (extraer caché una vez y entrenar
ambas cabezas). Ninguna evaluación test antes de completar las seis cabezas.

DATOS Y ALCANCE
Train42998/val1000, catálogo263971, masa10ppm; misma procedencia y exclusiones R6.
Test diagnóstico R6: Enveda1000 y otras fuentes741. Ya se examinaron resultados
R6 en este panel: R7 es un piloto de desarrollo, NO confirmación independiente.
No se incorporan consultas test al entrenamiento; se requiere un panel nuevo
antes de adoptar el módulo o usarlo para justificar submission.
Solo datos oficiales, pesos propios R6, sin NIST ni molecule_id como predictor.

MÉTRICAS Y DECISIÓN
Primaria exploratoria: peaks-global MRR@25 en1000Enveda, tressemillas, bootstrap
2000por gruposconectadosde fórmula O scaffold. Medir también peaks-R6puro,
top1corregidos/destruidos, casos difíciles y otrasfuentes. Gate de priorización:
ICinferior>0 contra global ycontraR6, tressemillaspositivascontra global, y no
degradación media en externas. Incluso si pasa, NO declara solución robusta.
Guardar scores crudos, scores finales con protección, rangos e inventario de pesos.
Auditar invariancia a orden candidatos/picos, grupo de fórmula conservado, caso
residualcero, gradientes finitos, parámetros iguales y checkpoint restaurable.

OPERACIÓN
Notebook privado GPU Kaggle, estimación2–4h sujeta a benchmark, timeout21600s(6h).
Deadline de trabajo5h30 deja30min para evaluación. No relanzamiento automático.
Preparación localCPU1hilo yGPUlocaloculta. No submissions ni automatizaciones.

"""

"""R7 matched heads and formula-preserving ranking. Frozen R6 is a dependency."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(name,'2')
import argparse,copy,hashlib,importlib.util,json,math,multiprocessing,random,time,traceback
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ARMS=('global','peaks');SEEDS=(8601,8602,8603);BATCH=32;WIDTH=96
START=time.monotonic();OUT=Path(os.environ.get('CASMI_OUTPUT','/kaggle/working'))

def log(s):print(f'[{time.monotonic()-START:.1f}s] {s}',flush=True)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()
def save(name,value):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(p)
def checkpoint(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp');torch.save(value,tmp);tmp.replace(path)
def seed_all(seed):random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
def rr(r):return np.where(r<=25,1./r,0.)
def rank(s,t):return 1+int(np.sum(np.delete(s,t)>=s[t]-1e-6)) if t>=0 else 10**9

def protected_scores(base,residual,groups):
    """Keep each formula's score multiset unchanged; rerank only inside it."""
    result=base.copy()
    for group in np.unique(groups):
        ids=np.flatnonzero(groups==group)
        if len(ids)<2:continue
        before=ids[np.argsort(-base[ids],kind='stable')]
        after=ids[np.argsort(-(base[ids]+residual[ids]),kind='stable')]
        result[after]=base[before]
    return result

def load_r6(path):
    spec=importlib.util.spec_from_file_location('r6_dependency',Path(path)/'r6_frozen.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.context=nn.Sequential(nn.LayerNorm(384),nn.Linear(384,WIDTH))
        self.query=nn.Sequential(nn.LayerNorm(384),nn.Linear(384,WIDTH))
        self.molecule=nn.Sequential(nn.LayerNorm(384),nn.Linear(384,WIDTH))
        self.bit=nn.Embedding(2049,WIDTH,padding_idx=0)
        self.sign=nn.Embedding(3,WIDTH,padding_idx=0)
        self.magnitude=nn.Linear(1,WIDTH,bias=False)
        self.norm=nn.LayerNorm(WIDTH)
        self.attention=nn.MultiheadAttention(WIDTH,4,dropout=.1,batch_first=True)
        def scorer():return nn.Sequential(nn.Linear(WIDTH*4,128),nn.GELU(),nn.Dropout(.1),nn.Linear(128,1))
        self.local_score=scorer();self.global_score=scorer()
    def forward(self,b):
        inverse=b['inverse'];ctx=self.context(b['context'])[inverse]
        padding=~b['context_valid'][inverse]
        tokens=b['tokens'];weight=b['weights'];sign=torch.where(tokens>0,2,torch.where(tokens<0,1,0))
        motif=self.norm(self.bit(tokens.abs())+self.sign(sign)+self.magnitude(weight[:,:,None]))
        matched,_=self.attention(motif,ctx,ctx,key_padding_mask=padding,need_weights=False)
        feature=torch.cat([motif,matched,motif*matched,(motif-matched).abs()],dim=-1)
        local=(self.local_score(feature).squeeze(-1)*weight).sum(1)/weight.sum(1).clamp_min(1.)
        q=self.query(b['query'])[inverse];m=self.molecule(b['molecule'])
        global_feature=torch.cat([q,m,q*m,(q-m).abs()],dim=-1)
        return 3*torch.tanh((local+self.global_score(global_feature).squeeze(-1))/3)

def preflight(device):
    seed_all(8700);model=Head().to(device)
    b=dict(context=torch.randn(2,36,384,device=device),context_valid=torch.ones(2,36,device=device,dtype=torch.bool),
        query=torch.randn(2,384,device=device),molecule=torch.randn(6,384,device=device),
        tokens=torch.randint(-2048,2049,(6,64),device=device),weights=torch.rand(6,64,device=device),
        inverse=torch.tensor([0,0,0,1,1,1],device=device))
    b['context_valid'][:,32:]=False;model.eval()
    with torch.no_grad():
        initial=model(b);assert torch.isfinite(initial).all() and initial.abs().max()<=3
        change=dict(b,context=b['context'].flip(1),context_valid=b['context_valid'].flip(1))
        torch.testing.assert_close(model(change),initial,atol=2e-5,rtol=2e-5)
        change={k:(v.flip(0) if k in ('molecule','tokens','weights','inverse') else v) for k,v in b.items()}
        torch.testing.assert_close(model(change),initial.flip(0),atol=2e-5,rtol=2e-5)
        change=dict(b,tokens=b['tokens'].flip(1),weights=b['weights'].flip(1))
        torch.testing.assert_close(model(change),initial,atol=2e-5,rtol=2e-5)
        change=dict(b,context=torch.cat([b['context'],torch.randn(2,3,384,device=device)],1),
                    context_valid=F.pad(b['context_valid'],(0,3),value=False))
        torch.testing.assert_close(model(change),initial,atol=2e-5,rtol=2e-5)
    opt=torch.optim.AdamW(model.parameters(),lr=.001);model.train()
    def step(net,optimizer):
        optimizer.zero_grad(set_to_none=True);loss=F.cross_entropy(net(b).reshape(2,3),torch.zeros(2,device=device,dtype=torch.long))
        loss.backward();assert torch.isfinite(loss)
        assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
        nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);optimizer.step();return float(loss.detach())
    first=step(model,opt)
    path=OUT/'preflight_state.pt'
    checkpoint(path,dict(model=model.state_dict(),optimizer=opt.state_dict(),torch_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state(device) if device.type=='cuda' else None))
    expected_loss=step(model,opt);expected={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    other=Head().to(device);other_opt=torch.optim.AdamW(other.parameters(),lr=.001)
    state=torch.load(path,map_location=device,weights_only=True);other.load_state_dict(state['model']);other_opt.load_state_dict(state['optimizer'])
    torch.set_rng_state(state['torch_rng'].cpu())
    if device.type=='cuda':torch.cuda.set_rng_state(state['cuda_rng'].cpu(),device)
    repeated=step(other,other_opt)
    assert abs(repeated-expected_loss)<1e-4
    for k,v in other.state_dict().items():torch.testing.assert_close(v.cpu(),expected[k],atol=1e-4,rtol=1e-4)
    base=np.array([.5,.2,.7,.6,-.1],np.float32);group=np.array([0,1,0,1,2])
    np.testing.assert_array_equal(protected_scores(base,np.zeros(5),group),base)
    changed=protected_scores(base,np.array([1,2,-1,-2,3]),group)
    for g in np.unique(group):np.testing.assert_array_equal(np.sort(base[group==g]),np.sort(changed[group==g]))
    order=np.array([4,2,1,3,0])
    np.testing.assert_array_equal(protected_scores(base[order],np.array([1,2,-1,-2,3])[order],group[order]),changed[order])
    assert changed[4]==base[4]
    path.unlink()
    result=dict(status='PASS',device=str(device),parameters=sum(p.numel() for p in model.parameters()),first_loss=first,
        resume_next_loss_delta=abs(repeated-expected_loss),checks=['pair_order','peak_order','motif_order','masked_padding',
        'finite_gradient','exact_optimizer_rng_resume','zero_residual','formula_score_multiset','singleton_unchanged'])
    save('preflight_'+str(device).replace(':','_')+'.json',result);log('PREFLIGHT '+json.dumps(result))
    del model,other,opt,other_opt,state,expected
    if device.type=='cuda':torch.cuda.empty_cache()

class Cache:
    def __init__(self,config,seed,device):
        self.config=config;self.device=device;self.seed=seed;self.path=Path(config['cache'])/str(seed)
        ready=read(self.path/'READY.json');assert ready['kernel_sha256']==sha(__file__)
        self.panel=read(Path(config['r6'])/'panel.json')
        with np.load(Path(config['r6'])/'arrays.npz') as a:
            self.offsets=a['offsets'];self.cids=a['cand_ids'];self.truth=a['truth'];self.query_mol=a['query_mol'];self.hard=a['hard']
        self.counts=np.diff(self.offsets)
        with np.load(Path(config['r7'])/'motifs.npz') as a:
            self.groups=a['formula_group'];self.tokens=torch.tensor(a['tokens'].astype(np.int64),device=device)
            self.weights=torch.tensor(a['weights'].astype(np.float32),device=device)
        self.context=np.load(self.path/'context.npy',mmap_mode='r');self.context_valid=np.load(self.path/'context_valid.npy',mmap_mode='r')
        self.q=np.load(self.path/'query.npy',mmap_mode='r')
        self.mol=torch.tensor(np.load(self.path/'molecule.npy'),device=device)
        self.base=np.load(self.path/'base.npy',mmap_mode='r')
        self.splits={s:np.array([i for i,r in enumerate(self.panel) if r['split']==s],np.int64) for s in sorted({r['split'] for r in self.panel})}
        self.train_rows=np.full((len(self.panel),17),-1,np.int64)
        for i in self.splits['train']:
            t=int(self.truth[i])
            if t<0:continue
            lo,hi=self.offsets[i:i+2];rows=np.arange(lo,hi);mids=self.cids[rows]
            keep=(self.groups[mids]==self.groups[self.query_mol[i]])&(rows!=lo+t)
            negatives=rows[keep];negatives=negatives[np.argsort(-self.base[negatives],kind='stable')][:16]
            if not len(negatives):continue
            self.train_rows[i,:len(negatives)+1]=np.r_[lo+t,negatives]
        self.train_ids=self.splits['train'][self.train_rows[self.splits['train'],1]>=0]
        assert len(self.train_ids)>=10000
    def batch(self,qids,mids,arm):
        unique,inverse=np.unique(qids,return_inverse=True)
        x=np.array(self.context[unique],dtype=np.float32).reshape(len(unique),4,9,384)
        if arm=='global':x=np.repeat(x[:,:,:1,:],9,axis=2)
        def t(v,dtype=None):return torch.as_tensor(v,device=self.device,dtype=dtype)
        mid=t(mids,torch.long)
        return dict(context=t(x.reshape(len(unique),36,384)),context_valid=t(np.array(self.context_valid[unique]),torch.bool),
            query=t(np.array(self.q[unique])),molecule=self.mol[mid],tokens=self.tokens[mid],weights=self.weights[mid],inverse=t(inverse,torch.long))
    def training_batch(self,ids,arm):
        rows=self.train_rows[ids];valid=rows>=0;safe=np.where(valid,rows,rows[:,:1])
        qids=np.repeat(ids,17);mids=self.cids[safe.ravel()]
        batch=self.batch(qids,mids,arm)
        return batch,torch.tensor(np.array(self.base[safe]),device=self.device),torch.tensor(valid,device=self.device)

def objective(model,batch,base,valid):
    residual=model(batch).reshape(base.shape);target=torch.zeros(len(base),device=base.device,dtype=torch.long)
    combined=(base+residual).masked_fill(~valid,-1e4)
    local=residual.masked_fill(~valid,-1e4)
    return F.cross_entropy(combined,target)+.5*F.cross_entropy(local,target)+.001*residual[valid].square().mean()

def step(model,opt,cache,ids,arm):
    model.train();opt.zero_grad(set_to_none=True);b,base,valid=cache.training_batch(ids,arm)
    loss=objective(model,b,base,valid)
    if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss; preserve checkpoint and stop')
    loss.backward();norm=nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    opt.step();return float(loss.detach()),float(norm)

@torch.inference_mode()
def predict(model,cache,ids,arm):
    model.eval();flat=np.concatenate([np.arange(cache.offsets[i],cache.offsets[i+1]) for i in ids])
    qids=np.repeat(ids,cache.counts[ids]);raw=np.empty(len(flat),np.float32)
    for start in range(0,len(flat),256):
        rows=flat[start:start+256];b=cache.batch(qids[start:start+256],cache.cids[rows],arm)
        raw[start:start+256]=model(b).cpu().numpy()
    assert np.isfinite(raw).all() and np.max(np.abs(raw))<=3.00001
    base=np.array(cache.base[flat]);scores=np.empty_like(base);ranks=[];baseline=[];offset=0
    for i in ids:
        end=offset+cache.counts[i];g=cache.groups[cache.cids[flat[offset:end]]]
        scores[offset:end]=protected_scores(base[offset:end],raw[offset:end],g)
        ranks.append(rank(scores[offset:end],cache.truth[i]));baseline.append(rank(base[offset:end],cache.truth[i]));offset=end
    return dict(ids=ids,ranks=np.array(ranks,np.int64),baseline_ranks=np.array(baseline,np.int64),
                scores=scores,base_scores=base,residual=raw)

"""Build frozen representations once per seed, then train bounded paired heads."""
@torch.inference_mode()
def encode_spectrum_tokens(encoder,peaks,metadata,view_valid):
    device=peaks.device;b,v,p,_=peaks.shape;x=peaks.reshape(b*v,p,6)
    with torch.autocast(device_type=device.type,enabled=False):
        phase=x.float()[:,:,[0,4],None]*1000*encoder.frequencies*(2*math.pi)
        enriched=torch.cat([x.float(),phase.sin().flatten(2),phase.cos().flatten(2)],-1)
    with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=='cuda'):
        condition=encoder.metadata(metadata.reshape(b*v,11))
        h=torch.cat([condition[:,None,:],encoder.peak(enriched)+condition[:,None,:]],1)
        padding=torch.cat([torch.zeros(b*v,1,device=device,dtype=torch.bool),x[:,:,2]<=0],1)
        for layer in encoder.layers:h=layer(h,src_key_padding_mask=padding)
        h=encoder.norm(h)
    cls=h[:,0].reshape(b,v,384)
    pooled=(cls*view_valid[:,:,None]).sum(1)/view_valid.sum(1).clamp_min(1)[:,None]
    q=F.normalize(pooled.float(),dim=-1)
    top=torch.topk(x[:,:,2],k=8,dim=1,sorted=True).indices
    selected=h.gather(1,(top+1)[:,:,None].expand(-1,-1,384))
    tokens=torch.cat([h[:,:1],selected],1).reshape(b,v,9,384)
    usable=torch.cat([torch.ones(b*v,1,device=device,dtype=torch.bool),x[:,:,2].gather(1,top)>0],1).reshape(b,v,9)&view_valid[:,:,None]
    return q,tokens.reshape(b,36,384),usable.reshape(b,36)

@torch.inference_mode()
def build_cache(config,seed,device,deadline):
    path=Path(config['cache'])/str(seed);path.mkdir(parents=True,exist_ok=True)
    if (path/'READY.json').exists():
        assert read(path/'READY.json')['kernel_sha256']==sha(__file__);return
    t=time.monotonic();r6=load_r6(config['r7']);data=r6.Data(config['r6'],device)
    manifest=read(Path(config['r7'])/'r7_manifest.json');weight_path=Path(config['weights'])/f'model_late_{seed}.pt'
    assert sha(weight_path)==manifest['weights'][weight_path.name]
    ck=torch.load(weight_path,map_location=device,weights_only=True)
    assert ck['kernel_sha256']==manifest['frozen_r6_kernel_sha256']
    seed_all(seed);model=r6.Model('late').to(device);model.load_state_dict(ck['state_dict']);model.eval();del ck
    n=len(data.panel);m=data.n_mol
    contexts=np.lib.format.open_memmap(path/'context.npy',mode='w+',dtype=np.float16,shape=(n,36,384))
    valid=np.lib.format.open_memmap(path/'context_valid.npy',mode='w+',dtype=bool,shape=(n,36))
    queries=np.lib.format.open_memmap(path/'query.npy',mode='w+',dtype=np.float32,shape=(n,384))
    molecules=torch.zeros(m,384,device=device,dtype=torch.float32)
    unique=np.unique(data.a['cand_ids'])
    for start in range(0,len(unique),96):
        if time.time()>deadline:raise RuntimeError('Budget reached during molecular cache')
        mids=unique[start:start+96]
        with torch.autocast(device_type='cuda',dtype=torch.float16):molecules[mids]=model.molecules(data.fp[mids].float(),data.graphs(mids))
        if start%49920==0:log(f'CACHE {seed} molecules {start}/{len(unique)}')
    np.save(path/'molecule.npy',molecules.cpu().numpy())
    encoder=model.spectrum
    for start in range(0,n,16):
        if time.time()>deadline:raise RuntimeError('Budget reached during spectrum cache')
        ids=np.arange(start,min(n,start+16));peaks,metadata,view_valid=data.views(ids)
        q,tokens,usable=encode_spectrum_tokens(encoder,peaks,metadata,view_valid)
        queries[ids]=q.cpu().numpy();contexts[ids]=tokens.cpu().numpy();valid[ids]=usable.cpu().numpy()
        if start%4000==0:log(f'CACHE {seed} spectra {start}/{n}')
    contexts.flush();valid.flush();queries.flush()
    base=np.lib.format.open_memmap(path/'base.npy',mode='w+',dtype=np.float32,shape=(len(data.a['cand_ids']),))
    qgpu=torch.tensor(np.array(queries),device=device);qid=np.repeat(np.arange(n),data.counts)
    for start in range(0,len(base),4096):
        qi=torch.tensor(qid[start:start+4096],device=device)
        mi=torch.tensor(data.a['cand_ids'][start:start+4096],device=device,dtype=torch.long)
        base[start:start+4096]=((qgpu[qi]*molecules[mi]).sum(-1)/.07).cpu().numpy()
    base.flush();assert np.isfinite(base).all()
    # Test cache against original inference on training queries only.
    checkids=data.splits['train'][:4];direct=r6.predict(model,data,checkids)['multi'][1]
    flat=np.concatenate([np.arange(data.offsets[i],data.offsets[i+1]) for i in checkids])
    error=float(np.max(np.abs(direct-base[flat])))
    assert error<.03,('Frozen cache differs from R6 inference',error)
    ready=dict(status='COMPLETE',seed=seed,kernel_sha256=sha(__file__),frozen_checkpoint_sha256=sha(weight_path),
        training_only_inference_max_abs_error=error,queries=n,molecules=m,elapsed_seconds=time.monotonic()-t)
    (path/'READY.json').write_text(json.dumps(ready,indent=2),encoding='utf-8');save(f'cache_audit_{seed}.json',ready)
    log('CACHE COMPLETE '+json.dumps(ready))
    del data,model,molecules,qgpu,contexts,valid,queries,base
    torch.cuda.empty_cache()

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
    epochs=min(16,int((deadline-time.time()-900-waves*cache_time)/(waves*len(ARMS)*worst)))
    assert epochs>=3,('Insufficient useful matched training within budget',epochs)
    result=dict(status='PASS',workers=workers,measurements=measured,max_epochs=epochs,models=6,
        estimated_upper_remaining_seconds=waves*(len(ARMS)*epochs*worst+cache_time)+300,
        hard_timeout_seconds=21600,deadline_unix=deadline)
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


"""Exploratory held-out evaluation, no test-based selection or deployment."""
def aggregate(config):
    panel=read(Path(config['r6'])/'panel.json')
    ids=None;values={a:[] for a in ('frozen','global','peaks')};ranked={a:[] for a in values}
    with np.load(Path(config['r6'])/'arrays.npz') as a:hard=a['hard']
    for seed in SEEDS:
        base_ranks=None
        for arm in ARMS:
            with np.load(OUT/f'evaluation_{arm}_{seed}.npz') as a:
                if ids is None:ids=a['ids'].copy()
                else:np.testing.assert_array_equal(ids,a['ids'])
                if base_ranks is None:base_ranks=a['baseline_ranks'].copy()
                else:np.testing.assert_array_equal(base_ranks,a['baseline_ranks'])
                ranked[arm].append(a['ranks'].copy());values[arm].append(rr(a['ranks']))
        ranked['frozen'].append(base_ranks);values['frozen'].append(rr(base_ranks))
    values={a:np.stack(v) for a,v in values.items()};ranked={a:np.stack(v) for a,v in ranked.items()}
    rows=[panel[i] for i in ids];source=np.array([r['source'] for r in rows]);enveda=np.array([r['split']=='evaluation' for r in rows])
    masks=dict(enveda_new=enveda,ood_all=~enveda,hard=hard[ids],enveda_hard=enveda&hard[ids])
    for s in sorted(set(source)):masks['source_'+s]=source==s
    panels={}
    for name,mask in masks.items():
        if not mask.any():continue
        selected=[r for r,m in zip(rows,mask) if m];arms={};comparisons={}
        for arm in values:
            v=values[arm][:,mask];r=ranked[arm][:,mask]
            arms[arm]=dict(mrr25=float(v.mean()),per_seed=v.mean(1).tolist(),top1=float((r==1).mean()),recall25=float((r<=25).mean()))
        for arm,base in [('peaks','global'),('peaks','frozen'),('global','frozen')]:
            comparison=paired_interval(values[arm][:,mask]-values[base][:,mask],selected)
            comparison.update(top1_fixed_per_seed=(((ranked[arm][:,mask]==1)&(ranked[base][:,mask]!=1)).sum(1)).tolist(),
                top1_lost_per_seed=(((ranked[arm][:,mask]!=1)&(ranked[base][:,mask]==1)).sum(1)).tolist())
            comparisons[arm+'_minus_'+base]=comparison
        panels[name]=dict(n=int(mask.sum()),arms=arms,comparisons=comparisons)
    primary=panels['enveda_new']['comparisons']['peaks_minus_global']
    gate=dict(primary_ci_positive=primary['ci95'][0]>0,three_seeds_positive=all(x>0 for x in primary['per_seed_delta']),
        frozen_ci_positive=panels['enveda_new']['comparisons']['peaks_minus_frozen']['ci95'][0]>0,
        other_sources_nondegrading=panels['ood_all']['comparisons']['peaks_minus_frozen']['delta_mrr25']>=0)
    gate['prioritize_for_fresh_confirmation']=all(gate.values())
    result=dict(status='COMPLETE',experiment='R7-PEAK-MOTIF-RESIDUAL',primary=primary,gate=gate,panels=panels,
        selection=[read(OUT/f'selection_{a}_{s}.json') for a in ARMS for s in SEEDS],
        kernel_sha256=sha(__file__),r7_manifest_sha256=sha(Path(config['r7'])/'r7_manifest.json'),
        r6_manifest_sha256=sha(Path(config['r6'])/'input_manifest.json'),
        exploratory_reused_test=True,independent_confirmation=False,oracle_formula=False,competition_submission=False,
        limitations=['Previously inspected R6 evaluation panel','Not a leaderboard estimate','No multiplicity correction for secondary comparisons',
            'Frozen backbone trained on the same training queries as heads, not OOF stacking','Cannot repair cross-formula ordering'],
        elapsed_seconds=time.monotonic()-START)
    save('metrics.json',result);save('evaluation_ids.json',rows);log('COMPLETE '+json.dumps(dict(primary=primary,gate=gate)))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--preflight-only',action='store_true');args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.preflight_only:
        torch.set_num_threads(1);preflight(torch.device('cpu'));return
    if not torch.cuda.is_available():raise RuntimeError('GPU required; refuse CPU fallback')
    if (OUT/'metrics.json').exists():raise RuntimeError('Already complete; refuse duplicate run')
    root=Path('/kaggle/input')
    p7=next(p for p in root.rglob('r7_manifest.json') if read(p).get('experiment')=='R7-PEAK-MOTIF-RESIDUAL')
    p6=next(p for p in root.rglob('input_manifest.json') if read(p).get('experiment')=='R6-MULTIVIEW-TRANSFER')
    manifest=read(p7)
    assert sha(p6)==manifest['r6_input_manifest_sha256']
    for name,h in manifest['files'].items():assert sha(p7.parent/name)==h,name
    weights=next(p.parent for p in root.rglob('model_late_8601.pt') if sha(p)==manifest['weights']['model_late_8601.pt'])
    for name,h in manifest['weights'].items():assert sha(weights/name)==h,name
    config=dict(r6=str(p6.parent),r7=str(p7.parent),weights=str(weights),cache='/kaggle/temp/casmi_r7_cache')
    Path(config['cache']).mkdir(parents=True,exist_ok=True)
    import shutil
    assert shutil.disk_usage(config['cache']).free>8*1024**3,'Need 8 GiB free for three frozen feature caches'
    workers=min(2,torch.cuda.device_count());deadline=time.time()+19800
    save('run_identity.json',dict(kernel_sha256=sha(__file__),config=config,gpus=[torch.cuda.get_device_name(i) for i in range(workers)],
        started_unix=time.time(),deadline_unix=deadline,workers=workers,torch_version=torch.__version__,numpy_version=np.__version__))
    ctx=multiprocessing.get_context('spawn')
    process=ctx.Process(target=probe,args=(config,deadline,workers));process.start();process.join()
    if process.exitcode:raise RuntimeError('Preflight or benchmark failed; no full training')
    epochs=read(OUT/'resource_plan.json')['max_epochs'];tasks=ctx.Queue()
    for seed in SEEDS:tasks.put(seed)
    for _ in range(workers):tasks.put(None)
    processes=[ctx.Process(target=training_worker,args=(config,i,tasks,epochs,deadline)) for i in range(workers)]
    for p in processes:p.start()
    while any(p.is_alive() for p in processes):
        if any(p.exitcode not in (None,0) for p in processes) or time.time()>deadline+30:
            for p in processes:
                if p.is_alive():p.terminate()
            for p in processes:p.join()
            raise RuntimeError('Bounded training failed/incomplete; checkpoints preserved, no automatic relaunch')
        time.sleep(5)
    for p in processes:p.join()
    if any(p.exitcode for p in processes):raise RuntimeError('Training worker failed')
    assert all((OUT/f'selection_{a}_{s}.json').exists() for a in ARMS for s in SEEDS)
    save('training_complete.json',dict(models=6,test_evaluation_starts_now=True,updated_unix=time.time()))
    processes=[ctx.Process(target=evaluation_worker,args=(config,i,SEEDS[i::workers])) for i in range(workers)]
    for p in processes:p.start()
    for p in processes:p.join()
    if any(p.exitcode for p in processes):raise RuntimeError('Evaluation failed; weights retained')
    aggregate(config)

if __name__=='__main__':
    try:main()
    except Exception as exc:
        OUT.mkdir(parents=True,exist_ok=True);save('failure.json',dict(error=repr(exc),traceback=traceback.format_exc(),elapsed_seconds=time.monotonic()-START));raise
