"""R6-MULTIVIEW-TRANSFER. Preregistro 2026-10-29.
Autorizacion: Arturo permite notebooks pesados de aproximadamente10horas.
Objetivo: aprender evidencia quimica transferible entre adquisiciones, no alargar
por si mismo un piloto que ya sobreajusta. Presupuesto max10hKaggle, no submissions.

DATOS Y FUENTES
Solo train.parquet oficial y clave quimica del scorer ya auditada. Sin NIST,
pesos externos, test oculto ni molecule_id como predictor. Catalogo de estructuras
neutras conectadas150..750Da,8..55atomospesados,<=65enlaces. Hasta100000moleculas
Enveda180train,1000val,1000testEnveda nuevos y hasta250porfuente GNPS/MassBank/RIKEN.
Las consultas test excluyen TODAS las identidades de consultas de E1/E01/R1/R1B/
R2/R3, incluyendo antiguostrain. Test fuentes distintas: nunca entrenar en esas
fuentes. Excluir de train identidades,formulas yscaffolds de TODOSlosheldouts,
en cualquier biblioteca. Validacion Enveda separada igualmente. El catalogo
estructural puede contener candidatosheldout, sus espectros no entran a train.
Primaria por fuentes independientes solo si hay>=2fuentes con>=50consultas
multivista y>=150totalmultivista. Si no alcanza, no lanzar tanda larga con esa
pretension. Train minimo40000identidades; informar cantidad real antes de lanzar.

Cada consulta conserva hasta4adquisiciones diversas: priorizar aductos distintos
y despues extremos deenergia entre registros de buena calidad. Aductos H+,H-,Na+,
NH4+,todosmonocarga. Precursor respecto a estructura<=10ppm;>=5picos utiles por
vista. No exigir energia individual: medias/rangos solo con unidad eV, marca
explicita energia desconocida omezclada. Nunca asignar unaenergia individual a
cada pico de un espectro mezclado. Fuente,instrumento eidentificadores solo para
auditoria, NO inputs delmodelo. No usar base_peak_intensity como señal absoluta.
Picos: hasta128,vista independiente. Masaoriginal e intensidad conservadasFP32.

RECUPERACION Y NEGATIVOS
Pool de candidatos por masa neutra inferida del precursor yaducto, ventana10ppm,
catalogo completo elegible. NO suministrar formula verdadera al ranker ni forzar
la respuesta en la evaluacion. Reportar coberturapool y consultas sin respuesta.
Limite de representatividad: catalogo train(~200k), no catalogo comunitario18M.
Seleccion de consultas por hash y estratos de tamañopool, no performance.
En train, hasta16negativos cercanos porMorgan delpool de masa, mas negativos
globales dentro delminibatch. La formula sirve para auditoria/aislamiento.

MODELOS (MISMA CAPACIDAD)
Transformer espectral dim384,6capas,8cabezas,FF768. M/z yperdidasneutras con
Fourier multiescala calculadoFP32 antes deAMP. Encoder molecular hibrido Morgan
2048 +GINE6capas,dim384. Puntua compatibilidad coseno, sin scorefisicoR1 aqui.
Tresbrazos: late (vistas independientes ypromedio), joint (3capasindividuales,
3conjuntas), consistent (joint +losscontrastiva entre dosvistas de lamisma
identidad). Todos reciben los mismos datos ymetadatos. Mismas semillas ynegativos.
Train dosvistas al azar de lasdisponibles; evaluar todas lasvistas hasta4.
AuxiliarFP0.1,rankinglocal1,rankingglobal0.5; consistencia0.1 solo enconsistent,
converdaderospareados ynegativos de otrasidentidades. Control singleview de cada
modelo en evaluacion permite medir aporte multivista, sin cambiar modelos.

Tressemillas8601/8602/8603,9modelos. SiKaggle asigna2T4, ejecutar dos modelos
independientes simultaneamente, unworker porGPU. Cada modelo usa1GPU, no se duplica
la misma semilla/brazo. Benchmark previo de las3arquitecturas fija maximo uniforme
de epocas dentro de9h30mcomputo+30mguardado. Max30epocas,min4; parada temprana
paciencia5 trasmin6 porMRRval, nunca por test. AdamW3e-4,wd.01,batch32,clip1.
Scheduler coseno ywarmup primer5%pasos. Elegir mejorcheckpoint porval.

ESTABILIDAD
Preflight CPU yCUDA, gradientes, invariancia pico/candidato/vista, scoring,
checkpoint/resume deloptimizador,scaler,RNG yorden deminibatches. Manejaroverflow
AMP con skip/backoff; registrarbatch,escala,conteos; parar tras3consecutivos o
lossnofinita. Guardar estado completo cadaepoca ycada500pasos, atomicamente.
No reintentar corridas completas automaticamente. Limite global real36000s.

METRICAS
Primaria: consistent-late MRR@25 sobre consultas multivista de fuentes OOD,
promedio primero porfuente, despues porsemilla; IC95bootstrap2000 agrupado por
formula Oscaffold y estratificado por fuente. Si grupos cruzanfuentes, conservar
dependencia con pesosbootstrap comunes para elgrupo. Test solo tras terminar9.
Secundarias joint-late,consistent-joint,Envedanuevo,aducto/polaridad,solo1vista,
isomerosdificiles,Top1,Recall25,coberturacandidatos,estratos tamaño depool.
Gate: ICprimarioinferior>0,signopositivo3semillas,no degradacion Enveda,superar
late en>=2fuentes. NointerpretarMRRcomoLB ni sustituto de pipelinecompleto.
Resultado negativo se conserva; no extender horas por tenercupo disponible.

OPERACION
PreparacionlocalCPU1hilo,GPUlocaloculta. Dataset/notebookprivados. Estimacion
preparacion25-40min,entrenamiento8-10h sujeta albenchmark yearlystop. No detener
R4/R5 sanos para liberarcapacidad. No reactivar automatizaciones antiguas.

"""
"""Data, molecular/spectral encoders and mass-pool inference for R6."""
import os
os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('MKL_NUM_THREADS','2');os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import argparse,copy,hashlib,json,math,multiprocessing,queue,random,time,traceback
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
DIM=384;BATCH=32;ARMS=('late','joint','consistent');SEEDS=(8601,8602,8603)
START=time.monotonic();OUT=Path(os.environ.get('CASMI_OUTPUT','/kaggle/working'))

def log(s):print(f'[{time.monotonic()-START:.1f}s] {s}',flush=True)
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for part in iter(lambda:f.read(8*1024*1024),b''):h.update(part)
    return h.hexdigest()
def save(name,value):
    path=OUT/name;tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(path)
def seed_all(seed):random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
def rr(r):return np.where(r<=25,1./r,0.)
def checkpoint_save(path,value):
    path=Path(path);temporary=path.with_suffix('.tmp');torch.save(value,temporary);temporary.replace(path)

class Data:
    def __init__(self,path,device):
        self.path=Path(path);self.device=torch.device(device)
        self.manifest=json.loads((self.path/'input_manifest.json').read_text())
        assert self.manifest['experiment']=='R6-MULTIVIEW-TRANSFER'
        for name,value in self.manifest['files'].items():assert sha(self.path/name)==value,name
        self.panel=json.loads((self.path/'panel.json').read_text())
        with np.load(self.path/'arrays.npz') as a:self.a={k:a[k] for k in a.files}
        self.splits={s:np.array([i for i,r in enumerate(self.panel) if r['split']==s],np.int64) for s in sorted({r['split'] for r in self.panel})}
        self.offsets=self.a['offsets'];self.counts=np.diff(self.offsets);self.truth=self.a['truth'];self.query_mol=self.a['query_mol']
        assert self.offsets.dtype==self.truth.dtype==np.int64
        assert self.a['spectra'].dtype==np.float32 and np.isfinite(self.a['spectra']).all()
        assert np.isfinite(self.a['metadata']).all() and self.a['view_valid'].any(1).all()
        assert (self.a['view_valid'][self.splits['train']].sum(1)>=2).all()
        assert len(set(self.query_mol))==len(self.panel)
        for s in self.splits:
            if s=='train':continue
            for field in ('key','formula','scaffold'):
                assert not {r[field] for r in self.panel if r['split']=='train'}&{r[field] for r in self.panel if r['split']==s},(s,field)
        unpacked=np.unpackbits(self.a['fp_bits'],axis=1);self.n_mol=len(unpacked)
        self.fp=torch.tensor(unpacked,device=self.device,dtype=torch.float16)
        freq=unpacked[self.query_mol[self.splits['train']]].sum(0,dtype=np.float64)
        self.pos_weight=torch.tensor(np.clip((len(self.splits['train'])-freq)/(freq+1),1,20),device=self.device,dtype=torch.float32)
        del unpacked
        assert self.offsets[-1]==len(self.a['cand_ids']) and (self.truth>=-1).all() and (self.truth<self.counts).all()

    def graphs(self,ids):
        ni=[];ei=[];src=[];dst=[];members=[];base=0;no,eo=self.a['node_offsets'],self.a['edge_offsets']
        for j,i in enumerate(ids):
            na,nb=no[i:i+2];ea,eb=eo[i:i+2];n=int(nb-na)
            ni.append(np.arange(na,nb));ei.append(np.arange(ea,eb));src.append(self.a['edge_src'][ea:eb].astype(np.int64)+base)
            dst.append(self.a['edge_dst'][ea:eb].astype(np.int64)+base);members.append(np.full(n,j,np.int64));base+=n
        ni=np.concatenate(ni);ei=np.concatenate(ei)
        def t(v):return torch.tensor(v,device=self.device,dtype=torch.long)
        return dict(nodes=t(self.a['nodes'][ni]),edge=t(self.a['edge_attr'][ei]),src=t(np.concatenate(src)),dst=t(np.concatenate(dst)),member=t(np.concatenate(members)),n_graphs=len(ids))

    def views(self,ids,rng=None,single=False):
        if rng is None and not single:
            p=self.a['spectra'][ids];m=self.a['metadata'][ids];v=self.a['view_valid'][ids]
        else:
            chosen=[]
            for i in ids:
                valid=np.flatnonzero(self.a['view_valid'][i]);chosen.append(valid[:1] if single else rng.choice(valid,2,replace=False))
            chosen=np.stack(chosen);p=self.a['spectra'][ids[:,None],chosen];m=self.a['metadata'][ids[:,None],chosen];v=np.ones(chosen.shape,bool)
        return tuple(torch.tensor(x,device=self.device) for x in (p,m,v))

    def training_batch(self,ids,rng):
        mids=np.c_[self.query_mol[ids],self.a['negative_ids'][ids]];valid=mids>=0
        mids=np.where(valid,mids,self.query_mol[ids,None]);unique,inverse=np.unique(mids,return_inverse=True)
        p,m,v=self.views(ids,rng=rng)
        return dict(peaks=p,meta=m,views=v,fp=self.fp[unique].float(),graphs=self.graphs(unique),
            inverse=torch.tensor(inverse.reshape(mids.shape),device=self.device,dtype=torch.long),
            valid=torch.tensor(valid,device=self.device),target_fp=self.fp[self.query_mol[ids]].float())

class SpectrumEncoder(nn.Module):
    def __init__(self,arm):
        super().__init__();self.arm=arm
        self.register_buffer('frequencies',torch.tensor([1.,2.,4.,8.,16.,32.,64.,128.]))
        self.peak=nn.Linear(38,DIM);self.metadata=nn.Linear(11,DIM)
        self.layers=nn.ModuleList([nn.TransformerEncoderLayer(DIM,8,768,dropout=.1,activation='gelu',batch_first=True,norm_first=True) for _ in range(6)])
        self.norm=nn.LayerNorm(DIM)
    def forward(self,peaks,metadata,valid_views):
        b,v,p,_=peaks.shape;m=metadata.reshape(b*v,11);x=peaks.reshape(b*v,p,6)
        # Mass phase is computed FP32; rounding normalized m/z to half would erase fine differences.
        with torch.autocast(device_type=peaks.device.type,enabled=False):
            phase=(x.float()[:,:,[0,4]]*1000.)[:,:,:,None]*self.frequencies* (2*math.pi)
            enriched=torch.cat([x.float(),phase.sin().flatten(2),phase.cos().flatten(2)],dim=-1)
        condition=self.metadata(m);h=torch.cat([condition[:,None,:],self.peak(enriched)+condition[:,None,:]],dim=1)
        padding=torch.cat([torch.zeros(b*v,1,device=x.device,dtype=torch.bool),x[:,:,2]<=0],dim=1)
        for layer in self.layers[:3]:h=layer(h,src_key_padding_mask=padding)
        individual=self.norm(h[:,0]).reshape(b,v,DIM)
        if self.arm=='late':
            for layer in self.layers[3:]:h=layer(h,src_key_padding_mask=padding)
            z=self.norm(h[:,0]).reshape(b,v,DIM)
        else:
            h=h.reshape(b,v*(p+1),DIM);padding=padding.reshape(b,v,p+1)
            padding=padding|(~valid_views[:,:,None]);padding=padding.reshape(b,v*(p+1))
            for layer in self.layers[3:]:h=layer(h,src_key_padding_mask=padding)
            z=self.norm(h[:,torch.arange(v,device=x.device)*(p+1)])
        pooled=(z*valid_views[:,:,None]).sum(1)/valid_views.sum(1).clamp_min(1)[:,None]
        return pooled,individual

class Model(nn.Module):
    def __init__(self,arm):
        super().__init__();self.arm=arm;self.spectrum=SpectrumEncoder(arm)
        self.fp=nn.Sequential(nn.Linear(2048,1536),nn.GELU(),nn.Dropout(.1),nn.Linear(1536,DIM),nn.LayerNorm(DIM))
        self.graph=GraphEncoder();self.merge=nn.Sequential(nn.Linear(DIM*2,DIM),nn.LayerNorm(DIM));self.aux=nn.Linear(DIM,2048)
    def molecules(self,fp,graphs):return F.normalize(self.merge(torch.cat([self.fp(fp),self.graph(graphs)],dim=-1)).float(),dim=-1)
    def forward(self,b):
        raw,views=self.spectrum(b['peaks'],b['meta'],b['views']);mol=self.molecules(b['fp'],b['graphs']);z=F.normalize(raw.float(),dim=-1)
        local=(z[:,None,:]*mol[b['inverse']]).sum(-1)/.07;global_scores=z@mol[b['inverse'][:,0]].T/.07
        return dict(local=local.masked_fill(~b['valid'],-1e4),global_scores=global_scores,aux=self.aux(raw),views=F.normalize(views.float(),dim=-1))

def objective(model,data,b,out):
    zeros=torch.zeros(len(b['peaks']),device=data.device,dtype=torch.long);labels=torch.arange(len(zeros),device=data.device)
    loss=F.cross_entropy(out['local'],zeros)+.5*F.cross_entropy(out['global_scores'],labels)
    loss=loss+.1*F.binary_cross_entropy_with_logits(out['aux'],b['target_fp'],pos_weight=data.pos_weight)
    if model.arm=='consistent':
        sim=out['views'][:,0]@out['views'][:,1].T/.1
        loss=loss+.05*(F.cross_entropy(sim,labels)+F.cross_entropy(sim.T,labels))
    return loss

@torch.inference_mode()
def predict(model,data,ids,include_single=False):
    model.eval();flat=np.concatenate([np.arange(data.offsets[i],data.offsets[i+1]) for i in ids])
    unique=np.unique(data.a['cand_ids'][flat]);embedded=torch.zeros(data.n_mol,DIM,device=data.device)
    amp=data.device.type=='cuda'
    for start in range(0,len(unique),96):
        mids=unique[start:start+96]
        with torch.autocast(device_type=data.device.type,dtype=torch.float16,enabled=amp):
            embedded[mids]=model.molecules(data.fp[mids].float(),data.graphs(mids))
    result={}
    for mode in ('multi','single') if include_single else ('multi',):
        zs=[]
        for start in range(0,len(ids),BATCH):
            part=ids[start:start+BATCH];p,m,v=data.views(part,single=mode=='single')
            with torch.autocast(device_type=data.device.type,dtype=torch.float16,enabled=amp):z,_=model.spectrum(p,m,v)
            zs.append(F.normalize(z.float(),dim=-1))
        zs=torch.cat(zs);qid=np.repeat(np.arange(len(ids)),data.counts[ids]);parts=[]
        for start in range(0,len(flat),4096):
            rows=flat[start:start+4096];qi=torch.tensor(qid[start:start+4096],device=data.device,dtype=torch.long)
            mids=torch.tensor(data.a['cand_ids'][rows],device=data.device,dtype=torch.long)
            parts.append(((zs[qi]*embedded[mids]).sum(-1)/.07).cpu().numpy())
        scores=np.concatenate(parts) if parts else np.empty(0,np.float32);ranks=[];off=0
        for i in ids:
            s=scores[off:off+data.counts[i]];t=data.truth[i]
            ranks.append(1+int(np.sum(np.delete(s,t)>=s[t]-1e-6)) if t>=0 else 10**9);off+=data.counts[i]
        assert np.isfinite(scores).all();result[mode]=(np.array(ranks,np.int64),scores)
    return result

class GraphEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.atom=nn.ModuleList([nn.Embedding(n,DIM) for n in (119,9,7,5,2,2,9)])
        self.bond=nn.ModuleList([nn.Embedding(n,DIM) for n in (6,2,2)])
        self.mlps=nn.ModuleList([nn.Sequential(nn.Linear(DIM,768),nn.GELU(),nn.Linear(768,DIM),nn.LayerNorm(DIM)) for _ in range(6)])
        self.eps=nn.Parameter(torch.zeros(6));self.output=nn.Sequential(nn.Linear(DIM*2,DIM),nn.LayerNorm(DIM))
    def forward(self,g):
        h=sum(e(g['nodes'][:,i]) for i,e in enumerate(self.atom))
        bond=sum(e(g['edge'][:,i]) for i,e in enumerate(self.bond))
        for i,mlp in enumerate(self.mlps):
            msg=F.silu(h[g['src']]+bond);aggr=torch.zeros_like(h).index_add(0,g['dst'],msg)
            h=h+F.silu(mlp((1+self.eps[i])*h+aggr))
        member=g['member'];n=g['n_graphs'];count=torch.bincount(member,minlength=n).clamp_min(1).to(h.dtype)
        mean=torch.zeros(n,DIM,device=h.device,dtype=h.dtype).index_add(0,member,h)/count[:,None]
        maximum=torch.full_like(mean,-1e4).scatter_reduce(0,member[:,None].expand(-1,DIM),h,reduce='amax',include_self=True)
        return self.output(torch.cat([mean,maximum],dim=1))


def optimizer_step(loss,model,optimizer,scaler,max_consecutive_overflows=3):
    if not torch.isfinite(loss):raise RuntimeError('Nonfinite forward loss')
    scaler.scale(loss).backward();scaler.unscale_(optimizer)
    gradients=[p.grad for p in model.parameters() if p.grad is not None]
    if not gradients:raise RuntimeError('No gradients')
    finite=bool(torch.stack([torch.isfinite(g).all() for g in gradients]).all())
    previous_scale=scaler.get_scale()
    if finite:
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        scaler.step(optimizer);scaler.update();model._consecutive_amp_overflows=0
        return dict(updated=True,gradient_norm=float(norm),scale=scaler.get_scale())
    if not scaler.is_enabled():raise RuntimeError('Nonfinite unscaled gradients without AMP')
    # unscale_ has recorded inf/nan. step MUST skip the optimizer, update backs off.
    scaler.step(optimizer);scaler.update()
    if scaler.get_scale()>=previous_scale:raise RuntimeError('AMP failed to back off on overflow')
    model._consecutive_amp_overflows=getattr(model,'_consecutive_amp_overflows',0)+1
    if model._consecutive_amp_overflows>=max_consecutive_overflows:
        raise RuntimeError('Repeated AMP overflows; stop and diagnose forward/backward')
    return dict(updated=False,reason='AMP overflow; optimizer skipped',scale_before=previous_scale,
                scale_after=scaler.get_scale(),consecutive_overflows=model._consecutive_amp_overflows)


"""Resumable bounded training, independent GPU workers and numeric preflight."""
def rng_snapshot(rng,device):
    return dict(python=random.getstate(),numpy=np.random.get_state(),generator=copy.deepcopy(rng.bit_generator.state),
                torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(device) if device.type=='cuda' else None)
def rng_restore(snapshot,rng,device):
    random.setstate(snapshot['python']);np.random.set_state(snapshot['numpy']);rng.bit_generator.state=snapshot['generator']
    torch.set_rng_state(snapshot['torch'].cpu())
    if device.type=='cuda':torch.cuda.set_rng_state(snapshot['cuda'].cpu(),device)

def state_bundle(model,opt,scaler,rng,device,progress):
    return dict(state_dict=model.state_dict(),optimizer=opt.state_dict(),scaler=scaler.state_dict(),
                rng=rng_snapshot(rng,device),progress=copy.deepcopy(progress),arm=model.arm,
                consecutive_amp_overflows=getattr(model,'_consecutive_amp_overflows',0),kernel_sha256=sha(__file__))
def restore_bundle(checkpoint,model,opt,scaler,rng,device):
    assert checkpoint['kernel_sha256']==sha(__file__),'Resume requires identical code'
    model.load_state_dict(checkpoint['state_dict']);opt.load_state_dict(checkpoint['optimizer']);scaler.load_state_dict(checkpoint['scaler'])
    model._consecutive_amp_overflows=checkpoint['consecutive_amp_overflows'];rng_restore(checkpoint['rng'],rng,device)
    return checkpoint['progress']

def take_step(model,opt,scaler,data,ids,rng):
    model.train();opt.zero_grad(set_to_none=True);b=data.training_batch(ids,rng)
    with torch.autocast(device_type=data.device.type,dtype=torch.float16,enabled=data.device.type=='cuda'):
        out=model(b);loss=objective(model,data,b,out)
    update=optimizer_step(loss,model,opt,scaler)
    return float(loss.detach()),update

def preflight(data):
    report={};ids=data.splits['train'][:2]
    for arm in ARMS:
        seed_all(8600);rng=np.random.default_rng(8600);model=Model(arm).to(data.device);b=data.training_batch(ids,rng);model.eval()
        with torch.no_grad():
            original=model(b);assert torch.isfinite(original['local']).all()
            reverse=torch.arange(b['inverse'].shape[1]-1,-1,-1,device=data.device)
            changed=dict(b,inverse=b['inverse'][:,reverse],valid=b['valid'][:,reverse])
            torch.testing.assert_close(model(changed)['local'],original['local'][:,reverse],atol=3e-5,rtol=3e-4)
            torch.testing.assert_close(model(dict(b,peaks=b['peaks'].flip(2)))['local'],original['local'],atol=3e-5,rtol=3e-4)
            torch.testing.assert_close(model(dict(b,peaks=b['peaks'].flip(1),meta=b['meta'].flip(1),views=b['views'].flip(1)))['local'],original['local'],atol=3e-5,rtol=3e-4)
            # Adding an absent view must not change output; no all-masked attention NaNs.
            padded=dict(b,peaks=F.pad(b['peaks'],(0,0,0,0,0,1)),meta=F.pad(b['meta'],(0,0,0,1)),views=F.pad(b['views'],(0,1),value=False))
            torch.testing.assert_close(model(padded)['local'],original['local'],atol=5e-5,rtol=5e-4)
        opt=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.01)
        scaler=torch.amp.GradScaler(data.device.type,enabled=data.device.type=='cuda',init_scale=128.)
        loss,step=take_step(model,opt,scaler,data,ids,rng);assert step['updated']
        checkpoint_save(OUT/f'preflight_{arm}.pt',state_bundle(model,opt,scaler,rng,data.device,dict(epoch=1,cursor=2)))
        # The exact next stochastic optimizer step can be reproduced from the saved full state.
        next_loss,_=take_step(model,opt,scaler,data,ids,rng);expected={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        other=Model(arm).to(data.device);other_opt=torch.optim.AdamW(other.parameters(),lr=.0003,weight_decay=.01)
        other_scaler=torch.amp.GradScaler(data.device.type,enabled=data.device.type=='cuda',init_scale=128.);other_rng=np.random.default_rng(1)
        ck=torch.load(OUT/f'preflight_{arm}.pt',map_location=data.device,weights_only=False)
        restore_bundle(ck,other,other_opt,other_scaler,other_rng,data.device);repeated_loss,_=take_step(other,other_opt,other_scaler,data,ids,other_rng)
        tolerance=3e-3 if data.device.type=='cuda' else 2e-6
        assert abs(next_loss-repeated_loss)<tolerance,(arm,next_loss,repeated_loss)
        for k,v in other.state_dict().items():torch.testing.assert_close(v.cpu(),expected[k],atol=tolerance,rtol=tolerance)
        model.eval();result=predict(model,data,ids,include_single=True)
        assert all(len(x[0])==len(ids) for x in result.values())
        p,m,v=data.views(ids,single=True)
        with torch.no_grad():direct=model(dict(b,peaks=p,meta=m,views=v))['local'][:,0].cpu().numpy()
        starts=np.r_[0,np.cumsum(data.counts[ids])[:-1]]
        np.testing.assert_allclose(direct,result['single'][1][starts+data.truth[ids]],
            atol=.025 if data.device.type=='cuda' else 2e-5,rtol=.01 if data.device.type=='cuda' else 2e-5)
        report[arm]=dict(status='PASS',parameters=sum(p.numel() for p in model.parameters()),first_loss=loss,
            resume_next_loss_delta=abs(next_loss-repeated_loss),full_mass_candidate_scores=len(result['multi'][1]))
        del model,other,opt,other_opt,scaler,other_scaler,ck,b,expected
        (OUT/f'preflight_{arm}.pt').unlink()
        if data.device.type=='cuda':torch.cuda.empty_cache()
    assert len({r['parameters'] for r in report.values()})==1
    save('preflight_'+str(data.device).replace(':','_')+'.json',dict(status='PASS',arms=report,
        invariants=['candidate','peak','view','absent_view_padding','training_inference_scores'],resume='optimizer_scaler_rng_next_step',input_sha256=sha(data.path/'input_manifest.json')))
    log('PREFLIGHT '+str(data.device)+' '+json.dumps(report))

def benchmark_worker(path,out_dir,gpu,workers,deadline):
    global OUT
    OUT=Path(out_dir);torch.set_num_threads(2);torch.cuda.set_device(gpu);device=torch.device('cuda',gpu)
    data=Data(path,device);preflight(data);measurements={}
    for arm in ARMS:
        seed_all(8600);rng=np.random.default_rng(8600);model=Model(arm).to(device)
        opt=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.01);scaler=torch.amp.GradScaler('cuda',init_scale=128.)
        ids=data.splits['train'][:BATCH]
        for _ in range(2):take_step(model,opt,scaler,data,ids,rng)
        torch.cuda.synchronize(device);t=time.monotonic()
        for _ in range(6):take_step(model,opt,scaler,data,ids,rng)
        torch.cuda.synchronize(device);seconds=(time.monotonic()-t)/6
        t=time.monotonic();predict(model,data,data.splits['validation']);torch.cuda.synchronize(device)
        validation=time.monotonic()-t
        estimate=1.35*(math.ceil(len(data.splits['train'])/BATCH)*seconds+validation)
        measurements[arm]=dict(step_seconds=seconds,validation_seconds=validation,epoch_seconds=estimate)
        del model,opt,scaler;torch.cuda.empty_cache()
    worst=max(v['epoch_seconds'] for v in measurements.values());jobs_per_worker=math.ceil(len(ARMS)*len(SEEDS)/workers)
    epochs=min(30,int((deadline-time.time()-900)/(worst*jobs_per_worker)))
    assert epochs>=4,('Too little time for matched comparison',epochs)
    result=dict(status='PASS',gpu=torch.cuda.get_device_name(gpu),workers=workers,measurements=measurements,
        max_epochs_per_model=epochs,models=len(ARMS)*len(SEEDS),estimated_upper_training_seconds=epochs*jobs_per_worker*worst,
        deadline_utc_seconds=deadline,hard_timeout_seconds=36000)
    save('resource_plan.json',result);log('RESOURCE PLAN '+json.dumps(result))

def fit(data,arm,seed,epochs,deadline):
    name=f'{arm}_{seed}';seed_all(seed);rng=np.random.default_rng(seed);model=Model(arm).to(data.device)
    opt=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.01);scaler=torch.amp.GradScaler('cuda',init_scale=128.)
    state=dict(epoch=1,cursor=0,order=None,best=-1.,best_epoch=0,bad=0,steps=0,history=[],loss_sum=0.,loss_count=0,overflows=0)
    last=OUT/f'last_{name}.pt';steps_per_epoch=math.ceil(len(data.splits['train'])/BATCH);maximum_steps=epochs*steps_per_epoch
    if last.exists():
        ck=torch.load(last,map_location=data.device,weights_only=False);state=restore_bundle(ck,model,opt,scaler,rng,data.device);del ck
        log('RESUME '+name+f" epoch{state['epoch']} cursor{state['cursor']}")
    def snapshot():checkpoint_save(last,state_bundle(model,opt,scaler,rng,data.device,state))
    while state['epoch']<=epochs:
        ep=state['epoch'];t=time.monotonic()
        if state['order'] is None:state['order']=rng.permutation(data.splits['train']);state['cursor']=0;state['loss_sum']=0.;state['loss_count']=0
        while state['cursor']<len(state['order']):
            if time.time()>deadline:snapshot();raise RuntimeError('Wall-time training budget reached; checkpoint preserved, comparison incomplete')
            ids=state['order'][state['cursor']:state['cursor']+BATCH]
            progress=state['steps']/max(1,maximum_steps);warmup=.05
            factor=max(1e-3,progress/warmup) if progress<warmup else .1+.9*.5*(1+math.cos(math.pi*min(1.,(progress-warmup)/(1-warmup))))
            for group in opt.param_groups:group['lr']=.0003*factor
            rng_before=rng_snapshot(rng,data.device)
            try:loss,step=take_step(model,opt,scaler,data,ids,rng)
            except Exception as exc:
                checkpoint_save(OUT/f'failure_context_{name}.pt',dict(indices=ids,rng_before=rng_before,
                    scale=scaler.get_scale(),error=str(exc),state=state_bundle(model,opt,scaler,rng,data.device,state)))
                raise
            state['steps']+=1;state['cursor']+=len(ids);state['loss_sum']+=loss;state['loss_count']+=1
            if not step['updated']:
                state['overflows']+=1;log('AMP_BACKOFF '+name+' '+json.dumps(step))
                save(f'overflows_{name}.json',dict(total=state['overflows'],last_step=state['steps'],last=step))
            if state['steps']%250==0:log(f"GPU{data.device.index} {name} epoch{ep} {state['cursor']}/{len(state['order'])} loss{state['loss_sum']/state['loss_count']:.4f}")
            if state['steps']%500==0:snapshot()
        ranks,_=predict(model,data,data.splits['validation'])['multi'];metric=float(rr(ranks).mean())
        if metric>state['best']+1e-12:
            state['best']=metric;state['best_epoch']=ep;state['bad']=0
            checkpoint_save(OUT/f'model_{name}.pt',dict(state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},arm=arm,seed=seed,best_epoch=ep,kernel_sha256=sha(__file__)))
        else:state['bad']+=1
        row=dict(epoch=ep,loss=state['loss_sum']/state['loss_count'],validation_mrr25=metric,seconds=time.monotonic()-t,amp_scale=scaler.get_scale(),overflows=state['overflows'])
        state['history'].append(row);save(f'history_{name}.json',state['history']);log('EPOCH '+name+' '+json.dumps(row))
        state['epoch']+=1;state['order']=None;state['cursor']=0;snapshot()
        save(f'progress_{name}.json',dict(stage='TRAINING',epoch=ep,max_epochs=epochs,gpu=data.device.index,updated_unix=time.time()))
        if ep>=6 and state['bad']>=5:break
    selection=dict(arm=arm,seed=seed,best_epoch=state['best_epoch'],validation_mrr25=state['best'],epochs_run=len(state['history']),overflows=state['overflows'])
    save(f'selection_{name}.json',selection);save(f'progress_{name}.json',dict(stage='TRAINING_COMPLETE',gpu=data.device.index,updated_unix=time.time()))
    del model,opt,scaler;torch.cuda.empty_cache();return selection

def training_worker(path,out_dir,gpu,tasks,epochs,deadline):
    global OUT
    OUT=Path(out_dir);torch.set_num_threads(2);torch.cuda.set_device(gpu);data=Data(path,torch.device('cuda',gpu))
    while True:
        task=tasks.get()
        if task is None:return
        arm,seed=task
        try:fit(data,arm,seed,epochs,deadline)
        except Exception as exc:
            save(f'failure_{arm}_{seed}.json',dict(status='ERROR',error=repr(exc),traceback=traceback.format_exc(),gpu=gpu,updated_unix=time.time()))
            log('TRAINING FAILED '+arm+' '+str(seed)+' '+repr(exc));raise

def evaluation_worker(path,out_dir,gpu,jobs):
    global OUT
    OUT=Path(out_dir);torch.set_num_threads(2);torch.cuda.set_device(gpu);data=Data(path,torch.device('cuda',gpu))
    ids=np.concatenate([v for s,v in data.splits.items() if s not in ('train','validation')]);ids.sort()
    for arm,seed in jobs:
        model=Model(arm).to(data.device);ck=torch.load(OUT/f'model_{arm}_{seed}.pt',map_location=data.device,weights_only=True);model.load_state_dict(ck['state_dict'])
        result=predict(model,data,ids,include_single=True)
        np.savez_compressed(OUT/f'evaluation_{arm}_{seed}.npz',ids=ids,multi_ranks=result['multi'][0],multi_scores=result['multi'][1],single_ranks=result['single'][0],single_scores=result['single'][1])
        log('EVALUATED '+arm+' '+str(seed));del model,ck;torch.cuda.empty_cache()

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

def aggregate(path):
    path=Path(path);panel=json.loads((path/'panel.json').read_text());manifest=json.loads((path/'input_manifest.json').read_text())
    loaded={};ids=None
    for arm in ARMS:
        loaded[arm]={mode:[] for mode in ('multi','single')}
        for seed in SEEDS:
            with np.load(OUT/f'evaluation_{arm}_{seed}.npz') as a:
                if ids is None:ids=a['ids'].copy()
                else:np.testing.assert_array_equal(ids,a['ids'])
                for mode in ('multi','single'):loaded[arm][mode].append(a[mode+'_ranks'].copy())
        loaded[arm]={mode:np.stack(values) for mode,values in loaded[arm].items()}
    rows=[panel[i] for i in ids];source=np.array([r['source'] for r in rows]);split=np.array([r['split'] for r in rows]);views=np.array([r['n_views'] for r in rows])
    masks={'enveda_new':split=='evaluation','ood_all':split!='evaluation',
           'ood_primary_multiview':(views>=2)&np.isin(source,manifest['primary_sources'])}
    for src in manifest['primary_sources']:
        masks['ood_'+src]=source==src;masks['ood_'+src+'_multiview']=(source==src)&(views>=2)
    masks['multi_adduct']=np.array([r['has_multi_adduct'] for r in rows]);masks['both_polarities']=np.array([r['has_both_polarities'] for r in rows])
    with np.load(path/'arrays.npz') as a:masks['hard']=a['hard'][ids]
    pool_sizes=np.array([r['candidate_count'] for r in rows])
    for name,low,high in [('2_7',2,8),('8_31',8,32),('32_127',32,128),('128_plus',128,10**9)]:masks['pool_'+name]=(pool_sizes>=low)&(pool_sizes<high)
    panels={}
    for name,mask in masks.items():
        if not mask.any():continue
        selected=[r for r,m in zip(rows,mask) if m];arms={};values={}
        for arm in ARMS:
            mat=loaded[arm]['multi'][:,mask];single=loaded[arm]['single'][:,mask];values[arm]=rr(mat)
            arms[arm]=dict(mrr25=float(rr(mat).mean()),per_seed=rr(mat).mean(1).tolist(),top1=float((mat==1).mean()),recall25=float((mat<=25).mean()),
                single_view_mrr25=float(rr(single).mean()),multi_minus_single=float((rr(mat)-rr(single)).mean()))
        comparisons={}
        for arm,base in [('consistent','late'),('joint','late'),('consistent','joint')]:
            comparisons[arm+'_minus_'+base]=paired_interval(values[arm]-values[base],selected,equal_source=name=='ood_primary_multiview')
        panels[name]=dict(n=len(selected),retrieval_coverage=float(np.mean([r['retrieval_hit'] for r in selected])),arms=arms,comparisons=comparisons)
    primary=panels['ood_primary_multiview']['comparisons']['consistent_minus_late']
    gate=dict(primary_ci_positive=primary['ci95'][0]>0,three_seeds_positive=all(x>0 for x in primary['per_seed_delta']),
        at_least_two_sources_positive=sum(v>0 for v in primary['per_source_delta'].values())>=2,
        enveda_nondegrading=panels['enveda_new']['comparisons']['consistent_minus_late']['delta_mrr25']>=0)
    gate['passed']=all(gate.values())
    result=dict(status='COMPLETE',experiment='R6-MULTIVIEW-TRANSFER',primary=primary,gate=gate,panels=panels,
        oracle_formula=False,force_true_candidate=False,not_leaderboard_estimate=True,input_manifest_sha256=sha(path/'input_manifest.json'),
        kernel_sha256=sha(__file__),source_catalog='official train eligible structures, not 18M public catalog',
        selection=[json.loads((OUT/f'selection_{arm}_{seed}.json').read_text()) for arm in ARMS for seed in SEEDS],
        elapsed_seconds=time.monotonic()-START)
    save('metrics.json',result);save('evaluation_ids.json',rows);log('COMPLETE '+json.dumps(dict(primary=primary,gate=gate)))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--input');parser.add_argument('--preflight-only',action='store_true');args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    path=Path(args.input) if args.input else next(p.parent for p in Path('/kaggle/input').rglob('input_manifest.json') if json.loads(p.read_text()).get('experiment')=='R6-MULTIVIEW-TRANSFER')
    if args.preflight_only:
        torch.set_num_threads(1);preflight(Data(path,torch.device('cpu')));return
    if not torch.cuda.is_available():raise RuntimeError('GPU required; no CPU fallback')
    if (OUT/'metrics.json').exists():raise RuntimeError('Already complete; refuse duplicate run')
    workers=min(2,torch.cuda.device_count());deadline=time.time()+34200
    save('run_identity.json',dict(kernel_sha256=sha(__file__),input_manifest_sha256=sha(path/'input_manifest.json'),workers=workers,
        started_unix=time.time(),training_deadline_unix=deadline,gpus=[torch.cuda.get_device_name(i) for i in range(workers)],
        torch_version=torch.__version__,numpy_version=np.__version__))
    ctx=multiprocessing.get_context('spawn')
    probe=ctx.Process(target=benchmark_worker,args=(str(path),str(OUT),0,workers,deadline));probe.start();probe.join()
    if probe.exitcode:raise RuntimeError('GPU preflight/benchmark failed; no long training launched')
    epochs=json.loads((OUT/'resource_plan.json').read_text())['max_epochs_per_model'];jobs=[(a,s) for s in SEEDS for a in ARMS]
    tasks=ctx.Queue()
    for job in jobs:tasks.put(job)
    for _ in range(workers):tasks.put(None)
    processes=[ctx.Process(target=training_worker,args=(str(path),str(OUT),i,tasks,epochs,deadline)) for i in range(workers)]
    for process in processes:process.start()
    while any(p.is_alive() for p in processes):
        # A worker failure ends the comparison. Preserve the other worker's periodic
        # checkpoint before stopping it; do not spend hours on an incomplete design.
        if any(p.exitcode not in (None,0) for p in processes):
            for p in processes:
                if p.is_alive():p.terminate()
            for p in processes:p.join()
            raise RuntimeError('Worker failed; periodic full checkpoints retained, no automatic rerun')
        if time.time()>deadline+60:
            for p in processes:
                if p.is_alive():p.terminate()
            for p in processes:p.join()
            raise RuntimeError('Bounded training deadline; last full checkpoints retained')
        time.sleep(5)
    for p in processes:p.join()
    if any(p.exitcode for p in processes):raise RuntimeError('Training comparison incomplete')
    assert all((OUT/f'selection_{a}_{s}.json').exists() for a,s in jobs)
    save('training_complete.json',dict(models=9,test_evaluation_starts_now=True,updated_unix=time.time()))
    evaluators=[ctx.Process(target=evaluation_worker,args=(str(path),str(OUT),i,jobs[i::workers])) for i in range(workers)]
    for p in evaluators:p.start()
    for p in evaluators:p.join()
    if any(p.exitcode for p in evaluators):raise RuntimeError('Evaluation failed; trained weights preserved')
    aggregate(path)

if __name__=='__main__':
    try:main()
    except Exception as exc:
        OUT.mkdir(parents=True,exist_ok=True);save('failure.json',dict(status='ERROR',error=repr(exc),traceback=traceback.format_exc(),elapsed_seconds=time.monotonic()-START));raise
