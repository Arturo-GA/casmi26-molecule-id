"""R5-JOINT-VIEWS. Preregistro 2026-10-29; antes de resultados de R3/R4/R5.
Pregunta: interacciones entre fragmentos de dos adquisiciones aportan mas que
promediar representaciones separadas? R2 indica que el orden de energia se puede
inferir casi siempre del espectro; no presumir que la etiquetaCE sea informacion
exclusiva. Aprender evidencia compartida/desaparicion/aparicion de fragmentos.

Dataset privado R3: 29998train/500val/1000test (87dificiles), pools8..256 con
formula verdadera. Dos vistas single-eV, mismo aducto/instrumento, gap>=15eV,
96picos/vista. Sin leakage formula/scaffold/identidad. Sin nuevos espectros/pesos.
Test compartido R3/R4, NO replica independiente. Solo Enveda180,timsTOF,H+;
sin transferencia RIKEN/NP. Diagnostico ORACLE, NO puntaje Kaggle.

Tres modelos con parametros iguales, mismos datos y negativos cercanos:
late: cuatro capas Transformer compartidas procesan cada vista por separado;
promedio de dos CLS. MetadatosCE/precursor/npicos incorporados a TODOS los tokens.
joint: mismas primeras dos capas por vista, ultimas dos capas atienden ambos
espectros conjuntamente; promedio de sus CLS. No posicion absoluta de pico/vista;
el modelo debe ser invariante a intercambiar vistas junto con sus metadatos.
joint_no_energy: mismo joint, pero CE numerica se fija a cero en train e inferencia;
conserva m/z,intensidad,perdida neutra,precursor y numero de picos. Control para
no atribuir a CE una mejora explicada por el propio estado de fragmentacion.

Todos: dim256,8cabezas,FF512,dropout.1; candidatosMorgan2048->1024->256, coseno/.07
mas R1fisico congelado normalizado por consulta con coeficiente positivo aprendido.
Loss ranking con hasta16negativos de misma formula +.1BCEprediccionFP, pesos de
bits solo de train. Dos semillas8501/8502, batch32, AdamW.0003/wd.01,clip1,AMP.
Hasta24epocas uniformes por modelo segun benchmark del brazo mas lento y limite
3h. Earlystop paciencia4 tras4epocas por MRRval, pool completo. Test al acabar
los seis modelos; no elegir arquitectura por test. Guardar componentes y rangos.

PRIMARIA: joint-late MRR@25 test1000, promedio de semillas, IC95bootstrap2000 por
componentes que comparten formula O scaffold. Gate: ICinferior>0, ambas semillas
positivas, no degradar87dificiles, superar R1global. Secundarias joint_no_energy,
Top1,Recall25. Inferencia: si joint_no_energy funciona igual, evidencia de interaccion
entre vistas, NO prueba de informacion exclusiva en etiquetas de energia.
Si se adopta, siguiente paso multiaducto/polaridad con aislamiento de identidad y
fuente independiente; no afirmar esa transferencia con este panel.

Notebook privado GPU Kaggle max10800s (3h), estimado1.5-3h. GPUlocal libre,
CPUlocal1hilo, no submissions, NIST, molecule_id ni automatizaciones. Preflight
CPU/CUDA de datos, gradientes, checkpoints, parametros iguales, invariancias,
scoring train/inferencia y que joint_no_energy ignore realmente la etiquetaCE.

"""
import os
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse,hashlib,json,math,random,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ARMS=('late', 'joint', 'joint_no_energy');SEEDS=(8501, 8502);DIM=256;BATCH=32
MAX_SECONDS=10800
EXPERIMENT='R5-JOINT-VIEWS'
START=time.monotonic();OUT=Path(os.environ.get('CASMI_OUTPUT','/kaggle/working'))
def log(s):print(f'[{time.monotonic()-START:.1f}s] {s}',flush=True)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(name,v):(OUT/name).write_text(json.dumps(v,indent=2,allow_nan=False),encoding='utf-8')
def seed_all(seed):random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
def rr(r):return np.where(r<=25,1./r,0.)

class BaseData:
    def __init__(self,path,device):
        self.path=Path(path);self.device=device
        self.manifest=json.loads((self.path/'input_manifest.json').read_text())
        assert self.manifest['experiment']=='R3-GRAPH-RESIDUAL'
        for n,h in self.manifest['files'].items():assert sha(self.path/n)==h,n
        self.panel=json.loads((self.path/'panel.json').read_text())
        with np.load(self.path/'r3_arrays.npz') as a:self.a={k:a[k] for k in a.files}
        self.offsets=self.a['offsets'];self.counts=np.diff(self.offsets);self.truth=self.a['truth']
        assert self.offsets.dtype==self.truth.dtype==np.int64
        assert (self.truth>=0).all() and (self.truth<self.counts).all()
        assert self.counts.min()>=8 and self.counts.max()<=256
        assert np.isfinite(self.a['spectra']).all() and np.isfinite(self.a['physical']).all()
        self.splits={s:np.array([i for i,r in enumerate(self.panel) if r['split']==s],np.int64)
                     for s in ('train','validation','evaluation','riken_transfer')}
        assert len(self.splits['train'])>=5000 and len(self.splits['validation'])>=100 and len(self.splits['evaluation'])>=200
        for a,b in [('train','validation'),('train','evaluation'),('validation','evaluation'),('train','riken_transfer'),('validation','riken_transfer')]:
            for f in ('key','formula','scaffold'):
                assert not {self.panel[i][f] for i in self.splits[a]} & {self.panel[i][f] for i in self.splits[b]},(a,b,f)
        self.spectra=torch.tensor(self.a['spectra'],device=device)
        self.meta=torch.tensor(self.a['metadata'],device=device)
        fp=np.unpackbits(self.a['fp_bits'],axis=1)
        assert fp.shape[1]==2048
        self.fp=torch.tensor(fp,dtype=torch.float16,device=device)
        self.n_mol=len(fp);self.query_mol=self.a['cand_ids'][self.offsets[:-1]+self.truth]
        train_targets=self.query_mol[self.splits['train']]
        counts=fp[train_targets].sum(0,dtype=np.float64)
        self.pos_weight=torch.tensor(np.clip((len(train_targets)-counts)/(counts+1),1,20),device=device,dtype=torch.float32)
        del fp
        self.phys_z=np.empty_like(self.a['physical'])
        for i in range(len(self.panel)):
            a,b=self.offsets[i:i+2];v=self.a['physical'][a:b]
            self.phys_z[a:b]=(v-v.mean())/max(float(v.std()),1e-6)
        assert len(self.a['node_offsets'])==self.n_mol+1 and len(self.a['edge_offsets'])==self.n_mol+1
        assert self.a['node_offsets'][-1]==len(self.a['nodes'])
        assert self.a['edge_offsets'][-1]==len(self.a['edge_src'])==len(self.a['edge_attr'])

    def graphs(self,ids):
        node_indices=[];edge_indices=[];src=[];dst=[];members=[];base=0
        no,eo=self.a['node_offsets'],self.a['edge_offsets']
        for j,i in enumerate(ids):
            na,nb=no[i:i+2];ea,eb=eo[i:i+2];n=int(nb-na)
            node_indices.append(np.arange(na,nb));edge_indices.append(np.arange(ea,eb))
            src.append(self.a['edge_src'][ea:eb].astype(np.int64)+base)
            dst.append(self.a['edge_dst'][ea:eb].astype(np.int64)+base)
            members.append(np.full(n,j,np.int64));base+=n
        ni=np.concatenate(node_indices);ei=np.concatenate(edge_indices)
        def t(a):return torch.tensor(a,device=self.device,dtype=torch.long)
        return dict(nodes=t(self.a['nodes'][ni]),edge=t(self.a['edge_attr'][ei]),src=t(np.concatenate(src)),
                    dst=t(np.concatenate(dst)),member=t(np.concatenate(members)),n_graphs=len(ids))

    def training_batch(self,indices,arm):
        local=[]
        for i in indices:
            neg=self.a['negative_local'][i];local.append(np.r_[self.truth[i],neg[neg>=0]].astype(np.int64))
        width=max(map(len,local));chosen=np.zeros((len(indices),width),np.int64);valid=np.zeros_like(chosen,bool)
        for j,(i,loc) in enumerate(zip(indices,local)):
            assert len(set(loc))==len(loc)
            chosen[j,:len(loc)]=self.offsets[i]+loc;chosen[j,len(loc):]=self.offsets[i]+loc[0];valid[j,:len(loc)]=True
        mids=self.a['cand_ids'][chosen];unique,inverse=np.unique(mids,return_inverse=True)
        return dict(spectra=self.spectra[indices],meta=self.meta[indices],
            fp=self.fp[unique].float(),graphs=None if arm=='fingerprint' else self.graphs(unique),
            inverse=torch.tensor(inverse.reshape(chosen.shape),device=self.device,dtype=torch.long),
            physical=torch.tensor(self.phys_z[chosen],device=self.device),
            target_fp=self.fp[self.query_mol[indices]].float(),valid=torch.tensor(valid,device=self.device))

class SpectrumEncoder(nn.Module):
    def __init__(self):
        super().__init__();self.peak=nn.Linear(5,DIM);self.metadata=nn.Linear(3,DIM)
        self.layers=nn.ModuleList([nn.TransformerEncoderLayer(DIM,8,512,dropout=.1,
                     activation='gelu',batch_first=True,norm_first=True) for _ in range(4)])
        self.norm=nn.LayerNorm(DIM)
    def forward(self,peaks,metadata):
        b=peaks.shape[0];p=peaks.reshape(b*2,peaks.shape[2],5);m=metadata.reshape(b*2,3)
        h=torch.cat([self.metadata(m)[:,None,:],self.peak(p)],dim=1)
        padding=torch.cat([torch.zeros(len(p),1,device=p.device,dtype=torch.bool),p[:,:,2]<=0],dim=1)
        for layer in self.layers:h=layer(h,src_key_padding_mask=padding)
        return self.norm(h[:,0]).reshape(b,2,DIM).mean(1)

class GraphEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.atom=nn.ModuleList([nn.Embedding(n,DIM) for n in (119,9,7,5,2,2,9)])
        self.bond=nn.ModuleList([nn.Embedding(n,DIM) for n in (6,2,2)])
        self.mlps=nn.ModuleList([nn.Sequential(nn.Linear(DIM,512),nn.GELU(),nn.Linear(512,DIM),nn.LayerNorm(DIM)) for _ in range(5)])
        self.eps=nn.Parameter(torch.zeros(5));self.output=nn.Sequential(nn.Linear(DIM*2,DIM),nn.LayerNorm(DIM))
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

class BaseModel(nn.Module):
    def __init__(self,arm):
        super().__init__();self.arm=arm;self.spectrum=SpectrumEncoder()
        self.fp=nn.Sequential(nn.Linear(2048,1024),nn.GELU(),nn.Dropout(.1),nn.Linear(1024,DIM),nn.LayerNorm(DIM)) if arm!='graph' else None
        self.graph=GraphEncoder() if arm!='fingerprint' else None
        self.merge=nn.Sequential(nn.Linear(DIM*2,DIM),nn.LayerNorm(DIM)) if arm=='hybrid' else None
        self.aux=nn.Linear(DIM,2048);self.log_physical_weight=nn.Parameter(torch.tensor(.54132485))
    def encode_molecules(self,fp,g):
        if self.arm=='fingerprint':h=self.fp(fp)
        elif self.arm=='graph':h=self.graph(g)
        else:h=self.merge(torch.cat([self.fp(fp),self.graph(g)],dim=-1))
        return F.normalize(h.float(),dim=-1)
    def forward(self,b):
        z=self.spectrum(b['spectra'],b['meta']);m=self.encode_molecules(b['fp'],b['graphs'])
        neural=(F.normalize(z.float(),dim=-1)[:,None,:]*m[b['inverse']]).sum(-1)/.07
        score=neural+F.softplus(self.log_physical_weight)*b['physical']
        return score.masked_fill(~b['valid'],-1e4),self.aux(z)

@torch.inference_mode()
def predict(model,data,indices):
    model.eval();amp=data.device.type=='cuda'
    flat=np.concatenate([np.arange(data.offsets[i],data.offsets[i+1]) for i in indices])
    unique=np.unique(data.a['cand_ids'][flat]);embedded=torch.zeros(data.n_mol,DIM,device=data.device)
    for start in range(0,len(unique),128):
        ids=unique[start:start+128];g=None if model.arm=='fingerprint' else data.graphs(ids)
        with torch.autocast(device_type='cuda',dtype=torch.float16,enabled=amp):
            embedded[ids]=model.encode_molecules(data.fp[ids].float(),g)
    z=[]
    for start in range(0,len(indices),BATCH):
        ids=indices[start:start+BATCH]
        with torch.autocast(device_type='cuda',dtype=torch.float16,enabled=amp):
            h=model.spectrum(data.spectra[ids],data.meta[ids])
        z.append(F.normalize(h.float(),dim=-1))
    z=torch.cat(z);qid=torch.tensor(np.repeat(np.arange(len(indices)),data.counts[indices]),device=data.device)
    mids=torch.tensor(data.a['cand_ids'][flat],device=data.device,dtype=torch.long)
    neural=((z[qid]*embedded[mids]).sum(-1)/.07).cpu().numpy()
    scores=neural+float(F.softplus(model.log_physical_weight))*data.phys_z[flat]
    ranks=[];off=0
    for i in indices:
        s=scores[off:off+data.counts[i]];t=data.truth[i]
        ranks.append(1+int(np.sum(np.delete(s,t)>=s[t]-1e-6)));off+=data.counts[i]
    assert np.isfinite(scores).all()
    return np.array(ranks),scores,neural


"""Experiment-specific code embedded into the standalone Kaggle kernel."""
class Data(BaseData):
    def training_batch(self,indices,arm):
        return super().training_batch(indices,'fingerprint')

class JointSpectrumEncoder(SpectrumEncoder):
    def __init__(self,variant):
        super().__init__();self.variant=variant

    def forward(self,peaks,metadata):
        b=peaks.shape[0];length=peaks.shape[2]+1
        p=peaks.reshape(b*2,peaks.shape[2],5);m=metadata.reshape(b*2,3)
        if self.variant=='joint_no_energy':
            m=m.clone();m[:,0]=0
        # Identical token information and parameter count for all three arms.
        condition=self.metadata(m)
        h=torch.cat([condition[:,None,:],self.peak(p)+condition[:,None,:]],dim=1)
        padding=torch.cat([torch.zeros(len(p),1,device=p.device,dtype=torch.bool),p[:,:,2]<=0],dim=1)
        for layer in self.layers[:2]:h=layer(h,src_key_padding_mask=padding)
        if self.variant=='late':
            for layer in self.layers[2:]:h=layer(h,src_key_padding_mask=padding)
            return self.norm(h[:,0]).reshape(b,2,DIM).mean(1)
        # Second half sees both acquisitions. No absolute peak/view position encoding.
        h=h.reshape(b,2*length,DIM);padding=padding.reshape(b,2*length)
        for layer in self.layers[2:]:h=layer(h,src_key_padding_mask=padding)
        return self.norm(h[:,[0,length],:]).mean(1)

class Model(BaseModel):
    def __init__(self,arm):
        super().__init__('fingerprint');self.variant=arm
        self.spectrum=JointSpectrumEncoder(arm)

def training_loss(model,data,b,scores,aux):
    loss=F.cross_entropy(scores,torch.zeros(len(scores),device=data.device,dtype=torch.long))
    return loss+.1*F.binary_cross_entropy_with_logits(aux,b['target_fp'],pos_weight=data.pos_weight)

def extra_checks(data,model,b):
    if model.variant=='joint_no_energy':
        metadata=b['meta'].clone();metadata[:,:,0]=.123
        torch.testing.assert_close(model.spectrum(b['spectra'],metadata),model.spectrum(b['spectra'],b['meta']))

def diagnostics(data):
    save('view_diagnostics.json',dict(views_per_query=2,max_peaks_per_view=96,
        energy_gap_min_ev=float((100*(data.meta[:,1,0]-data.meta[:,0,0])).abs().min()),
        same_formula_pool=True,shared_with_r3=True))


"""Bounded training and preflight shared by the two standalone notebooks."""
def preflight(data):
    checks=[];parameters={};indices=data.splits['train'][:2]
    for arm in ARMS:
        seed_all(SEEDS[0]);model=Model(arm).to(data.device);b=data.training_batch(indices,arm);model.eval()
        with torch.no_grad():
            scores,aux=model(b);assert torch.isfinite(scores).all()
            reverse=torch.arange(scores.shape[1]-1,-1,-1,device=data.device)
            changed=dict(b,inverse=b['inverse'][:,reverse],physical=b['physical'][:,reverse],valid=b['valid'][:,reverse])
            torch.testing.assert_close(model(changed)[0],scores[:,reverse],atol=1e-5,rtol=1e-4)
            torch.testing.assert_close(model.spectrum(b['spectra'],b['meta']),model.spectrum(b['spectra'].flip(2),b['meta']),atol=3e-5,rtol=3e-4)
            torch.testing.assert_close(model.spectrum(b['spectra'],b['meta']),model.spectrum(b['spectra'].flip(1),b['meta'].flip(1)),atol=3e-5,rtol=3e-4)
            extra_checks(data,model,b)
        model.train();opt=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.01)
        opt.zero_grad(set_to_none=True);scores,aux=model(b);loss=training_loss(model,data,b,scores,aux)
        assert torch.isfinite(loss);loss.backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();model.eval()
        torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},OUT/f'preflight_{arm}.pt')
        other=Model(arm).to(data.device);other.load_state_dict(torch.load(OUT/f'preflight_{arm}.pt',map_location=data.device,weights_only=True));other.eval()
        with torch.no_grad():torch.testing.assert_close(model(b)[0],other(b)[0])
        ranks,scores,neural=predict(model,data,indices)
        assert len(ranks)==2 and ((ranks>=1)&(ranks<=data.counts[indices])).all()
        assert len(scores)==int(data.counts[indices].sum()) and np.isfinite(neural).all()
        # Training and full-pool inference must use exactly the same scoring function.
        with torch.no_grad():sampled=model(b)[0][:,0].cpu().numpy()
        offset=np.r_[0,np.cumsum(data.counts[indices])[:-1]]
        np.testing.assert_allclose(sampled,scores[offset+data.truth[indices]],atol=.04 if data.device.type=='cuda' else 1e-4,rtol=.01 if data.device.type=='cuda' else 1e-4)
        parameters[arm]=sum(p.numel() for p in model.parameters());checks.append(arm+'_PASS')
        del model,other,opt,b
        if data.device.type=='cuda':torch.cuda.empty_cache()
    assert len(set(parameters.values()))==1,'Arms must have equal parameter counts'
    result=dict(status='PASS',device=str(data.device),checks=checks,parameters=parameters,
        invariants=['candidate_permutation','peak_permutation','view_permutation_with_metadata'],
        input_checks=['hashes','int64_target','formula_scaffold_isolation','finite_backward','checkpoint_roundtrip','full_pool_inference','training_inference_consistency'])
    save('preflight.json',result);log('PREFLIGHT '+json.dumps(result))

def train_step(model,opt,scaler,data,indices):
    model.train();b=data.training_batch(indices,model.variant);opt.zero_grad(set_to_none=True)
    with torch.autocast(device_type='cuda',dtype=torch.float16):
        scores,aux=model(b);loss=training_loss(model,data,b,scores,aux)
    if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
    scaler.scale(loss).backward();scaler.unscale_(opt)
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
    if not torch.isfinite(norm):raise RuntimeError('Nonfinite gradient')
    scaler.step(opt);scaler.update();return float(loss.detach())

def benchmark(data):
    measurements={};worst=0.;ids=data.splits['train'][:BATCH]
    for arm in ARMS:
        seed_all(SEEDS[0]);model=Model(arm).to(data.device)
        opt=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.01);scaler=torch.amp.GradScaler('cuda',init_scale=128.)
        for _ in range(3):train_step(model,opt,scaler,data,ids)
        torch.cuda.synchronize();t=time.monotonic()
        for _ in range(6):train_step(model,opt,scaler,data,ids)
        torch.cuda.synchronize();step=(time.monotonic()-t)/6
        t=time.monotonic();predict(model,data,data.splits['validation']);torch.cuda.synchronize();validation=time.monotonic()-t
        estimate=1.3*(math.ceil(len(data.splits['train'])/BATCH)*step+validation)
        measurements[arm]=dict(step_seconds=step,validation_seconds=validation,conservative_epoch_seconds=estimate)
        worst=max(worst,estimate);del model,opt,scaler;torch.cuda.empty_cache()
    epochs=min(24,int((MAX_SECONDS-900-(time.monotonic()-START))/(len(ARMS)*len(SEEDS)*worst)))
    assert epochs>=4,f'Budget insufficient for all arms: {epochs} epochs'
    result=dict(measurements=measurements,max_epochs_per_model=epochs,models=len(ARMS)*len(SEEDS),
        estimated_training_seconds=epochs*len(SEEDS)*sum(x['conservative_epoch_seconds'] for x in measurements.values()),
        hard_timeout_seconds=MAX_SECONDS,batch=BATCH,early_stop_patience=4)
    save('resource_plan.json',result);log('RESOURCE PLAN '+json.dumps(result));return epochs

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--input');parser.add_argument('--preflight-only',action='store_true')
    args=parser.parse_args();OUT.mkdir(exist_ok=True,parents=True)
    if (OUT/'metrics.json').exists():raise RuntimeError('Completed output exists')
    if args.preflight_only:device=torch.device('cpu');torch.set_num_threads(1)
    else:
        if not torch.cuda.is_available():raise RuntimeError('GPU required; no CPU fallback')
        device=torch.device('cuda:0');torch.set_num_threads(2);log('GPU '+torch.cuda.get_device_name(0))
    path=Path(args.input) if args.input else next(p.parent for p in Path('/kaggle/input').rglob('input_manifest.json')
        if json.loads(p.read_text()).get('experiment')=='R3-GRAPH-RESIDUAL')
    data=Data(path,device);preflight(data)
    if args.preflight_only:return
    epochs=benchmark(data);selection=[]
    for seed in SEEDS:
        for arm in ARMS:
            selection.append(fit(data,arm,seed,epochs));save('selection.json',selection)
    evaluate(data,selection);diagnostics(data)


def fit(data,arm,seed,epochs):
    seed_all(seed);rng=np.random.default_rng(seed);model=Model(arm).to(data.device)
    opt=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.01);scaler=torch.amp.GradScaler('cuda',init_scale=128.)
    best=-1.;best_epoch=0;bad=0;history=[]
    for ep in range(1,epochs+1):
        order=rng.permutation(data.splits['train']);losses=[];t=time.monotonic()
        for start in range(0,len(order),BATCH):
            if time.monotonic()-START>MAX_SECONDS-300:raise RuntimeError('Hard time budget, incomplete comparison; do not adopt')
            losses.append(train_step(model,opt,scaler,data,order[start:start+BATCH]))
            if len(losses)%200==0:log(f'{arm}/{seed} epoch{ep} step{len(losses)} loss{np.mean(losses):.4f}')
        ranks,_,_=predict(model,data,data.splits['validation']);score=float(rr(ranks).mean())
        if score>best+1e-12:
            best=score;best_epoch=ep;bad=0
            state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            torch.save(dict(state_dict=state,arm=arm,seed=seed,best_epoch=ep),OUT/f'model_{arm}_{seed}.pt')
        else:bad+=1
        record=dict(epoch=ep,loss=float(np.mean(losses)),validation_mrr25=score,
            physical_weight=float(F.softplus(model.log_physical_weight).detach()),seconds=time.monotonic()-t)
        history.append(record);save(f'history_{arm}_{seed}.json',history);log(f'{arm}/{seed} '+json.dumps(record))
        save('progress.json',dict(stage='training',arm=arm,seed=seed,epoch=ep,max_epochs=epochs,
                                  elapsed_seconds=time.monotonic()-START))
        if ep>=4 and bad>=4:break
    result=dict(arm=arm,seed=seed,best_epoch=best_epoch,validation_mrr25=best,epochs_run=len(history))
    del model,opt,scaler;torch.cuda.empty_cache();return result

def interval(delta,rows):
    parent=list(range(len(rows)));seen={}
    def root(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    for i,r in enumerate(rows):
        for f in ('formula','scaffold'):
            key=(f,r[f])
            if key in seen:parent[root(i)]=root(seen[key])
            else:seen[key]=i
    _,inv=np.unique([root(i) for i in range(len(rows))],return_inverse=True)
    sums=np.bincount(inv,weights=delta);counts=np.bincount(inv)
    rng=np.random.default_rng(20261029);draw=rng.integers(0,len(sums),(2000,len(sums)))
    values=sums[draw].sum(1)/counts[draw].sum(1)
    return dict(delta_mrr25=float(delta.mean()),ci95=np.quantile(values,[.025,.975]).tolist(),n=len(rows),dependency_groups=len(sums))

def evaluate(data,selections):
    ranks={};scores={};neural={};panels={}
    for arm in ARMS:
        for seed in SEEDS:
            checkpoint=torch.load(OUT/f'model_{arm}_{seed}.pt',map_location='cpu',weights_only=True)
            model=Model(arm).to(data.device);model.load_state_dict(checkpoint['state_dict'])
            for split in ('evaluation','riken_transfer'):
                ix=data.splits[split]
                if not len(ix):continue
                key=f'{split}_{arm}_{seed}';ranks[key],scores[key],neural[key]=predict(model,data,ix)
            del model;torch.cuda.empty_cache()
    for split in ('evaluation','riken_transfer'):
        ix=data.splits[split]
        if not len(ix):continue
        physical=[]
        for i in ix:
            s=data.a['physical'][data.offsets[i]:data.offsets[i+1]];t=data.truth[i]
            physical.append(1+int(np.sum(np.delete(s,t)>=s[t]-1e-6)))
        for subset in ('all','hard'):
            mask=np.ones(len(ix),bool) if subset=='all' else data.a['hard'][ix]
            if not mask.any():continue
            rows=[data.panel[i] for i in ix[mask]];arms={};values={}
            for arm in ARMS:
                mat=np.stack([ranks[f'{split}_{arm}_{s}'][mask] for s in SEEDS]);values[arm]=rr(mat)
                arms[arm]=dict(mrr25=float(values[arm].mean()),per_seed=values[arm].mean(1).tolist(),
                               top1=float((mat==1).mean()),recall25=float((mat<=25).mean()))
            pr=np.array(physical)[mask];values['r1']=rr(pr)[None,:]
            arms['r1']=dict(mrr25=float(rr(pr).mean()),top1=float((pr==1).mean()),recall25=float((pr<=25).mean()))
            comparisons={}
            for arm,base in [('joint', 'late'), ('joint_no_energy', 'late'), ('joint', 'joint_no_energy'), ('joint', 'r1'), ('late', 'r1')]:
                diff=values[arm]-values[base];c=interval(diff.mean(0),rows);c['per_seed_delta']=diff.mean(1).tolist()
                comparisons[arm+'_minus_'+base]=c
            panels[split+'/'+subset]=dict(n=len(rows),arms=arms,comparisons=comparisons)
            log('RESULT '+split+'/'+subset+' '+json.dumps(panels[split+'/'+subset]))
    primary=panels['evaluation/all']['comparisons']['joint_minus_late']
    gate=dict(primary_ci_positive=primary['ci95'][0]>0,both_seeds_positive=all(x>0 for x in primary['per_seed_delta']),
        all_nonnegative=panels['evaluation/all']['comparisons']['joint_minus_late']['delta_mrr25']>=0,
        hard_nonnegative=panels['evaluation/hard']['comparisons']['joint_minus_late']['delta_mrr25']>=0,
        beats_r1=panels['evaluation/all']['comparisons']['joint_minus_r1']['delta_mrr25']>0)
    gate['passed']=all(gate.values())
    np.savez_compressed(OUT/'ranks.npz',**ranks);np.savez_compressed(OUT/'scores.npz',**scores)
    np.savez_compressed(OUT/'neural_components.npz',**neural)
    save('evaluation_ids.json',{s:[data.panel[i] for i in data.splits[s]] for s in ('evaluation','riken_transfer')})
    result=dict(status='COMPLETE',experiment=EXPERIMENT,panels=panels,primary=primary,gate=gate,selection=selections,
        oracle_formula=True,shared_r3_benchmark=True,independent_replication=False,not_leaderboard_estimate=True,gpu=torch.cuda.get_device_name(0),
        allocated_gpu_count=torch.cuda.device_count(),used_gpu_index=0,
        torch_version=torch.__version__,numpy_version=np.__version__,kernel_sha256=sha(__file__),
        input_manifest_sha256=sha(data.path/'input_manifest.json'),elapsed_seconds=time.monotonic()-START,
        max_cuda_allocated_bytes=torch.cuda.max_memory_allocated())
    save('metrics.json',result);save('progress.json',dict(stage='COMPLETE',elapsed_seconds=time.monotonic()-START))
    log('COMPLETE '+json.dumps(gate))

if __name__=='__main__':
    try:main()
    except Exception as exc:
        OUT.mkdir(exist_ok=True,parents=True)
        save('failure.json',dict(status='ERROR',error=type(exc).__name__,message=str(exc),elapsed_seconds=time.monotonic()-START))
        raise
