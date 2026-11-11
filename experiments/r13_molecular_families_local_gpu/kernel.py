"""R13 — Probabilistic molecular families complementary to physical matching.
Preregistered1-Nov2026 before GPU training or downstream evaluation.

Question: can spectrum-derived family probabilities improve frozen R6+R8 ranking
beyond metadata, extra spectral training, and a query-permutation control?
Families are a soft compatibility signal; no candidate is removed by family.

Data: Zenodo20042904, Luca Cappelletti, CC-BY4.0, pinnedSHA256.
NPC pathways/superclasses and ChemOnt superclasses/classes are COMPUTATIONAL
annotations. First survey found only352annotated R6train identities: no GPU run;
superseded by explicit external-training design, not by lowering that data gate.
Sample at most12000eligible identities by fixed hash, supported neutral structures,
4views maximum, valid explicit adduct and peaks. Drop any NIST provenance marker
and conflicting identity annotations. No NIST data, weights, or atlas.
Exclude identity, formula AND scaffold of ALL R6heldout2741 and R10all512 queries.
R10 labels may be read ONLY to construct those exclusion sets; no R10 spectrum,
prediction, result or calibration weight is read. R10 execution is unaffected.
Family train/early-stop validation split by connected scaffold/formula groups.
Retain labels with>=20positives and>=20negatives in family train only. Missing
annotation levels are masked, not treated as negative labels.

Fixed R6 late backbones seeds8601/8602/8603 encode spectra. No encoder retraining.
For each seed train FOUR MLP heads, same selected molecules, at most60epochs:
1) spectrum+metadata -> family probabilities;
2) metadata only -> families (same zeroed-spectrum architecture/control);
3) spectrum+metadata ->2048Morgan bits (additional-data generic supervision control);
4) structure2048Morgan bits -> families (uniform candidate annotation predictor).
No query's true family, true fingerprint, or matched reference label enters
inference. Candidate families are predicted uniformly from its own structure,
including structures with no external annotation. No source-membership feature.
MLP: inputLayerNorm,256GELU/dropout.1,128GELU,outputlogits. AdamW.001/wd.01,
FP32,batch256,clip1,unweighted BCE averaged by available taxonomy level; fingerprint
uses mean bitBCE. Early stop on external family-validation BCE,patience8,min10epochs.
Three independent seeds; report actual model parameters and epochs, not only caps.

Family score: cosine similarity of centered probabilities, scaled by train-only
Bernoulli variance plus.02 and inverse taxonomy-group size. Same score for metadata
and permuted-query controls. Fingerprint control: probabilistic Tanimoto against
candidate's actual Morgan bits. Permute query predictions within50Da neutral-mass
bins and dominant adduct, separately in calibration/evaluation, fixed seed13103;
report unchanged singleton queries. No label used to form bins or permutations.

Baseline: exactly frozen R6+R8 differential on original R6 candidate pools, paired
with the same local arithmetic as R11. Check base against saved R11scores.
No public0.479pipeline rerun and no claim of gain over it in this pilot.
Calibrate rank fusion separately for each arm on original R6validation1000 only:
(1-w)/(3+base_rank)+w/(3+aux_rank),w={0,.05,.10,.20,.35,.50}.
Choose by average three-seed MRR@25; tie chooses smallerw. w0 returns exact baseline.
Freeze all weights/model hashes before computing evaluation outcomes. Also report
fixedw.20 as sensitivity only; do not switch to it based on test performance.
Original R6Enveda1000/external741 panels already inspected: exploratory transfer,
NOT independent confirmation. Generic-control and family heads see SAME extra data.

Primary: mean three-seed MRR@25 difference families minus frozen baseline on741
external queries. Secondary: families minus metadata/fingerprint/permuted controls,
Enveda and each source, top1 corrections/damage, recall25, family-confidence slices.
Paired2000Poisson bootstrap by connected formula/scaffold, same routine as R8/R11.
Promising only if primary lower95%CI>0,all3seedspositive; semantic-specific advantage
also requires positive lowerCI versus metadata and fingerprint. A failed pilot
does not refute every family architecture; it rejects adoption of this design.
Do not select model size/weights on evaluation. Follow-up confirmation needs new data.

Integrity: input/weight hashes; no held-out training overlap; candidate order and
masked-view invariance; checkpoint exact next-step resume; finite losses/gradients;
weight0 invariance; unchanged candidate sets; independent rank recomputation.
Save raw auxiliary scores, predictions, calibration grid, selections, controls,
baseline drift, vocabulary, manifests and checkpoints for review.

Resources: local RTX5070Ti16GB,CPU1core/thread,6GiB allocator cap. Installed Torch
environment read-only; no RSNA modifications. Initial45–90min including preparation,
benchmark revises estimate before full training. Hard3h runtime; no automatic retry,
no coordinator, extra Kaggle notebook, submission, GitHub push or recurring schedule.

"""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[name]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import ctypes
ctypes.windll.kernel32.GetCurrentProcess.restype=ctypes.c_void_p
ctypes.windll.kernel32.SetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
assert ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.windll.kernel32.GetCurrentProcess(),1)
import argparse,copy,hashlib,importlib.util,json,math,random,time,traceback
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'results';INPUT=HERE/'input_external'
SEEDS=(8601,8602,8603);HEADS=('structure','families','metadata','fingerprint');ARMS=('families','metadata','fingerprint','permuted')
GRID=(0.,.05,.10,.20,.35,.50);START=time.monotonic();BATCH=256
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(n,v):
    p=OUT/n;p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2,allow_nan=False),encoding='utf-8');t.replace(p)
def log(s):print(f'[{time.monotonic()-START:.1f}s] {s}',flush=True)
def stage(name,**kw):save('run_state.json',dict(stage=name,pid=os.getpid(),elapsed_seconds=time.monotonic()-START,updated_unix=time.time(),**kw));log('STAGE '+name+' '+json.dumps(kw))
def checkpoint(p,v):t=p.with_suffix('.tmp');torch.save(v,t);t.replace(p)
def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def seed_all(seed):random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
def guard(deadline):
    if time.time()>deadline:raise RuntimeError('R13 runtime deadline; checkpoints preserved')
class Classifier(nn.Module):
    def __init__(self,d,c):
        super().__init__();self.net=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,256),nn.GELU(),nn.Dropout(.1),nn.Linear(256,128),nn.GELU(),nn.Linear(128,c))
    def forward(self,x):return self.net(x)
def loss_fn(logits,y,mask,groups):
    loss=F.binary_cross_entropy_with_logits(logits,y,reduction='none')
    if mask is None:return loss.mean()
    values=[]
    for ids in groups:
        den=mask[:,ids].sum()
        if den>0:values.append((loss[:,ids]*mask[:,ids]).sum()/den)
    assert values;return torch.stack(values).mean()
def train_step(model,opt,x,y,mask,groups):
    model.train();opt.zero_grad(set_to_none=True);loss=loss_fn(model(x),y,mask,groups)
    assert torch.isfinite(loss),'Nonfinite family loss';loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
    return float(loss.detach())
def preflight(device):
    seed_all(13100);model=Classifier(20,7).to(device);opt=torch.optim.AdamW(model.parameters(),lr=.001)
    x=torch.randn(12,20,device=device);y=torch.randint(0,2,(12,7),device=device).float();mask=torch.ones_like(y);groups=[torch.arange(7,device=device)]
    model.eval()
    with torch.no_grad():
        torch.testing.assert_close(model(x.flip(0)),model(x).flip(0),atol=1e-5,rtol=1e-5)
        b=loss_fn(model(x),y,mask,groups);m=mask.clone();m[:,-1]=0;changed=y.clone();changed[:,-1]=1-changed[:,-1]
        torch.testing.assert_close(loss_fn(model(x),changed,m,groups),loss_fn(model(x),y,m,groups),atol=0,rtol=0)
    train_step(model,opt,x,y,mask,groups);p=OUT/'preflight.pt'
    checkpoint(p,dict(model=model.state_dict(),optimizer=opt.state_dict(),cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(device)))
    a=train_step(model,opt,x,y,mask,groups);expected=copy.deepcopy(model.state_dict())
    other=Classifier(20,7).to(device);o=torch.optim.AdamW(other.parameters(),lr=.001);ck=torch.load(p,map_location=device,weights_only=True)
    other.load_state_dict(ck['model']);o.load_state_dict(ck['optimizer']);torch.set_rng_state(ck['cpu_rng'].cpu());torch.cuda.set_rng_state(ck['cuda_rng'].cpu(),device)
    b=train_step(other,o,x,y,mask,groups);assert abs(a-b)<1e-6
    for k,v in other.state_dict().items():torch.testing.assert_close(v,expected[k],atol=1e-6,rtol=1e-6)
    p.unlink();save('gpu_preflight.json',dict(status='PASS',device=str(device),resume_next_loss_difference=abs(a-b),invariants=['row_order','masked_annotation']))
    log('GPU PREFLIGHT PASS')
@torch.inference_mode()
def validation_loss(model,x,y,mask,groups,ids):
    model.eval();total=0.;n=0
    for start in range(0,len(ids),512):
        take=ids[start:start+512];v=loss_fn(model(x[take]),y[take],mask[take] if mask is not None else None,groups);total+=float(v)*len(take);n+=len(take)
    return total/n
def fit_head(name,seed,x,y,mask,groups,fit,val,deadline):
    seed_all(seed+13000);rng=np.random.default_rng(seed+13000);model=Classifier(x.shape[1],y.shape[1]).to(x.device)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    mean=x[fit].mean(0);std=x[fit].std(0).clamp_min(.05);x=(x-mean)/std
    best=float('inf');bad=0;history=[];best_epoch=0;start_epoch=1;tag=f'{name}_{seed}';last=OUT/f'last_{tag}.pt'
    if last.exists():
        ck=torch.load(last,map_location=x.device,weights_only=False);assert ck['kernel_sha256']==sha(__file__)
        model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);rng.bit_generator.state=ck['rng'];torch.set_rng_state(ck['cpu_rng'].cpu());torch.cuda.set_rng_state(ck['cuda_rng'].cpu(),x.device)
        best=ck['best'];bad=ck['bad'];history=ck['history'];best_epoch=ck['best_epoch'];start_epoch=ck['epoch']+1
    for epoch in range(start_epoch,61):
        t=time.monotonic();order=rng.permutation(fit.cpu().numpy());trainloss=0.;steps=0
        for start in range(0,len(order),BATCH):
            guard(deadline);ids=torch.tensor(order[start:start+BATCH],device=x.device)
            trainloss+=train_step(model,opt,x[ids],y[ids],mask[ids] if mask is not None else None,groups);steps+=1
        value=validation_loss(model,x,y,mask,groups,val)
        if value<best-1e-7:
            best=value;bad=0;best_epoch=epoch
            checkpoint(OUT/f'model_{tag}.pt',dict(state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},mean=mean.cpu(),std=std.cpu(),input_dim=x.shape[1],output_dim=y.shape[1],epoch=epoch,name=name,seed=seed,kernel_sha256=sha(__file__)))
        else:bad+=1
        row=dict(epoch=epoch,train_bce=trainloss/steps,validation_bce=value,seconds=time.monotonic()-t);history.append(row)
        save(f'history_{tag}.json',history)
        checkpoint(last,dict(model=model.state_dict(),optimizer=opt.state_dict(),rng=copy.deepcopy(rng.bit_generator.state),cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(x.device),
            kernel_sha256=sha(__file__),epoch=epoch,best=best,best_epoch=best_epoch,bad=bad,history=history))
        if epoch==1 or epoch%5==0:log('EPOCH '+tag+' '+json.dumps(row))
        if epoch>=10 and bad>=8:break
    save(f'selection_{tag}.json',dict(name=name,seed=seed,best_epoch=best_epoch,epochs_run=len(history),validation_bce=best,parameters=sum(p.numel() for p in model.parameters())))
    del model,opt,x;torch.cuda.empty_cache()
def load_head(name,seed,device):
    ck=torch.load(OUT/f'model_{name}_{seed}.pt',map_location=device,weights_only=True);assert ck['kernel_sha256']==sha(__file__)
    model=Classifier(ck['input_dim'],ck['output_dim']).to(device);model.load_state_dict(ck['state_dict']);model.eval()
    return model,ck['mean'],ck['std']
@torch.inference_mode()
def probabilities(head,x):
    model,mean,std=head;out=[]
    for start in range(0,len(x),1024):out.append(model((x[start:start+1024].float()-mean)/std).sigmoid())
    return torch.cat(out)

def rr(r):return np.where(r<=25,1./r,0.)
def rank(scores,truth):
    if truth<0:return 10**9
    return 1+int(np.count_nonzero(np.delete(scores,truth)>=scores[truth]-1e-6))
def rank_positions(scores):return 1+np.searchsorted(np.sort(-scores),-scores,side='left')
def fused(base,aux,weight):
    if weight==0:return base.copy()
    return ((1-weight)/(3+rank_positions(base))+weight/(3+rank_positions(aux))).astype(np.float64)
def fusion_preflight():
    base=np.array([2.,1.,-1.,0.]);aux=np.array([-.5,.5,.2,.2]);order=np.array([2,0,3,1])
    np.testing.assert_array_equal(fused(base,aux,0),base)
    for weight in GRID:
        a=fused(base,aux,weight);np.testing.assert_array_equal(fused(base[order],aux[order],weight),a[order]);assert np.isfinite(a).all()
    assert rank(fused(base,aux,0),0)==1 and rank(base,-1)==10**9
    assert rank(np.ones(4),0)==4
    save('fusion_preflight.json',dict(status='PASS',invariants=['weight_zero_exact_baseline','candidate_order','missing_truth','conservative_ties']))

def calibrate(rows,qids,offsets,r11):
    is_cal=np.array([r['split']=='validation' for r in rows]);ids=np.flatnonzero(is_cal)
    with np.load(ROOT/'r6_multiview_transfer_gpu/upload/arrays.npz') as z:truth=z['truth'][qids[ids]]
    assert len(ids)==1000;grid={a:{str(w):[] for w in GRID} for a in ARMS}
    for seed in SEEDS:
        with np.load(OUT/f'scores_{seed}.npz') as archive:
            z={k:archive[k] for k in archive.files}
            for arm in ARMS:
                for weight in GRID:
                    ranks=[]
                    for j,i in enumerate(ids):
                        lo,hi=offsets[i:i+2];ranks.append(rank(fused(z['base'][lo:hi],z[arm][lo:hi],weight),truth[j]))
                    grid[arm][str(weight)].append(float(rr(np.array(ranks)).mean()))
    weights={a:max(GRID,key=lambda w:(np.mean(grid[a][str(w)]),-w)) for a in ARMS}
    model_hashes={f'model_{a}_{s}.pt':sha(OUT/f'model_{a}_{s}.pt') for a in HEADS for s in SEEDS}
    score_hashes={f'scores_{s}.npz':sha(OUT/f'scores_{s}.npz') for s in SEEDS}
    save('calibration.json',dict(weights=weights,grid=grid,queries=len(ids),criterion='mean three-seed validation MRR25; ties smaller weight',
        model_hashes=model_hashes,score_hashes=score_hashes,frozen_before_evaluation=True,updated_unix=time.time()))
    log('FUSION WEIGHTS FROZEN '+json.dumps(weights))

def evaluate(rows,qids,offsets,r11):
    calibration=read(OUT/'calibration.json');weights=calibration['weights']
    for name,value in calibration['model_hashes'].items():assert sha(OUT/name)==value
    for name,value in calibration['score_hashes'].items():assert sha(OUT/name)==value
    is_cal=np.array([r['split']=='validation' for r in rows]);ids=np.flatnonzero(~is_cal);test_rows=[rows[i] for i in ids]
    with np.load(ROOT/'r6_multiview_transfer_gpu/upload/arrays.npz') as z:truth=z['truth'][qids[ids]]
    names=('baseline',)+ARMS;ranks={a:[] for a in names};fixed={a:[] for a in ARMS};audits=0;confidence=[]
    for seed in SEEDS:
        results={a:[] for a in names};sens={a:[] for a in ARMS};flat={a:[] for a in names}
        with np.load(OUT/f'scores_{seed}.npz') as archive:
            z={k:archive[k] for k in archive.files}
            confidence.append(z['family_confidence'][ids])
            for j,i in enumerate(ids):
                lo,hi=offsets[i:i+2];base=z['base'][lo:hi];t=truth[j]
                for name in names:
                    value=base if name=='baseline' else fused(base,z[name][lo:hi],weights[name])
                    result=rank(value,t);independent=10**9 if t<0 else 1+sum(float(value[k])>=float(value[t]-1e-6) for k in range(len(value)) if k!=t)
                    assert result==independent,(seed,name,int(i));audits+=1;results[name].append(result);flat[name].append(value)
                    if name!='baseline':sens[name].append(rank(fused(base,z[name][lo:hi],.20),t))
                    if name!='baseline' and weights[name]==0:assert result==results['baseline'][-1]
            for name in names:ranks[name].append(np.array(results[name],np.int64))
            for name in ARMS:fixed[name].append(np.array(sens[name],np.int64))
            np.savez_compressed(OUT/f'evaluation_{seed}.npz',qids=qids[ids],offsets=np.r_[0,np.cumsum(np.diff(offsets)[ids])],
                **{a+'_ranks':np.array(v,np.int64) for a,v in results.items()},**{a+'_scores':np.concatenate(v) for a,v in flat.items()})
    ranks={a:np.stack(v) for a,v in ranks.items()};values={a:rr(v) for a,v in ranks.items()};fixed={a:rr(np.stack(v)) for a,v in fixed.items()}
    src=np.array([r['source'] for r in test_rows]);masks=dict(ood=src!='enveda-180',enveda=src=='enveda-180',multiview=np.array([r['n_views']>=2 for r in test_rows]))
    conf=np.mean(confidence,axis=0);masks['low_entropy']=conf>=.75;masks['higher_entropy']=conf<.75
    for s in sorted(set(src)):masks['source_'+s]=src==s
    contrasts=[('families','baseline'),('families','metadata'),('families','fingerprint'),('families','permuted'),('fingerprint','baseline'),('metadata','baseline')]
    panels={}
    for name,mask in masks.items():
        if not mask.any():continue
        subset=[r for r,k in zip(test_rows,mask) if k]
        comparisons={a+'_minus_'+b:r11.paired_interval(values[a][:,mask]-values[b][:,mask],subset) for a,b in contrasts}
        panels[name]=dict(n=int(mask.sum()),arms={a:dict(mrr25=float(v[:,mask].mean()),per_seed=v[:,mask].mean(1).tolist(),
            top1=float((ranks[a][:,mask]==1).mean()),recall25=float((ranks[a][:,mask]<=25).mean()),
            top1_fixed_per_seed=(((ranks[a][:,mask]==1)&(ranks['baseline'][:,mask]!=1)).sum(1)).tolist(),
            top1_lost_per_seed=(((ranks[a][:,mask]!=1)&(ranks['baseline'][:,mask]==1)).sum(1)).tolist()) for a,v in values.items()},
            comparisons=comparisons,fixed_weight_020_sensitivity={a:float(v[:,mask].mean()) for a,v in fixed.items()})
    primary=panels['ood']['comparisons']['families_minus_baseline'];meta=panels['ood']['comparisons']['families_minus_metadata'];finger=panels['ood']['comparisons']['families_minus_fingerprint']
    promising=primary['ci95'][0]>0 and min(primary['per_seed_delta'])>0
    report=dict(status='COMPLETE_AUDITED',experiment='R13-MOLECULAR-FAMILIES',primary=primary,panels=panels,fusion_weights=weights,
        promising_for_new_confirmation=promising,semantic_specific_advantage=promising and meta['ci95'][0]>0 and finger['ci95'][0]>0,
        audit=dict(status='PASS',independently_recomputed_ranks=audits,model_score_hashes_unchanged=True,zero_weight_exact_baseline=True),
        exploratory_reused_panels=True,independent_confirmation=False,public_0479_tested=False,competition_submission=False,
        selection=[read(OUT/f'selection_{h}_{s}.json') for s in SEEDS for h in HEADS],kernel_sha256=sha(__file__),elapsed_seconds=time.monotonic()-START,
        limitations=['Labels computational, not curated','R6 representations frozen; not a test of all family architectures','Entropy is not calibrated correctness','External training excludes heldout formula/scaffold; support is narrower than full chemical universe'])
    save('metrics.json',report);save('evaluation_rows.json',test_rows);log('R13 COMPLETE '+json.dumps(dict(primary=primary,promising=promising,semantic_specific=report['semantic_specific_advantage'])))

def verified():
    manifest=read(HERE/'build_manifest.json');assert sha(__file__)==manifest['kernel_sha256']
    for name,expected in manifest['pins'].items():assert sha(ROOT.parent/name)==expected,name
    ext=read(INPUT/'manifest.json');assert ext['R6_R10_identity_formula_scaffold_overlap']==0
    for name,value in ext['files'].items():assert sha(INPUT/name)==value,name
    r6=ROOT/'r6_multiview_transfer_gpu/upload'
    for name,value in read(r6/'input_manifest.json')['files'].items():assert sha(r6/name)==value,name
    return manifest

@torch.inference_mode()
def encode_views(module,seed,a,device,deadline,label):
    model=module.Model('late').to(device);ck=torch.load(ROOT/f'r6_multiview_transfer_gpu/remote_output/model_late_{seed}.pt',map_location=device,weights_only=True)
    model.load_state_dict(ck['state_dict']);model.eval();del ck;values=[]
    for start in range(0,len(a['spectra']),32):
        guard(deadline);end=start+32;p,m,v=(torch.tensor(a[k][start:end],device=device) for k in ('spectra','metadata','view_valid'))
        with torch.autocast(device_type='cuda',dtype=torch.float16):z,_=model.spectrum(p,m,v)
        values.append(F.normalize(z.float(),dim=-1).cpu().numpy())
        if start%4096==0:log(f'ENCODE {label} {seed} {start}/{len(a["spectra"])}')
    z=np.concatenate(values);meta=(a['metadata']*a['view_valid'][:,:,None]).sum(1)/a['view_valid'].sum(1)[:,None]
    result=np.c_[z,meta].astype(np.float32);assert np.isfinite(result).all();del model;torch.cuda.empty_cache();return result

@torch.inference_mode()
def baseline(r11,seed,qids,device):
    config=dict(r6=str(ROOT/'r6_multiview_transfer_gpu/upload'),r8=str(ROOT/'r8_physical_evidence_gpu/upload'),cache=str(ROOT/'r11_physical_controls_local_gpu/cache'))
    cache=r11.OriginalCache(config,seed,device);flat=np.concatenate([np.arange(cache.offsets[i],cache.offsets[i+1]) for i in qids]);q=np.repeat(qids,cache.counts[qids]);res=[]
    model=r11.Head().to(device);ck=torch.load(ROOT/f'r8_physical_evidence_gpu/remote_output/model_differential_{seed}.pt',map_location=device,weights_only=True);model.load_state_dict(ck['state_dict']);model.eval()
    for start in range(0,len(flat),2048):res.append(model(cache.batch(q[start:start+2048],flat[start:start+2048],'differential')).cpu().numpy())
    result=np.array(cache.base[flat])+np.concatenate(res);is_eval=np.array([cache.panel[i]['split']!='validation' for i in qids]);mask=np.repeat(is_eval,cache.counts[qids])
    with np.load(ROOT/f'r11_physical_controls_local_gpu/results/evaluation_differential_{seed}.npz') as old:
        np.testing.assert_array_equal(old['ids'],qids[is_eval]);drift=float(np.abs(result[mask]-old['scores']).max());assert drift<2e-5,drift
    save(f'baseline_audit_{seed}.json',dict(status='PASS',max_score_drift_vs_R11=drift,candidates_unchanged=True))
    del cache,model,ck;torch.cuda.empty_cache();return result

def benchmark(x,fp,y,mask,groups,fit,val,device,deadline):
    seed_all(13109);measure={}
    for name in HEADS:
        xx=fp if name=='structure' else x.clone() if name=='metadata' else x
        if name=='metadata':xx[:,:384]=0
        yy=fp if name=='fingerprint' else y;mm=None if name=='fingerprint' else mask
        model=Classifier(xx.shape[1],yy.shape[1]).to(device);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01);ids=fit[:BATCH]
        for _ in range(2):train_step(model,opt,xx[ids].float(),yy[ids],mm[ids] if mm is not None else None,groups)
        torch.cuda.synchronize();t=time.monotonic()
        for _ in range(6):train_step(model,opt,xx[ids].float(),yy[ids],mm[ids] if mm is not None else None,groups)
        torch.cuda.synchronize();step_seconds=(time.monotonic()-t)/6
        t=time.monotonic();validation_loss(model,xx.float(),yy,mm,groups,val);seconds_val=time.monotonic()-t
        measure[name]=dict(step_seconds=step_seconds,validation_seconds=seconds_val,epoch_seconds=1.5*(math.ceil(len(fit)/BATCH)*step_seconds+seconds_val))
        del model,opt;torch.cuda.empty_cache()
    estimate=3*60*sum(v['epoch_seconds'] for v in measure.values())+600
    report=dict(status='PASS',models=12,max_epochs=60,measurements=measure,estimated_upper_remaining_seconds=estimate,hard_timeout_seconds=10800)
    save('resource_plan.json',report);log('RESOURCE PLAN '+json.dumps(report));assert estimate<deadline-time.time(),'Matched full experiment exceeds budget'

def permutation(meta,is_cal):
    rng=np.random.default_rng(13103);out=np.arange(len(meta));neutral=np.floor(meta[:,1]*1000/50).astype(int);ad=np.argmax(meta[:,7:],axis=1)
    bins={}
    for i,key in enumerate(zip(is_cal.tolist(),neutral.tolist(),ad.tolist())):bins.setdefault(key,[]).append(i)
    for ids in bins.values():out[ids]=rng.permutation(ids)
    assert np.array_equal(is_cal,is_cal[out]) and np.array_equal(neutral,neutral[out]) and np.array_equal(ad,ad[out])
    save('permutation_audit.json',dict(status='PASS',queries=len(out),moved=int(np.sum(out!=np.arange(len(out)))),singleton_queries=sum(len(v)==1 for v in bins.values()),mass_bin_da=50,calibration_evaluation_separate=True))
    return out

@torch.inference_mode()
def score_aux(seed,x,catalogue_fp,cids,offsets,prior,group_ids,perm,device,deadline):
    q=torch.tensor(x,device=device);qm=q.clone();qm[:,:384]=0
    hf=load_head('families',seed,device);hm=load_head('metadata',seed,device);hs=load_head('structure',seed,device);hb=load_head('fingerprint',seed,device)
    pf=probabilities(hf,q);pm=probabilities(hm,qm);pb=probabilities(hb,q)
    safe=pf.clamp(1e-6,1-1e-6);confidence=1-(-(safe*safe.log()+(1-safe)*(1-safe).log())).mean(1)/math.log(2)
    unique=np.unique(cids);cf=probabilities(hs,catalogue_fp[torch.tensor(unique,device=device)].float())
    inv=np.full(len(catalogue_fp),-1,np.int64);inv[unique]=np.arange(len(unique));qi=np.repeat(np.arange(len(x)),np.diff(offsets))
    p=torch.tensor(prior,device=device);g=np.asarray(group_ids);gw=np.array([1/np.sum(g==v) for v in g],np.float32)
    scale=torch.tensor(np.sqrt(gw),device=device)/torch.sqrt(p*(1-p)+.02)
    def family_vector(a):return F.normalize((a-p)*scale,dim=-1)
    pf=family_vector(pf);pm=family_vector(pm);cf=family_vector(cf);pp=pf[torch.tensor(perm,device=device)]
    output={arm:np.empty(len(cids),np.float32) for arm in ARMS}
    for start in range(0,len(cids),1024):
        guard(deadline);end=start+1024;row=torch.tensor(qi[start:end],device=device);mid=torch.tensor(cids[start:end],device=device,dtype=torch.long);ci=torch.tensor(inv[cids[start:end]],device=device)
        for name,v in (('families',pf),('metadata',pm),('permuted',pp)):output[name][start:end]=(v[row]*cf[ci]).sum(-1).cpu().numpy()
        bits=catalogue_fp[mid].float();soft=pb[row];inter=(soft*bits).sum(-1);output['fingerprint'][start:end]=(inter/(soft.sum(-1)+bits.sum(-1)-inter).clamp_min(1e-6)).cpu().numpy()
    # Permutation of candidate order must commute with pointwise scores.
    sample=np.arange(min(64,len(cids)));rev=sample[::-1].copy();mi=torch.tensor(inv[cids[rev]],device=device);qq=torch.tensor(qi[rev],device=device)
    np.testing.assert_allclose((pf[qq]*cf[mi]).sum(-1).cpu().numpy(),output['families'][rev],atol=1e-6,rtol=1e-6)
    assert all(np.isfinite(v).all() for v in output.values());output['family_confidence']=confidence.cpu().numpy()
    del hf,hm,hs,hb,q,qm,pf,pm,pb,cf,pp;torch.cuda.empty_cache();return output

def make_inputs():
    with np.load(INPUT/'arrays.npz') as z:external={k:z[k] for k in z.files}
    r6dir=ROOT/'r6_multiview_transfer_gpu/upload';panel=read(r6dir/'panel.json');qids=np.array([i for i,r in enumerate(panel) if r['split']!='train'],np.int64)
    with np.load(r6dir/'arrays.npz') as z:
        held={k:z[k][qids] for k in ('spectra','metadata','view_valid')};original_offsets=z['offsets'];original_cids=z['cand_ids'];fpbits=z['fp_bits']
    counts=np.diff(original_offsets)[qids];offsets=np.r_[0,np.cumsum(counts)];cids=np.concatenate([original_cids[original_offsets[i]:original_offsets[i+1]] for i in qids]);rows=[panel[i] for i in qids]
    return external,held,fpbits,qids,offsets,cids,rows

def real_data_preflight(device):
    with np.load(INPUT/'arrays.npz') as z:
        ids=z['fit'][:8];p=torch.tensor(z['spectra'][ids],device=device);m=torch.tensor(z['metadata'][ids],device=device);v=torch.tensor(z['view_valid'][ids],device=device)
        bits=torch.tensor(np.unpackbits(z['fp_bits'][ids],axis=1),device=device,dtype=torch.float32)
        y=torch.tensor(z['y'][ids],device=device);mask=torch.tensor(z['mask'][ids],device=device);g=z['group_ids']
    r6=load_module('r13_preflight_r6',ROOT/'r8_physical_evidence_gpu/upload/r6_frozen.py');model=r6.Model('late').to(device)
    ck=torch.load(ROOT/'r6_multiview_transfer_gpu/remote_output/model_late_8601.pt',map_location=device,weights_only=True);model.load_state_dict(ck['state_dict']);model.eval();del ck
    # Make last view masked, then alter it radically; valid measurements must not change.
    v=v.clone();v[:,-1]=False
    with torch.no_grad():
        q,_=model.spectrum(p,m,v);q2,_=model.spectrum(p.flip(1),m.flip(1),v.flip(1));torch.testing.assert_close(q,q2,atol=2e-5,rtol=2e-5)
        pp=p.clone();mm=m.clone();pp[:,-1]=1.;mm[:,-1]=1.;q3,_=model.spectrum(pp,mm,v);torch.testing.assert_close(q,q3,atol=2e-5,rtol=2e-5)
        x=torch.cat([F.normalize(q.float(),dim=-1),(m*v[:,:,None]).sum(1)/v.sum(1)[:,None]],1)
    groups=[torch.tensor(np.flatnonzero(g==i),device=device) for i in np.unique(g)];losses={}
    del model;torch.cuda.empty_cache()
    for name in HEADS:
        xx=bits if name=='structure' else x.clone()
        if name=='metadata':xx[:,:384]=0
        yy=bits if name=='fingerprint' else y;mm=None if name=='fingerprint' else mask
        head=Classifier(xx.shape[1],yy.shape[1]).to(device);opt=torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.01)
        losses[name]=train_step(head,opt,xx,yy,mm,groups);del head,opt
    torch.cuda.empty_cache();save('real_data_preflight.json',dict(status='PASS',queries=8,labels=len(g),losses=losses,view_order_invariant=True,masked_view_invariant=True))
    log('REAL DATA GPU PREFLIGHT PASS '+json.dumps(losses))

def main():
    import msvcrt,platform,sys
    parser=argparse.ArgumentParser();parser.add_argument('--preflight-only',action='store_true');args=parser.parse_args();OUT.mkdir(exist_ok=True)
    lock=(HERE/'run.lock').open('a+b');lock.seek(0)
    if not lock.read(1):lock.write(b'0');lock.flush()
    lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    assert not (OUT/'metrics.json').exists(),'Completed R13; refuse duplicate'
    manifest=verified();torch.set_num_threads(1);torch.set_num_interop_threads(1);assert torch.cuda.is_available();torch.cuda.set_device(0);device=torch.device('cuda',0)
    torch.cuda.set_per_process_memory_fraction(min(1.,6*1024**3/torch.cuda.get_device_properties(0).total_memory),0);preflight(device)
    # Full pipeline helper checks, independent of training data or outputs.
    fusion_preflight();real_data_preflight(device)
    if args.preflight_only:return
    deadline=time.time()+10800;save('run_identity.json',dict(kernel_sha256=sha(__file__),pid=os.getpid(),gpu=torch.cuda.get_device_name(0),torch=torch.__version__,numpy=np.__version__,
        python=sys.executable,platform=platform.platform(),cpu_affinity_mask=1,cpu_threads=1,gpu_allocator_cap_gib=6,started_unix=time.time(),deadline_unix=deadline))
    external,held,fpbits,qids,offsets,cids,rows=make_inputs();np.savez_compressed(OUT/'ranking_layout.npz',qids=qids,offsets=offsets,cids=cids)
    r11=load_module('frozen_r11',ROOT/'r11_physical_controls_local_gpu/kernel.py');r6=r11.dependency(ROOT/'r8_physical_evidence_gpu/upload')
    fit=torch.tensor(external['fit'],device=device);val=torch.tensor(external['validation'],device=device)
    fp=torch.tensor(np.unpackbits(external['fp_bits'],axis=1),device=device,dtype=torch.float32);y=torch.tensor(external['y'],device=device);mask=torch.tensor(external['mask'],device=device)
    group_ids=external['group_ids'];groups=[torch.tensor(np.flatnonzero(group_ids==g),device=device) for g in np.unique(group_ids)]
    prior=((y[fit]*mask[fit]).sum(0)/mask[fit].sum(0).clamp_min(1)).cpu().numpy();save('prior.json',dict(prior=prior.tolist(),group_ids=group_ids.tolist(),computed_from='external family_train only'))
    cache=HERE/'cache';cache.mkdir(exist_ok=True)
    for seed in SEEDS:
        stage('ENCODING',seed=seed);xe=encode_views(r6,seed,external,device,deadline,'external');xh=encode_views(r6,seed,held,device,deadline,'heldout');np.save(cache/f'held_{seed}.npy',xh)
        x=torch.tensor(xe,device=device)
        if seed==SEEDS[0]:benchmark(x,fp,y,mask,groups,fit,val,device,deadline)
        for name in HEADS:
            stage('TRAINING',seed=seed,head=name)
            xx=fp if name=='structure' else x.clone() if name=='metadata' else x
            if name=='metadata':xx[:,:384]=0
            fit_head(name,seed,xx,fp if name=='fingerprint' else y,None if name=='fingerprint' else mask,groups,fit,val,deadline)
        del x,xe,xh;torch.cuda.empty_cache()
    models={f'model_{h}_{s}.pt':sha(OUT/f'model_{h}_{s}.pt') for s in SEEDS for h in HEADS};save('training_complete.json',dict(models=12,hashes=models,updated_unix=time.time()))
    del fp,y,mask;torch.cuda.empty_cache();catalogue_fp=torch.tensor(np.unpackbits(fpbits,axis=1),device=device,dtype=torch.float16);del fpbits
    is_cal=np.array([r['split']=='validation' for r in rows]);base_meta=(held['metadata']*held['view_valid'][:,:,None]).sum(1)/held['view_valid'].sum(1)[:,None];perm=permutation(base_meta,is_cal)
    for seed in SEEDS:
        guard(deadline);stage('SCORING',seed=seed);base=baseline(r11,seed,qids,device);aux=score_aux(seed,np.load(cache/f'held_{seed}.npy'),catalogue_fp,cids,offsets,prior,group_ids,perm,device,deadline)
        np.savez_compressed(OUT/f'scores_{seed}.npz',base=base,**aux)
    del catalogue_fp;torch.cuda.empty_cache();stage('CALIBRATING');calibrate(rows,qids,offsets,r11)
    stage('EVALUATING_AND_AUDITING');evaluate(rows,qids,offsets,r11)
    save('completion.json',dict(status='COMPLETE_AUDITED',elapsed_seconds=time.monotonic()-START,peak_cuda_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,
        peak_cuda_reserved_gib=torch.cuda.max_memory_reserved()/1024**3,output_sha256={p.name:sha(p) for p in OUT.iterdir() if p.suffix in ('.npz','.pt')},competition_submission=False))
    stage('COMPLETE_AUDITED')

if __name__=='__main__':
    try:main()
    except Exception as exc:
        OUT.mkdir(exist_ok=True);save('failure.json',dict(error=repr(exc),traceback=traceback.format_exc(),elapsed_seconds=time.monotonic()-START));stage('FAILED',error=repr(exc));raise
