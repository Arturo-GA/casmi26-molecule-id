"""Post-run audit. Recalculate from saved scores; never selects new weights."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r39_common import *
import numpy as np

def expected_metric(scores,truth):
    if truth is None:return np.zeros(4)
    value=scores[truth];above=np.count_nonzero(scores>value+1e-6);equal=np.count_nonzero(abs(scores-value)<=1e-6)
    positions=np.arange(1,equal+1)+above
    return np.array([sum(1/r for r in positions if r<=25)/equal,np.count_nonzero(positions==1)/equal,
        np.count_nonzero(positions<=3)/equal,np.count_nonzero(positions<=25)/equal])

def cluster_ci(deltas,group):
    if deltas.ndim==1:deltas=deltas[:,None]
    names,index,n=np.unique(group,return_inverse=True,return_counts=True);sums=np.zeros((len(names),deltas.shape[1]));np.add.at(sums,index,deltas)
    rng=np.random.default_rng(39039);observations=[]
    for _ in range(50):
        selection=rng.integers(len(names),size=(100,len(names)))
        observations.append(sums[selection].sum(1)/n[selection].sum(1)[:,None])
    return np.quantile(np.concatenate(observations),[.025,.975],axis=0).T

def check_contrast(report,values,control,groups):
    delta=values-control;ci=cluster_ci(delta,groups)
    for i,k in enumerate(METRICS):
        np.testing.assert_allclose(report[k]['delta'],delta[:,i].mean(),rtol=0,atol=1e-12)
        np.testing.assert_allclose(report[k]['ci95'],ci[i],rtol=0,atol=1e-12)

def cpu():
    import pandas as pd,pyarrow as pa
    pa.set_cpu_count(1);pa.set_io_thread_count(1);started=time.monotonic()
    freeze=read(HERE/'RUN_FREEZE.json');complete=read(HERE/'TRAINING_COMPLETE.json');result=read(HERE/'RESULTS.json')
    for p,h in freeze['files'].items():assert sha(ROOT/p)==h,p
    for name,h in read(HERE/'prediction_freeze.json')['files'].items():assert sha(HERE/'predictions'/name)==h,name
    for p,h in result['files'].items():assert sha(HERE/p)==h,p
    for a,h in complete['selected_checkpoint_hashes'].items():assert sha(HERE/f'models/{a}_best.pt')==h
    assert complete['steps']==read(HERE/'prepared.json')['total_steps']==4169
    assert complete['view_presentations_per_arm']==131072 and complete['identity_epochs']==2
    assert read(HERE/'evaluation/label_join.json')['utc']>read(HERE/'prediction_freeze.json')['utc']>complete['utc']
    # Selection must depend only on the frozen internal criterion, including epoch0.
    selected={};initial=None
    for epoch in range(3):
        report=read(HERE/f'evaluation/internal/epoch{epoch:02d}.json');per=load_npz(HERE/f'evaluation/internal/epoch{epoch:02d}_metrics.npz')
        for name,h in report['files'].items():assert sha(HERE/'evaluation/internal'/name)==h
        if epoch==0:initial=report
        for a in ARMS:
            clean=per[a+'__original'];hidden=per[a+'__hide_both'];objective=(clean[:,0].mean()+hidden[:,0].mean())/2
            np.testing.assert_allclose(objective,report['arms'][a]['objective'],rtol=0,atol=1e-12)
            eligible=clean[:,0].mean()>=initial['arms'][a]['clean_mrr']-.01
            if a not in selected or (eligible and objective>selected[a]['objective']+1e-10):selected[a]=dict(epoch=epoch,objective=float(objective))
    for a in ARMS:
        assert selected[a]['epoch']==complete['selection'][a]['epoch'];assert abs(selected[a]['objective']-complete['selection'][a]['objective'])<1e-12
    # Original internal predictions must reproduce the previously saved R34 result.
    indices=np.load(HERE/'inputs/internal_indices.npy')
    original=load_npz(R35/'results/internal_union_20_pretrained_per_query.npz')['metrics'][indices,:4]
    initial_metrics=load_npz(HERE/'evaluation/internal/epoch00_metrics.npz')
    np.testing.assert_allclose(initial_metrics['clean_continue__original'],original,atol=1e-12,rtol=0)
    np.testing.assert_array_equal(initial_metrics['clean_continue__original'],initial_metrics['condition_dropout__original'])
    np.testing.assert_array_equal(initial_metrics['clean_continue__hide_both'],initial_metrics['condition_dropout__hide_both'])
    per=load_npz(HERE/'evaluation/development_metrics.npz');scores=load_npz(HERE/'evaluation/development_scores.npz');closed=load_npz(HERE/'evaluation/closed_scores.npz')
    truth=np.load(HERE/'inputs/development_truth.npy');local=np.load(R34/'inputs/development_ids.npy');pools=read(R34/'inputs/development_pools.json')
    variants=[(a,m) for a in ARMS for m in MODES];recomputed=np.zeros_like(per['primary']);reclosed=np.zeros_like(per['closed'])
    for q in range(4096):
        lo,hi=scores['offsets'][q:q+2];hit=np.flatnonzero(scores['ids'][lo:hi]==truth[q]);index=int(hit[0]) if len(hit) else None
        cl,ch=closed['offsets'][q:q+2];ci=pools[q].index(int(local[q]))
        for v in range(8):
            recomputed[v,q]=expected_metric(scores['scores'][lo:hi,v],index);reclosed[v,q]=expected_metric(closed['scores'][cl:ch,v],ci)
    np.testing.assert_allclose(per['primary'],recomputed,atol=1e-12,rtol=0);np.testing.assert_allclose(per['closed'],reclosed,atol=1e-12,rtol=0)
    roster=pd.read_parquet(HERE/'inputs/development_roster.parquet');groups=roster.scaffold_group.to_numpy();eligible=per['eligible'];base=load_npz(R38/'evaluation/per_query.npz')
    report=read(HERE/'evaluation/development_results.json');contrasts=0
    for v,(a,m) in enumerate(variants):
        s=report['reports'][a+'__'+m];mode=MODES.index(m);control=variants.index(('clean_continue',m))
        check_contrast(s['versus_initial'],per['primary'][v],base['primary'][mode],groups)
        check_contrast(s['versus_clean_continue'],per['primary'][v],per['primary'][control],groups)
        check_contrast(s['closed_versus_initial'],per['closed'][v,eligible],base['conditional'][mode,eligible],groups[eligible])
        check_contrast(s['closed_versus_clean_continue'],per['closed'][v,eligible],per['closed'][control,eligible],groups[eligible]);contrasts+=16
    gain=report['primary_gain'];ci=cluster_ci(per['primary'][7,:,0]-per['primary'][3,:,0],groups)[0]
    np.testing.assert_allclose(gain['ci95'],ci,atol=1e-12,rtol=0)
    guards={k:dict(mrr=bool(per['primary'][4,:,0].mean()>=x[:,0].mean()-.01),top1=bool(per['primary'][4,:,1].mean()>=x[:,1].mean()-.01))
            for k,x in [('initial',base['primary'][0]),('clean_continue',per['primary'][0])]}
    assert guards==report['clean_guards']
    positive=gain['delta']>=.02 and ci[0]>0 and all(all(v.values()) for v in guards.values())
    assert (report['status']=='POSITIVE_ROBUSTNESS_COMPONENT')==positive
    # Recompute actual candidate scores on a predetermined sample.
    fp=np.load(R35/'catalogue/fingerprints.npy',mmap_mode='r');own=np.load(R32/'data/fingerprints_train.npy',mmap_mode='r');features=load_npz(R36/'features/development.npz')
    logits=[np.load(HERE/f'predictions/{a}_{m}.npy',mmap_mode='r') for a,m in variants];ix=sorted(range(4096),key=lambda i:hashlib.sha256(('R39-score-audit|'+str(i)).encode()).hexdigest())[:48]
    checked_scores=0;max_error=0.
    for q in ix:
        lo,hi=features['offsets'][q:q+2];ol,oh=scores['offsets'][q:q+2];cl,ch=closed['offsets'][q:q+2]
        bits=np.unpackbits(fp[features['rep_ids'][lo:hi]],axis=1).astype(float);keys=features['keys'][lo:hi]
        own_bits=np.unpackbits(own[pools[q]],axis=1).astype(float)
        for v in range(8):
            raw=bits@np.asarray(logits[v][q],float);expected=np.array([raw[keys==key].max() for key in scores['ids'][ol:oh]])
            error=float(abs(expected-scores['scores'][ol:oh,v]).max());max_error=max(max_error,error)
            np.testing.assert_allclose(expected,scores['scores'][ol:oh,v],rtol=1e-12,atol=1e-8)
            np.testing.assert_allclose(own_bits@np.asarray(logits[v][q],float),closed['scores'][cl:ch,v],rtol=1e-12,atol=1e-8);checked_scores+=len(expected)+len(pools[q])
    # Independent rank fusion implementation, including protected and unsupported slots.
    ext_scores=load_npz(HERE/'evaluation/external_scores.npz');orders=load_npz(HERE/'evaluation/external_orders.npz');ext=load_npz(HERE/'evaluation/external_metrics.npz')
    cp=read(R37/'inputs/candidate_pools.json');old=load_npz(R37/'predictions/candidate_scores.npz');labels={x['molecule_id']:x for x in read(R10/'upload/labels.json')}
    ext_fp=np.load(R37/'inputs/fingerprints.npy');e_logits={a:np.load(HERE/f'predictions/{a}_external_query.npy') for a in ARMS}
    for q,pool in enumerate(cp):
        lo,hi=orders['offsets'][q:q+2];n=len(pool['identities']);slots=np.flatnonzero([i['supported'] for i in pool['identities']])
        reps=np.array(sorted({r for item in pool['identities'] for r in item['representations']}));lookup={int(r):i for i,r in enumerate(reps)};bits=np.unpackbits(ext_fp[reps],axis=1).astype(float)
        for a in ARMS:
            raw=bits@e_logits[a][q].astype(float);expected=np.array([max(raw[lookup[r]] for r in item['representations']) for item in pool['identities']])
            np.testing.assert_allclose(expected,ext_scores[a][lo:hi],rtol=1e-12,atol=1e-8);checked_scores+=len(expected)
        key=labels[pool['molecule_id']]['key'];keys=[i['key'] for i in pool['identities']];true=keys.index(key) if key in keys else None
        for a in ('base','initial',*ARMS,'solo_clean_continue','solo_condition_dropout'):
            order=np.arange(n,dtype=np.int32);alpha=1. if a.startswith('solo_') else .10
            source=a.removeprefix('solo_');values=old['fp'][lo:hi] if a=='initial' else ext_scores.get(source,np.array([]))[lo:hi]
            if a!='base' and not pool['protected'] and len(slots)>1:
                local_scores=values[slots];ranks=np.array([1+np.count_nonzero(local_scores>s)+.5*(np.count_nonzero(local_scores==s)-1) for s in local_scores])
                rrf=(1-alpha)/(3+np.arange(1,len(slots)+1))+alpha/(3+ranks)
                order[slots]=np.array(sorted(slots,key=lambda i:(-rrf[np.flatnonzero(slots==i)[0]],i)))
            np.testing.assert_array_equal(order,orders[a][lo:hi])
            if a in ('initial',*ARMS):
                # For alpha=.10, even the worst possible neural leader score
                # exceeds the runner-up's maximum; same bound protects slot2.
                np.testing.assert_array_equal(order[slots[:2]],slots[:2])
            rank=0 if true is None else int(np.flatnonzero(order==true)[0])+1
            value=np.array([1/rank if 0<rank<=25 else 0.,rank==1,0<rank<=3,0<rank<=25])
            np.testing.assert_allclose(value,ext[a][q],rtol=0,atol=0);assert rank==ext[a+'_ranks'][q]
    er=read(HERE/'evaluation/external_results.json');rows=ext['evaluation_rows'];g=np.array([labels[cp[q]['molecule_id']]['scaffold'] for q in rows])
    for a in er['reports']:
        for name,other in [('versus_base','base'),('versus_initial_same_alpha','initial'),('versus_clean_continue','clean_continue')]:
            check_contrast(er['reports'][a][name],ext[a][rows],ext[other][rows],g);contrasts+=4
    report=dict(status='PASS_CPU_AUDIT',utc=utc(),seconds=time.monotonic()-started,pinned_sources=len(freeze['files']),
        selected_epochs={a:v['epoch'] for a,v in selected.items()},development_rankings=65536,external_rankings=3072,
        candidate_scores_recomputed=checked_scores,max_candidate_score_error=max_error,bootstrap_intervals_recomputed=contrasts,
        source_and_initial_internal_reproduced=True,results_sha256=sha(HERE/'RESULTS.json'),script_sha256=sha(__file__),
        independent_external_reviewer=False,confirmation_access=False,
        fixed_alpha_preserves_first_two_supported_slots_verified=True,
        environment=dict(python=sys.version,numpy=np.__version__,pandas=pd.__version__,pyarrow=pa.__version__))
    save(HERE/'checks/completed_cpu_audit.json',report);log('CPU_AUDIT_PASS',seconds=report['seconds'])

def gpu():
    import infer,torch
    infer.torch_settings(torch);data=infer.Inputs();stats=read(R34/'inputs/target_statistics.json')
    pairs=np.load(R34/'inputs/development_pairs.npy');ix=np.array(sorted(range(4096),key=lambda i:hashlib.sha256(('R39-replay|'+str(i)).encode()).hexdigest())[:8])
    external=load_npz(R37/'inputs/spectra.npz');ei=np.array(sorted(range(875),key=lambda i:hashlib.sha256(('R39-external-replay|'+str(i)).encode()).hexdigest())[:12]);errors={};changes={}
    initial=torch.load(R34/'models/pretrained_best_internal.pt',map_location='cpu',weights_only=False)['model']
    with torch.inference_mode():
        b=data.batch(pairs[ix].reshape(-1))
        for a in ARMS:
            net=infer.selected_model(a)
            changed=[name for name,v in net.state_dict().items() if not torch.equal(v.cpu(),initial[name])]
            unused=('retrieval.','mask_decoder.','mask_mass.','mask_residual.','mask_intensity.')
            assert not any(name.startswith(unused) for name in changed)
            changes[a]=dict(changed_tensors=len(changed),encoder_changed=any(not name.startswith(('fingerprint.','properties.')) for name in changed),
                fingerprint_changed=any(name.startswith('fingerprint.') for name in changed),properties_changed=any(name.startswith('properties.') for name in changed),
                unused_pretext_heads_unchanged=True)
            for code,m in enumerate(MODES):
                value=infer.corrected(net(infer.masked(b,np.full(len(ix),code))),stats).reshape(len(ix),2,-1).mean(1).cpu().numpy()
                stored=np.load(HERE/f'predictions/{a}_{m}.npy',mmap_mode='r')[ix];err=float(abs(value-stored).max());assert err<1e-4
                errors[a+'__'+m]=err
            v=infer.corrected(net(infer.external_batch(external,ei)),stats).cpu().numpy();stored=np.load(HERE/f'predictions/{a}_external_spectral.npy')
            err=float(abs(v-stored[ei]).max());assert err<1e-4;errors[a+'__external']=err
            sums=np.zeros((512,4096),float);np.add.at(sums,external['query'],stored.astype(float));mean=(sums/np.bincount(external['query'],minlength=512)[:,None]).astype(np.float32)
            np.testing.assert_array_equal(mean,np.load(HERE/f'predictions/{a}_external_query.npy'))
            # Original-vs-hidden no-op for inputs that were already unknown.
            ce=np.load(R38/'inputs/ce_known.npy');ins=np.load(R38/'inputs/instrument_known.npy');clean=np.load(HERE/f'predictions/{a}_original.npy',mmap_mode='r')
            for m,mask in [('hide_ce',~ce),('hide_instrument',~ins),('hide_both',~ce&~ins)]:
                v=np.load(HERE/f'predictions/{a}_{m}.npy',mmap_mode='r');np.testing.assert_array_equal(v[mask],clean[mask])
            del net
    report=dict(status='PASS_GPU_REPLAY_AND_MEAN',utc=utc(),errors=errors,development_query_conditions=64,external_spectra_replayed=24,
        all_external_query_means_reproduced=1024,unknown_input_invariance=True,peak_gpu_gib=torch.cuda.max_memory_allocated()/1024**3,
        cpu_threads=torch.get_num_threads(),script_sha256=sha(__file__),changed_parameters=changes,
        environment=dict(python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,numpy=np.__version__,gpu=torch.cuda.get_device_name(0)))
    save(HERE/'checks/completed_gpu_audit.json',report);log('GPU_AUDIT_PASS',max_error=max(errors.values()))

if __name__=='__main__':
    if '--gpu' in sys.argv:gpu()
    else:cpu()
