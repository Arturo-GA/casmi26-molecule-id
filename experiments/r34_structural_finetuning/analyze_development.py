"""Fixed final metrics; no checkpoint or hyperparameter selection from development."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r34_common import *
import numpy as np,pandas as pd,pyarrow as pa
sys.path.append(str(PROBE))
from metrics import average_precision,rank_scores,bootstrap_delta
pa.set_cpu_count(1);pa.set_io_thread_count(1)

def main():
    assert not (HERE/'development_results.json').exists();start=time.monotonic()
    cfg=read(HERE/'config.json');stats=read(HERE/'inputs/target_statistics.json');evaluated=read(HERE/'evaluation/development/best_internal.json')
    for name,digest in evaluated['files'].items():assert sha(HERE/name)==digest,name
    ids=np.load(HERE/'inputs/development_ids.npy');meta=pd.read_parquet(HERE/'inputs/metadata.parquet');dev=meta.iloc[ids].reset_index(drop=True)
    fp=np.load(R32/'data/fingerprints_train.npy',mmap_mode='r');y=np.unpackbits(fp[ids],axis=1).astype(bool)
    props=np.load(R32/'data/properties_train.npy',mmap_mode='r')[ids];prop_y=(np.log1p(props)-np.array(stats['property_mean']))/np.array(stats['property_std'])
    pools=read(HERE/'inputs/development_pools.json');sizes=np.array(list(map(len,pools)));eligible=sizes>=2;groups=dev.scaffold_group.to_numpy()
    perm=np.load(PROBE/'inputs/development_permutation.npy');swappable=np.load(PROBE/'inputs/development_swappable.npy')
    assert np.array_equal(ids,np.load(PROBE/'inputs/identities.npy')[np.load(PROBE/'inputs/split.npy')==2])
    report_fp=np.array(stats['fp_reporting'])&(y.sum(0)>0)&(y.sum(0)<len(y));fitn=read(HERE/'prepared.json')['fit_identities']
    prop_support=np.array(stats['property_positive_count']);report_prop=(prop_support>=20)&(prop_support<=fitn-20)&((props>0).sum(0)>0)&((props>0).sum(0)<len(props))
    pop=np.array([i.bit_count() for i in range(256)],np.uint8);ones=pop[fp].sum(1);close=np.zeros(len(ids),bool);oracle=[];chance=[]
    for q,pool in enumerate(pools):
        pool=np.asarray(pool,int);true=int(np.flatnonzero(pool==ids[q])[0]);assert (meta.iloc[pool].formula.to_numpy()==dev.iloc[q].formula).all()
        inter=pop[fp[pool]&fp[ids[q]]].sum(1);similarity=inter/np.maximum(ones[pool]+ones[ids[q]]-inter,1)
        close[q]=bool(((pool!=ids[q])&(meta.iloc[pool].scaffold_group.to_numpy()==dev.iloc[q].scaffold_group)&(similarity>=.65)).any())
        oracle.append(rank_scores(np.all(fp[pool]==fp[ids[q]],axis=1).astype(float),true));chance.append(rank_scores(np.zeros(len(pool)),true))
    summaries={};per_id={};properties={};freq=np.array(stats['fp_frequency']);prior=np.log(freq/(1-freq))
    outdir=HERE/'evaluation/development';outdir.mkdir(exist_ok=True)
    for arm in cfg['arms']+['frequency_prior']:
        if arm=='frequency_prior':
            logits=np.broadcast_to(prior,y.shape);prop_pred=np.zeros_like(prop_y);ranks=[]
            for q,pool in enumerate(pools):ranks.append(rank_scores(np.unpackbits(fp[pool],axis=1).astype(float)@prior,pool.index(int(ids[q]))))
            ranks=np.asarray(ranks);bce=np.mean(np.logaddexp(0,np.asarray(logits,float))-y*logits,axis=1)
        else:
            logits=np.load(outdir/f'best_internal_{arm}_logits.npy',mmap_mode='r');prop_pred=np.load(outdir/f'best_internal_{arm}_properties.npy',mmap_mode='r')
            values=np.load(outdir/f'best_internal_{arm}_per_identity.npz');ranks=values['ranked'];bce=values['bce']
        ap=np.array([average_precision(y[:,j],logits[:,j]) for j in np.flatnonzero(report_fp)]);property_ap=[average_precision(props[:,j]>0,prop_pred[:,j]) if report_prop[j] else None for j in range(105)]
        swapped=[]
        for q,pool in enumerate(pools):swapped.append(rank_scores(np.unpackbits(fp[pool],axis=1).astype(float)@np.asarray(logits[perm[q]],float),pool.index(int(ids[q]))))
        swapped=np.array(swapped);selected=eligible&swappable;effect=ranks[selected,0]-swapped[selected,0]
        def summary(mask):
            return dict(n=int(mask.sum()),mrr25=float(ranks[mask,0].mean()),top1=float(ranks[mask,1].mean()),top3=float(ranks[mask,2].mean())) if mask.any() else None
        summaries[arm]=dict(fp_macro_ap=float(ap.mean()),fp_bce=float(bce.mean()),motif_presence_macro_ap=float(np.mean([v for j,v in enumerate(property_ap) if j>=20 and v is not None])),
            conditional=summary(eligible),close=summary(eligible&close),rare=summary(eligible&dev.rare.to_numpy()),
            permutation=dict(n=int(selected.sum()),original_mrr25=float(ranks[selected,0].mean()),swapped_mrr25=float(swapped[selected,0].mean()),
                delta=float(effect.mean()),ci95=bootstrap_delta(effect,groups[selected])))
        per_id[arm]=dict(rankings=ranks,bce=bce,swapped=swapped)
        np.savez_compressed(outdir/f'{arm}_final_per_identity.npz',**per_id[arm])
        properties[arm]=dict(presence_ap=property_ap,log_standardized_mae=np.abs(prop_pred-prop_y).mean(0).tolist())
        print('FINAL_METRICS',arm,json.dumps(summaries[arm]),flush=True)
    comparisons={}
    for a,b in [('pretrained','scratch'),('pretrained','acquisition'),('scratch','acquisition')]:
        delta=(per_id[a]['rankings']-per_id[b]['rankings'])[:,0]
        comparisons[a+'_vs_'+b]=dict(ap_delta=summaries[a]['fp_macro_ap']-summaries[b]['fp_macro_ap'],mrr_delta=float(delta[eligible].mean()),
            ci95=bootstrap_delta(delta[eligible],groups[eligible]),close_delta=float(delta[eligible&close].mean()),
            close_ci95=bootstrap_delta(delta[eligible&close],groups[eligible&close]))
    evidence={}
    for arm in ['pretrained','scratch']:
        c=comparisons[arm+'_vs_acquisition'];evidence[arm]=bool(c['ap_delta']>0 and c['ci95'][0]>0 and summaries[arm]['permutation']['delta']>0)
    c=comparisons['pretrained_vs_scratch'];pretraining_advantage=bool(c['ap_delta']>0 and c['ci95'][0]>0)
    save(outdir/'properties.json',dict(names=read(R32/'target_contract.json')['property_names'],fit_positive=stats['property_positive_count'],development_positive=(props>0).sum(0).tolist(),arms=properties))
    result=dict(status='DEVELOPMENT_EVALUATED_PENDING_INDEPENDENT_AUDIT',utc=utc(),seconds=time.monotonic()-start,summaries=summaries,comparisons=comparisons,
        spectral_signal_gate=evidence,pretraining_advantage_gate=pretraining_advantage,development_identities=len(ids),conditional_queries=int(eligible.sum()),close_queries=int(close.sum()),
        fingerprint_bits_reported=int(report_fp.sum()),motifs_reported=int(report_prop[20:].sum()),
        uniform_mrr25=float(np.array(chance)[eligible,0].mean()),fingerprint_oracle_mrr25=float(np.array(oracle)[eligible,0].mean()),
        formula_known=True,answer_in_catalog=True,development_already_observed=True,confirmation_access=False,full_baseline_evaluated=False,kaggle_score=False)
    save(HERE/'development_results.json',result)
    save(HERE/'RUN_COMPLETE.json',dict(status=result['status'],utc=utc(),development_results_sha256=sha(HERE/'development_results.json'),training_complete_sha256=sha(HERE/'TRAINING_COMPLETE.json')))
    entry=f'\n\n{utc()} R34 FINISHED, PENDING INDEPENDENT AUDIT: both spectral arms and acquisition control completed; frozen internal checkpoints evaluated on observed development. Results in experiments/r34_structural_finetuning/development_results.json; verify before interpreting. No confirmation/submission.\n'
    for path in [ROOT/'experiments/STATUS.txt',ROOT/'CLAUDE.md']:
        with path.open('a',encoding='utf-8') as f:f.write(entry)
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
