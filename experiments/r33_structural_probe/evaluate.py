"""Development-only chemical and conditional-catalogue evaluation; no tuning."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from probe_common import *
import numpy as np,pandas as pd,pyarrow as pa,traceback
from metrics import average_precision,rank_scores,bootstrap_delta
pa.set_cpu_count(1);pa.set_io_thread_count(1)

def main():
    assert not (HERE/'evaluated.json').exists();start=time.monotonic();state('EVALUATING_DEVELOPMENT',active_process=True,pid=os.getpid())
    predicted=read(HERE/'predicted.json');cfg=read(HERE/'config.json');stats=read(HERE/'inputs/target_statistics.json')
    for name,digest in predicted['files'].items():assert sha(HERE/name)==digest,name
    split=np.load(HERE/'inputs/split.npy');mask=split==2;ids=np.load(HERE/'inputs/identities.npy')[mask]
    meta=pd.read_parquet(HERE/'inputs/metadata.parquet').iloc[np.flatnonzero(mask)].reset_index(drop=True)
    catalog=pd.read_parquet(HERE/'inputs/catalog.parquet');fp_pool=np.load(R32/'data/fingerprints_train.npy',mmap_mode='r')
    target=np.unpackbits(np.load(HERE/'inputs/fingerprints.npy')[mask],axis=1).astype(bool)
    properties=np.load(HERE/'inputs/properties.npy')[mask];prop_y=(np.log1p(properties)-np.array(stats['property_mean']))/np.array(stats['property_std'])
    fp_reporting=np.array(stats['fp_reporting'])&(target.sum(0)>0)&(target.sum(0)<len(target))
    prop_reporting=(np.array(stats['property_positive_count'])>=20)&(np.array(stats['property_positive_count'])<=32768-20)&((properties>0).sum(0)>0)&((properties>0).sum(0)<len(properties))
    names=read(R32/'target_contract.json')['property_names'];pools=read(HERE/'inputs/formula_pools.json')
    perm=np.load(HERE/'inputs/development_permutation.npy');swappable=np.load(HERE/'inputs/development_swappable.npy')
    sizes=np.array(list(map(len,pools)));eligible=sizes>=2;scaffolds=meta.scaffold_group.to_numpy();close=np.zeros(len(ids),bool)
    pop=np.array([i.bit_count() for i in range(256)],np.uint8);ones=pop[fp_pool].sum(1);oracle=[];chance=[]
    for q,pool in enumerate(pools):
        pool=np.array(pool,int);true=int(np.flatnonzero(pool==ids[q])[0]);assert (catalog.iloc[pool].formula==meta.iloc[q].formula).all()
        intersection=pop[fp_pool[pool]&fp_pool[ids[q]]].sum(1);similar=intersection/np.maximum(ones[pool]+ones[ids[q]]-intersection,1)
        same_scaffold=catalog.iloc[pool].scaffold_group.to_numpy()==meta.iloc[q].scaffold_group
        close[q]=bool(((similar>=.65)&same_scaffold&(pool!=ids[q])).any())
        identical=np.array([np.array_equal(fp_pool[i],fp_pool[ids[q]]) for i in pool])
        oracle.append(rank_scores(identical.astype(float),true));chance.append(rank_scores(np.zeros(len(pool)),true))
    oracle=np.array(oracle);chance=np.array(chance)
    arm_results={};per_id={};rankings={};per_label={};freq=np.array(stats['fp_frequency']);prior_logits=np.log(freq/(1-freq))
    for arm in cfg['arms']+['frequency_prior']:
        if arm=='frequency_prior':
            logits=np.broadcast_to(prior_logits,(len(ids),4096));prop_pred=np.zeros_like(prop_y)
        else:
            logits=np.load(HERE/f'predictions/{arm}_logits.npy',mmap_mode='r');prop_pred=np.load(HERE/f'predictions/{arm}_properties.npy',mmap_mode='r')
        # Work in float64 for stable proper losses and independent candidate scoring.
        bce=np.mean(np.logaddexp(0,np.asarray(logits,dtype=float))-target*logits,axis=1)
        probability=1/(1+np.exp(-np.clip(logits,-60,60)));brier=np.mean((probability-target)**2,axis=1)
        error=np.abs(prop_pred-prop_y);active=np.array(stats['property_active'])
        property_huber=np.where(error[:,active]<1,.5*error[:,active]**2,error[:,active]-.5).mean(1)
        fp_ap=np.full(4096,np.nan)
        for bit in np.flatnonzero(fp_reporting):fp_ap[bit]=average_precision(target[:,bit],logits[:,bit])
        prop_ap=[average_precision(properties[:,j]>0,prop_pred[:,j]) if prop_reporting[j] else None for j in range(properties.shape[1])]
        motif=[v for j,v in enumerate(prop_ap) if j>=20 and v is not None]
        per_label[arm]=dict(fp_ap=fp_ap,property_ap=prop_ap,property_log_standardized_mae=error.mean(0).tolist())
        ranked=[];swapped=[]
        for q,pool in enumerate(pools):
            pool=np.array(pool,int);bits=np.unpackbits(fp_pool[pool],axis=1).astype(float);true=int(np.flatnonzero(pool==ids[q])[0])
            ranked.append(rank_scores(bits@np.asarray(logits[q],float),true))
            swapped.append(rank_scores(bits@np.asarray(logits[perm[q]],float),true))
        ranked=np.array(ranked);swapped=np.array(swapped);rankings[arm]=ranked
        per_id[arm]=dict(bce=bce,brier=brier,property_huber=property_huber,ranked=ranked,swapped=swapped)
        def summary(select):
            if not select.any():return None
            return dict(identities=int(select.sum()),mrr25=float(ranked[select,0].mean()),top1=float(ranked[select,1].mean()),top3=float(ranked[select,2].mean()))
        arm_results[arm]=dict(fp_macro_ap=float(np.nanmean(fp_ap)),fp_bce=float(bce.mean()),fp_brier=float(brier.mean()),
            motif_presence_macro_ap=float(np.mean(motif)),property_huber=float(property_huber.mean()),conditional=summary(eligible),
            close_in_pool=summary(eligible&close),rare=summary(eligible&meta.rare.to_numpy()),
            matched_permutation=dict(identities=int((eligible&swappable).sum()),
                original_mrr25=float(ranked[eligible&swappable,0].mean()),swapped_mrr25=float(swapped[eligible&swappable,0].mean())))
        print('EVALUATED',arm,json.dumps(arm_results[arm]),flush=True)
    comparisons={}
    for control in ['random','acquisition','raw_acquisition','frequency_prior']:
        primary=per_id['pretrained'];other=per_id[control];delta=(primary['ranked']-other['ranked'])[:,0]
        comparisons[control]=dict(fp_macro_ap_delta=arm_results['pretrained']['fp_macro_ap']-arm_results[control]['fp_macro_ap'],
            bce_delta=float((primary['bce']-other['bce']).mean()),bce_delta_ci95=bootstrap_delta(primary['bce']-other['bce'],scaffolds),
            conditional_mrr_delta=float(delta[eligible].mean()),conditional_mrr_delta_ci95=bootstrap_delta(delta[eligible],scaffolds[eligible]),
            close_mrr_delta=float(delta[eligible&close].mean()) if (eligible&close).any() else None,
            close_mrr_delta_ci95=bootstrap_delta(delta[eligible&close],scaffolds[eligible&close]) if (eligible&close).any() else None)
    gate=all(comparisons[c]['fp_macro_ap_delta']>0 and comparisons[c]['conditional_mrr_delta_ci95'][0]>0 for c in ['random','acquisition'])
    output=HERE/'evaluation';output.mkdir(exist_ok=True)
    for arm,v in per_id.items():np.savez_compressed(output/f'{arm}_per_identity.npz',**v)
    np.savez_compressed(output/'reference.npz',ids=ids,eligible=eligible,close=close,swappable=swappable,oracle=oracle,chance=chance,fp_reporting=fp_reporting)
    save(output/'per_property.json',dict(names=names,positive_fit=stats['property_positive_count'],positive_development=(properties>0).sum(0).tolist(),
        results={a:{k:v for k,v in x.items() if k!='fp_ap'} for a,x in per_label.items()}))
    for arm,v in per_label.items():np.save(output/f'{arm}_fingerprint_ap.npy',v['fp_ap'])
    result=dict(status='DEVELOPMENT_PROBE_EVALUATED',utc=utc(),seconds=time.monotonic()-start,arms=arm_results,comparisons=comparisons,
        gate='STRUCTURAL_SIGNAL_ESTABLISHED_IN_DEVELOPMENT' if gate else 'STRUCTURAL_SIGNAL_GATE_NOT_ESTABLISHED',
        fingerprint_bits_reported=int(fp_reporting.sum()),motifs_reported=int(prop_reporting[20:].sum()),
        development_identities=len(ids),conditional_queries=int(eligible.sum()),close_in_pool_queries=int(close.sum()),
        conditional_pool_size_quantiles=np.quantile(sizes[eligible],[0,.5,.9,1]).tolist(),
        conditional_oracle_mrr25=float(oracle[eligible,0].mean()),conditional_chance_mrr25=float(chance[eligible,0].mean()),
        conditional_chance_top1=float(chance[eligible,1].mean()),conditional_oracle_top1=float(oracle[eligible,1].mean()),
        confirmation_access=False,formula_is_an_oracle_diagnostic=True,answer_in_catalog_by_construction=True,
        full_public_baseline_evaluated=False,code_sha256=sha(Path(__file__)),metrics_code_sha256=sha(HERE/'metrics.py'))
    save(HERE/'evaluated.json',result);state('EVALUATED_PENDING_AUDIT',active_process=False,pid=None,gate=result['gate'])
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':
    try:main()
    except BaseException as exc:state('EVALUATION_ERROR',active_process=False,pid=None,error=repr(exc),traceback=traceback.format_exc());raise
