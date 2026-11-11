"""Paired descriptive evaluation on previously observed external R10 data."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from utils import *
sys.path.insert(0,str(R29/'upload'))
from fusion import fuse
from metric_key import metric_key
import pandas as pd

def main():
    begin=time.monotonic();frozen=read(HERE/'prediction_freeze.json');assert sha(HERE/'results/predictions.npz')==frozen['predictions_sha256']
    manifest=read(HERE/'prepared_manifest.json');assert sha(HERE/'prepared_manifest.json')==frozen['prepared_manifest_sha256']
    data=np.load(HERE/'results/predictions.npz');records=read(HERE/'inputs/candidates.json');by={}
    for r in records:by.setdefault(r['molecule_id'],[]).append(r)
    assert len(by)==512
    # Only this stage reads the old, already-public-to-this-project R10 outcomes.
    labels=read(R10/'upload/labels.json');gold={r['molecule_id']:r for r in labels};assert set(gold)==set(by)
    trainkeys={r['key'] for r in read(R27/'inputs/structures.json') if r['role'] in ['fit','validation']};assert not {r['key'] for r in labels}&trainkeys
    cache={};rankings={name:[] for name in ['baseline',*data.files]};per=[];fused={name:[] for name in data.files};audited=0
    for mid,rows in by.items():
        rows.sort(key=lambda r:r['baseline_rank']);b=[r['smiles'] for r in rows];assert len(b)==25
        for s in b:
            if s not in cache:cache[s]=metric_key(s)
        key=gold[mid]['key'];assert metric_key(gold[mid]['smiles'])==key
        def rank(order):
            keys=[cache[s] for s in order];return keys.index(key)+1 if key in keys else 0
        ranks={'baseline':rank(b)};formulas=[r['formula'] for r in rows];support=[r['supported'] for r in rows]
        for name in data.files:
            scores=[float(data[name][r['feature_index']]) if r['feature_index'] is not None else np.nan for r in rows]
            order=fuse(b,formulas,scores,support);assert sorted(order)==sorted(b)
            # Independent exact per-formula RRF reproduction.
            expected=list(b)
            for formula in {x for x in formulas if x is not None}:
                slots=[i for i,f in enumerate(formulas) if f==formula]
                if len(slots)<2 or not all(support[i] and np.isfinite(scores[i]) for i in slots):continue
                seq=sorted(slots,key=lambda i:(-scores[i],i));joint={i:.70/(3+pos)+.30/(4+seq.index(i)) for pos,i in enumerate(slots,1)}
                chosen=sorted(slots,key=lambda i:(-joint[i],i))
                for slot,source in zip(slots,chosen):expected[slot]=b[source]
            assert order==expected;audited+=1;ranks[name]=rank(order);fused[name].append(dict(molecule_id=mid,smiles=';'.join(order)))
        for name,r in ranks.items():rankings[name].append(r)
        per.append(dict(molecule_id=mid,key=key,scaffold=gold[mid]['scaffold'],historical_split=gold[mid]['split'],supported_query=rows[0]['query_supported'],ranks=ranks))
    rr={k:np.array([1/r if r else 0 for r in v]) for k,v in rankings.items()};ranks={k:np.array(v) for k,v in rankings.items()}
    compatible=np.array([r['supported_query'] for r in per]);assert compatible.sum()==414
    strata={'primary_compatible414':compatible,'all512':np.ones(len(per),bool)}
    for split in sorted({r['historical_split'] for r in per}):strata['historical_'+split]=np.array([r['historical_split']==split for r in per])
    metrics={st:{name:dict(n=int(sel.sum()),mrr25=float(values[sel].mean()),top1=int(np.sum(ranks[name][sel]==1)),top3=int(np.sum((ranks[name][sel]>0)&(ranks[name][sel]<=3))),recall25=int(np.sum(ranks[name][sel]>0))) for name,values in rr.items()} for st,sel in strata.items()}
    groups=[per[i]['scaffold'] for i in np.flatnonzero(compatible)];unique=sorted(set(groups));index={g:i for i,g in enumerate(unique)};gi=np.array([index[g] for g in groups]);counts=np.bincount(gi)
    rng=np.random.default_rng(30031);draw=rng.integers(len(unique),size=(5000,len(unique)));den=counts[draw].sum(1);contrasts={};promising=True
    for base in ['baseline','r28_linear_ensemble','r28_descriptors_ensemble','r27_full_ensemble','uniform','r28_shuffled_ensemble']:
        delta=(rr['r28_full_ensemble']-rr[base])[compatible];sums=np.bincount(gi,weights=delta,minlength=len(unique));boot=sums[draw].sum(1)/den;ci=np.quantile(boot,[.025,.975]).tolist()
        contrasts[base]=dict(delta=float(delta.mean()),ci95=ci,scaffold_clusters=len(unique));promising &= ci[0]>0
    seeds=[float((rr[f'r28_full_{s}']-rr['baseline'])[compatible].mean()) for s in [27011,27012,27013]];promising &= all(v>0 for v in seeds)
    b=ranks['baseline'][compatible];f=ranks['r28_full_ensemble'][compatible]
    result=dict(status='PROMISING_DESCRIPTIVE_TRANSFER' if promising else 'TRANSFER_NOT_ESTABLISHED',utc=utc(),seconds=time.monotonic()-begin,metrics=metrics,contrasts_primary414=contrasts,
        seed_deltas_vs_base=seeds,top1_corrected=int(np.sum((b!=1)&(f==1))),top1_damaged=int(np.sum((b==1)&(f!=1))),
        rank_improved=int(np.sum((rr['r28_full_ensemble']-rr['baseline'])[compatible]>0)),rank_worsened=int(np.sum((rr['r28_full_ensemble']-rr['baseline'])[compatible]<0)),
        unsupported_query_fallback=98,trained_identity_overlap=0,rankings_reconstructed=audited,candidate_metric_identities=len(cache),
        original_R10_integrity=manifest['original_baseline_integrity_status'],interpretation='Observed external Orbitrap panel, unknown energy integrated uniformly; exploratory transfer, not fresh confirmation or LB',
        confirmation_reserved_read=False,submission=False,prediction_freeze_sha256=sha(HERE/'prediction_freeze.json'))
    save(HERE/'results/evaluation.json',result);save(HERE/'results/per_query.json',per)
    for name in ['r28_full_ensemble','r28_linear_ensemble','r28_descriptors_ensemble','uniform']:pd.DataFrame(fused[name]).to_csv(HERE/f'results/{name}.csv',index=False)
    summary={k:v for k,v in result.items() if k!='metrics'};summary['primary_metrics']={k:v for k,v in metrics['primary_compatible414'].items() if k=='baseline' or 'ensemble' in k or k=='uniform'}
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
