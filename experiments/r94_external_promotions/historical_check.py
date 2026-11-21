"""Retrospective scaffold-held-out diagnostic on R80, with fixed R94b features, ridge and threshold.

Use each R80 scaffold once as test. All of a query's library conditions move with its scaffold.
Keep the natural and withdrawal conditions separate, include all 500 queries in each average,
and report uncertainty by resampling the 436 scaffolds. No parameter is selected on these predictions.
"""
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from challenger import BANKS,HIST,ORIG,evidence,features,predict_delta
from common import HERE,RESULTS,WORK,read,save,sha
from fit import probabilities,vector
from search import key_reader


def assemble():
    truth=pd.read_csv(HIST/"evaluation_only.csv").set_index("query")
    old=pd.read_csv(ORIG/"submission.csv",keep_default_na=False).set_index("molecule_id").smiles
    ranks,confidence=evidence(ORIG)
    external=read(RESULTS/"model.json")
    key=key_reader()
    rows=[]
    xs=[]
    for bank in BANKS:
        path=WORK/f"history_{bank}.json"
        assert sha(path)==read(RESULTS/f"history_{bank}.json")["events"]
        events=read(path)
        for q,seq in old.items():
            target=truth.at[q,"key"]
            smiles=seq.split(";")
            keys=[key(s) for s in smiles]
            def position(items):
                return items.index(target)+1 if target in items else 0
            before=position(keys)
            for mode,hit in events[q].items():
                eligible=hit["hit"] and confidence[q]<.9
                comparison=eligible and keys[0]!=hit["key"]
                after=before
                if eligible:
                    promoted=([hit["smiles"]]+[s for s in smiles if s!=hit["smiles"]])[:25]
                    after=position([key(s) for s in promoted])
                sample=-1
                if comparison:
                    prob=float(probabilities(vector(hit),external))
                    sample=len(xs)
                    xs.append(features(keys,hit["key"],prob,ranks[q],confidence[q]))
                strict_veto=bool(eligible and hit["features"]["cosine"]<.90)
                rows.append(dict(query=q,scaffold=truth.at[q,"scaffold"],source=truth.at[q,"source"],bank=bank,
                    mode=mode,base=before,native=after,sample=sample,train=bool(comparison and not hit["copy_of_query"]),
                    strict_rank=before if strict_veto else after,strict_veto=bool(strict_veto and comparison),
                    copy=bool(hit.get("copy_of_query")),candidate_correct=bool(hit.get("key")==target)))
    return pd.DataFrame(rows),np.array(xs)


def rr(rank):
    return np.divide(1.,rank,out=np.zeros(len(rank)),where=rank>0)


def crossfit(rows,x):
    arm=rows[rows['sample'].ge(0)].copy()
    arm["target"]=rr(arm.native.to_numpy())-rr(arm.base.to_numpy())
    def solve(frame):
        z=x[frame['sample']]
        counts=Counter(frame['query'])
        w=np.array([1/counts[q] for q in frame['query']])
        scaler=StandardScaler().fit(z,sample_weight=w)
        reg=Ridge(alpha=10.).fit(scaler.transform(z),frame.target,sample_weight=w)
        return lambda m: reg.predict(scaler.transform(m))
    fitrows=arm[arm.train]
    fitted=read(RESULTS/"challenger_model.json")
    assert len(fitrows)==fitted['n'] and fitrows['query'].nunique()==fitted['identities']
    np.testing.assert_allclose(solve(fitrows)(x),predict_delta(x,fitted),atol=1e-10)
    rows['paired']=rows.native
    rows['veto']=False
    for scaffold,group in arm.groupby('scaffold'):
        train=fitrows[fitrows.scaffold.ne(scaffold)]
        assert not set(group['query'])&set(train['query'])
        prediction=solve(train)(x[group['sample']])
        rows.loc[group.index,'predicted_delta']=prediction
        veto=group.index[prediction<0.]
        rows.loc[veto,'veto']=True
        rows.loc[veto,'paired']=rows.loc[veto,'base']


def stats(group):
    native=group.native.to_numpy(int)
    new=group.paired.to_numpy(int)
    delta=rr(new)-rr(native)
    g=pd.DataFrame(dict(delta=delta,scaffold=group.scaffold.to_numpy())).groupby('scaffold').delta.agg(['sum','size'])
    draw=np.random.default_rng(94031).integers(len(g),size=(5000,len(g)))
    simulations=g['sum'].to_numpy()[draw].sum(axis=1)/g['size'].to_numpy()[draw].sum(axis=1)
    return dict(queries=len(group),scaffolds=len(g),native_top1=int((native==1).sum()),paired_top1=int((new==1).sum()),
                native_mrr=float(rr(native).mean()),paired_mrr=float(rr(new).mean()),delta=float(delta.mean()),
                ci95=np.quantile(simulations,[.025,.975]).tolist(),gained_top1=int(((new==1)&(native!=1)).sum()),
                lost_top1=int(((new!=1)&(native==1)).sum()),improved=int((delta>0).sum()),worsened=int((delta<0).sum()),
                vetoes=int(group.veto.sum()),vetoed_genuine=int((group.veto&group.candidate_correct).sum()))


def main():
    rows,x=assemble()
    crossfit(rows,x)
    dest=WORK/'r80_scaffold_out_predictions.csv'
    rows.to_csv(dest,index=False,lineterminator='\n')
    result={}
    for (bank,mode),g in rows.groupby(['bank','mode']):
        assert g['query'].is_unique and len(g)==500
        result.setdefault(bank,{})[mode]=dict(all=stats(g),fixed_cosine_090=stats(g.assign(paired=g.strict_rank,veto=g.strict_veto)),
                                              by_source={s:stats(t) for s,t in g.groupby('source')})
    save(RESULTS/'historical_crossfit.json',dict(arms=result,scaffold_grouped=True,retrospective=True,
         original_model=sha(RESULTS/'challenger_model.json'),predictions=sha(dest),code=sha(HERE/'historical_check.py')))
    print('Contraste retrospectivo en R80',[(k,result[k]['open']['all']) for k in BANKS],flush=True)


if __name__=='__main__':
    main()
