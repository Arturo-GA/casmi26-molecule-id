"""Fit and cross-validate one same-formula pairwise logistic ranker."""

from collections import Counter
from statistics import mean

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from cohort import HERE, digest, freeze, read
from fragment_features import NAMES, group_features, observation, profile
from profiles import OUTPUT, load


def benchcases():
    cert = read(HERE/'cohort.json')
    for file,key in [('groups.json','groups_sha'),('spectra.parquet','spectra_sha'),('PROTOCOL.md','protocol')]:
        if digest(HERE/file)!=cert[key]:
            raise ValueError(f'Training source {file} changed after sealing')
    groups = read(HERE/'groups.json')
    raw = load()
    spectra = pd.read_parquet(HERE/'spectra.parquet')
    obs = {i:observation(acq) for i,acq in zip(spectra.index,spectra.itertuples(index=False),strict=True)}
    outcomes, omissions = [], Counter()
    for formula, record in groups.items():
        candidates = record['candidates']
        profiles = [profile(raw[c['smiles']],c['mass']) for c in candidates]
        if any(item is None for item in profiles):
            omissions['incomplete_profiles_groups']+=1
            omissions['queries_no_complete_window']+=len(candidates)
            continue
        for which, item in enumerate(candidates):
            scans = [obs[i] for i in item['rows'] if obs[i] is not None]
            if not scans:
                omissions['ineligible_queries_no_valid_spectra']+=1
                continue
            x = group_features(candidates,profiles,scans)
            outcomes.append(dict(formula=formula,fold=record['fold'],raw=item['raw'],scaffold=item['scaffold'],
                                 correct=which,permuted=(which+record['shuffle_offset'])%len(candidates),
                                 features=x.tolist(),scans=len(scans)))
    freeze(HERE/'train_features.json',dict(cases=outcomes,omissions=dict(omissions),features=NAMES,
                                          profile_plan=digest(OUTPUT/'plan.json'),cohort=digest(HERE/'cohort.json'),
                                          code=digest(HERE/'fragment_features.py')))
    return outcomes,omissions


def fit(records,target):
    features,labels,weights = [],[],[]
    for rec in records:
        x = np.asarray(rec['features'])
        pos = rec[target]
        delta = x[pos]-np.delete(x,pos,axis=0)
        n = len(delta)
        features.extend((delta,-delta))
        labels.extend([1]*n+[0]*n)
        weights.extend([1/(2*n)]*(2*n))
    equations = np.concatenate(features,axis=0)
    scale = equations.std(axis=0)
    scale[scale<1e-10] = 1.
    model = LogisticRegression(C=1.,fit_intercept=False,solver='liblinear',max_iter=200,random_state=5901)
    model.fit(equations/scale,labels,sample_weight=weights)
    return (model.coef_[0]/scale).tolist()


def compare(record,adapted,shuffled):
    x = np.asarray(record['features'])
    pos = record['correct']
    scores = dict(native=x[:,0],adapted=x@np.asarray(adapted),shuffled=x@np.asarray(shuffled))
    out = {key:int(np.sum(s>=s[pos]-1e-12)) for key,s in scores.items()}
    return dict({k:v for k,v in record.items() if k not in ('features','correct','permuted')},
                candidates=len(x),ranks=out)


def metrics(rows,grouping):
    old = np.array([r['ranks']['native'] for r in rows])
    result = {}
    groups = sorted({r[grouping] for r in rows})
    group_index = {group:i for i,group in enumerate(groups)}
    n = np.array([group_index[r[grouping]] for r in rows])
    sizes = np.bincount(n,minlength=len(groups))
    bootstrap = np.random.default_rng(59084).integers(len(groups),size=(5000,len(groups)))
    for arm in ('native','adapted','shuffled'):
        rr = np.array([r['ranks'][arm] for r in rows])
        r = np.where(rr<=25,1/rr,0.)
        changes = r-np.where(old<=25,1/old,0.)
        buckets = np.bincount(n,weights=changes,minlength=len(groups))
        draws = buckets[bootstrap].sum(axis=1)/sizes[bootstrap].sum(axis=1)
        result[arm] = dict(top1=int((rr==1).sum()),top5=int((rr<=5).sum()),top25=int((rr<=25).sum()),mrr=float(r.mean()),
                           delta_mrr=float(changes.mean()), ci95=np.quantile(draws,[.025,.975]).tolist(),
                           leaders_gained=int(((old!=1)&(rr==1)).sum()),leaders_lost=int(((old==1)&(rr!=1)).sum()))
    return dict(n=len(rows), n_blocks=len(groups), bootstrap_unit=grouping, arms=result)


def main():
    records,omissions = benchcases()
    if len(records)==0:
        raise ValueError('No complete formula groups')
    predictions = []
    folds = {}
    for held in range(5):
        train = [r for r in records if r['fold']!=held]
        test = [r for r in records if r['fold']==held]
        if {r['formula'] for r in train}&{r['formula'] for r in test}:
            raise ValueError('Train/test formula overlap')
        real,null = fit(train,'correct'),fit(train,'permuted')
        predictions.extend(compare(r,real,null) for r in test)
        folds[held] = dict(train=len(train),test=len(test),adapted=real,shuffled=null)
    model = dict(adapted=fit(records,'correct'),shuffled=fit(records,'permuted'),features=NAMES,
                 input_sha=digest(HERE/'train_features.json'),code=digest(HERE/'train.py'),
                 fragment_features=digest(HERE/'fragment_features.py'))
    freeze(HERE/'model.json',model)
    report = metrics(predictions,'formula')
    freeze(HERE/'cv_results.json',dict(summary=report,omissions=dict(omissions),folds=folds,rows=predictions,
                                       model=digest(HERE/'model.json'), n_spectra=sum(r['scans'] for r in predictions)))
    print(report,dict(omissions),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=4):
        main()
