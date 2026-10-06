"""E2: CPU-only same-formula ranking with frozen E1 predictions.

The true formula is supplied for this controlled diagnostic, NOT inferred.
No new training, GPU, competition test data or leaderboard submission.
Primary candidates exclude all E1 training identities; full-pool results secondary.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OMP_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import argparse
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
E1=ROOT/'experiments/patterns_pilot/run_v3'
OUT=Path(__file__).parent/'results'
SEED=20261004
ALPHAS=[0.0,0.25,0.5,0.75,1.0]

def save(name,obj):
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/name).write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8')

def tie_metrics(scores,truth):
    """Expected metrics under uniformly random ordering within numerical ties."""
    scores=np.round(np.asarray(scores,dtype=np.float64),10)
    higher=int(np.sum(scores>scores[truth]))
    tied=int(np.sum(scores==scores[truth]))
    ranks=np.arange(higher+1,higher+tied+1,dtype=float)
    return dict(mrr25=float(np.where(ranks<=25,1/ranks,0).mean()),
                top1=float(higher==0)/tied,top25=float(np.mean(ranks<=25)))

def logscore(candidates,prob):
    p=np.clip(np.asarray(prob,dtype=np.float64),1e-6,1-1e-6)
    c=np.asarray(candidates,dtype=np.float64)
    return (c@np.log(p)+(1-c)@np.log1p(-p))/c.shape[1]

def bootstrap_formula(rows,a,b):
    grouped=defaultdict(list)
    for r in rows:grouped[r['formula']].append(r[a]['mrr25']-r[b]['mrr25'])
    sums=np.array([sum(v) for v in grouped.values()]);counts=np.array([len(v) for v in grouped.values()])
    if not len(sums):return None
    rng=np.random.default_rng(SEED)
    values=[]
    for _ in range(2000):
        ix=rng.integers(0,len(sums),len(sums))
        values.append(float(sums[ix].sum()/counts[ix].sum()))
    return dict(delta_mrr25=float(sums.sum()/counts.sum()),
                ci95_formula_cluster_bootstrap=np.quantile(values,[.025,.975]).tolist(),
                formula_groups=len(sums))

def main():
    start=time.monotonic()
    import pyarrow.parquet as pq
    import rdkit
    from rdkit import Chem,RDLogger
    from rdkit.Chem import rdMolDescriptors,rdFingerprintGenerator
    from rdkit.Chem.MolStandardize import rdMolStandardize
    assert rdkit.__version__=='2026.03.3'
    RDLogger.DisableLog('rdApp.*')
    OUT.mkdir(parents=True,exist_ok=True)
    # np.load(NPZ) is lazy: materialize once instead of decompressing an entire
    # prediction matrix for every individual query and alpha value.
    with np.load(E1/'predictions.npz') as archive:
        p={k:archive[k] for k in archive.files}
    with np.load(E1/'prepared_data.npz') as archive:
        d={k:archive[k] for k in archive.files if k!='inputs'}
    assert np.array_equal(p['keys'],d['keys'])
    keys=p['keys'].tolist()
    manifest=json.loads((E1/'split_manifest.json').read_text())
    smiles={r['key']:r['smiles'] for r in manifest['molecules']}
    train=set(d['keys'][d['train']].tolist())
    queries=np.concatenate([d['validation'],d['evaluation'],d['np_eval']])
    assert not train & set(d['keys'][queries].tolist())
    formulas={k:rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(smiles[k])) for k in keys}
    wanted={formulas[keys[i]] for i in queries}
    motif_defs=json.loads((E1/'data_audit.json').read_text())['motifs']
    patterns=[Chem.MolFromSmarts(v) for v in motif_defs.values()]
    fpgen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=256)
    canon=rdMolStandardize.TautomerEnumerator()
    identity_cache={v:k for k,v in smiles.items()}
    cache=OUT/'candidate_pool.npz'
    if cache.exists():
        c=np.load(cache);ckeys=c['keys'].tolist();cform=c['formulas'].tolist();features=c['features']
        print('Reusing candidate cache',len(ckeys),flush=True)
    else:
        print('Reading structure labels from official training file (no spectra)',flush=True)
        table=pq.read_table(ROOT/'data/train.parquet',columns=['normalized_smiles','molecular_formula']).to_pandas().drop_duplicates()
        # Filter by provided formula first, then verify exact formula from RDKit.
        subset=table[table.molecular_formula.isin(wanted)].normalized_smiles.dropna().unique()
        raw=set(subset)|{smiles[keys[i]] for i in queries}
        print('Candidate SMILES to canonicalize',len(raw),flush=True)
        pool={};errors=0
        for n,s in enumerate(sorted(raw)):
            mol=Chem.MolFromSmiles(s)
            if mol is None:errors+=1;continue
            if s in identity_cache:k=identity_cache[s]
            else:
                Chem.RemoveStereochemistry(mol);mol=canon.Canonicalize(mol)
                k=Chem.MolToInchiKey(mol).split('-')[0]
            formula=rdMolDescriptors.CalcMolFormula(mol)
            if len(k)!=14 or formula not in wanted:continue
            feat=np.concatenate([np.array([mol.HasSubstructMatch(pat) for pat in patterns],dtype=np.float32),
                                 fpgen.GetFingerprintAsNumPy(mol).astype(np.float32)])
            pool[k]=(formula,feat)
            if n%2500==0:print('Canonicalized',n,'/',len(raw),flush=True)
        ckeys=sorted(pool);cform=[pool[k][0] for k in ckeys]
        features=np.array([pool[k][1] for k in ckeys],np.float32)
        np.savez_compressed(cache,keys=np.array(ckeys),formulas=np.array(cform),features=features)
        save('candidate_audit.json',dict(raw_candidates=len(raw),canonical_candidates=len(ckeys),
             parse_failures=errors,source='official train structure labels; no external candidates',
             limitation='prefilter relies on supplied molecular_formula; query structures explicitly retained'))
    cindex={k:i for i,k in enumerate(ckeys)}
    # A scoring identity can have multiple molecular representations with different
    # descriptor bits. Preserve E1's representative for EVERY existing E1 identity,
    # not only evaluation answers, and recompute from its saved structure.
    reconciled=[]
    for k in keys:
        if k not in cindex:continue
        mol=Chem.MolFromSmiles(smiles[k])
        expected=np.concatenate([np.array([mol.HasSubstructMatch(pat) for pat in patterns],dtype=np.float32),
                                 fpgen.GetFingerprintAsNumPy(mol).astype(np.float32)])
        j=cindex[k]
        if not np.array_equal(features[j],expected):reconciled.append(k)
        features[j]=expected
        cform[j]=rdMolDescriptors.CalcMolFormula(mol)
    save('representation_audit.json',dict(policy='E1 representative for all existing E1 identities; never choose by query score',
         reconciled_keys=reconciled,count=len(reconciled)))
    # Check candidate labels agree with the exact E1 targets for every query.
    np.testing.assert_array_equal(features[[cindex[keys[i]] for i in queries]],d['targets'][queries])
    groups=defaultdict(list)
    for i,f in enumerate(cform):groups[f].append(i)
    nm=len(patterns)
    arms=['metadata_only','supervised_spectra','masked_pretraining']
    selections={};results={};all_rows={}
    for mode in ['unseen_candidates','all_candidates']:
        panel_groups={f:np.array([i for i in ids if mode=='all_candidates' or ckeys[i] not in train],dtype=int)
                      for f,ids in groups.items()}
        score_cache={}
        def evidence(i):
            if i in score_cache:return score_cache[i]
            ix=panel_groups[formulas[keys[i]]]
            where=np.flatnonzero(np.array([ckeys[j] for j in ix])==keys[i])
            assert len(where)==1
            truth=int(where[0]);cf=features[ix]
            scores={a:(logscore(cf[:,:nm],p[a][i,:nm]),logscore(cf[:,nm:],p[a][i,nm:])) for a in arms}
            score_cache[i]=(ix,truth,cf,scores)
            return score_cache[i]
        # All hyperparameter selection uses E1 validation molecules only.
        chosen={};curves={}
        for arm in arms:
            curve=[]
            for alpha in ALPHAS:
                values=[]
                for i in d['validation']:
                    ix,t,cf,s=evidence(int(i))
                    if len(ix)<2:continue
                    v=alpha*s[arm][0]+(1-alpha)*s[arm][1]
                    values.append(tie_metrics(v,t)['mrr25'])
                curve.append(dict(alpha=alpha,mrr25=float(np.mean(values)) if values else None,n=len(values)))
            assert any(r['n'] for r in curve),'No ambiguous validation cases'
            chosen[arm]=max(curve,key=lambda r:r['mrr25'])['alpha'];curves[arm]=curve
        selections[mode]=dict(chosen=chosen,validation_curves=curves)
        results[mode]={};all_rows[mode]={}
        for panel in ['validation','evaluation','np_eval']:
            rows=[];singletons=0
            for i in d[panel]:
                i=int(i);ix,t,cf,s=evidence(i)
                if len(ix)<2:singletons+=1;continue
                r=dict(key=keys[i],formula=formulas[keys[i]],n_candidates=len(ix))
                r['random']=tie_metrics(np.zeros(len(ix)),t)
                for arm in arms:
                    a=chosen[arm]
                    r[arm]=tie_metrics(a*s[arm][0]+(1-a)*s[arm][1],t)
                r['motifs_only']=tie_metrics(s['supervised_spectra'][0],t)
                r['fingerprint_only']=tie_metrics(s['supervised_spectra'][1],t)
                # Oracles diagnose descriptor collisions, not achievable model performance.
                r['oracle_motifs']=tie_metrics(-np.abs(cf[:,:nm]-cf[t,:nm]).sum(axis=1),t)
                r['oracle_fingerprint']=tie_metrics(-np.abs(cf[:,nm:]-cf[t,nm:]).sum(axis=1),t)
                rows.append(r)
            names=arms+['random','motifs_only','fingerprint_only','oracle_motifs','oracle_fingerprint']
            summary=dict(total_queries=len(d[panel]),ambiguous_queries=len(rows),excluded_singletons=singletons,
                         median_candidates=float(np.median([r['n_candidates'] for r in rows])) if rows else None,
                         max_candidates=max([r['n_candidates'] for r in rows],default=0),
                         metrics={a:{m:float(np.mean([r[a][m] for r in rows])) if rows else None
                                     for m in ['mrr25','top1','top25']} for a in names},
                         comparisons={a+'_vs_'+b:bootstrap_formula(rows,a,b) for a,b in
                                     [('supervised_spectra','metadata_only'),('supervised_spectra','random'),
                                      ('masked_pretraining','supervised_spectra')]})
            results[mode][panel]=summary;all_rows[mode][panel]=rows
            print(mode,panel,json.dumps(summary),flush=True)
    save('selection.json',selections);save('metrics.json',results);save('per_query.json',all_rows)
    hashes={name:hashlib.sha256((E1/name).read_bytes()).hexdigest() for name in ['predictions.npz','prepared_data.npz','split_manifest.json']}
    save('status.json',dict(status='COMPLETE',elapsed_seconds=time.monotonic()-start,device='CPU',
                           new_training=False,kaggle_runs=0,source_hashes=hashes,seed=SEED,
                           limitations=['true formula supplied: controlled diagnostic, not blind identification',
                           'train-only candidate pool; not PubChem/COCONUT or unknown structures',
                           'one training seed; E1 descriptors and coarse spectra unchanged',
                           'not a scaffold-disjoint evaluation; not competition leaderboard MRR',
                           'validation previously used for E1 checkpoint selection; evaluation untouched for alpha selection']))

if __name__=='__main__':
    try:main()
    except Exception as exc:
        save('status.json',dict(status='FAILED',error=str(exc)))
        raise
