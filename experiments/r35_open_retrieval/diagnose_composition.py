"""Posthoc gold-formula partition of frozen scores, explicitly not inference."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r35_common import *
import numpy as np,pandas as pd,pyarrow.parquet as pq
from rdkit import Chem,RDLogger
from rdkit.Chem import rdMolDescriptors
from review_completed import recalculate,intervals,NAMES
RDLogger.DisableLog('rdApp.*')

def main():
    start=time.monotonic();assert read(HERE/'checks/completed_metrics_audit.json')['status']=='PASS'
    save(HERE/'checks/posthoc_diagnostic_freeze.json',dict(utc=utc(),protocol_sha256=sha(HERE/'POSTHOC_DIAGNOSTIC_PROTOCOL.txt'),
        code_sha256=sha(Path(__file__)),raw_results_sha256=sha(HERE/'RESULTS.json'),primary_results_already_seen=True,
        no_parameter_fitting=True,gold_formula_is_diagnostic_only=True))
    keys=read(HERE/'ranking/identity_keys.json');key_map={k:i for i,k in enumerate(keys)}
    table=pd.read_parquet(HERE/'catalogue/representations.parquet')
    g=np.array([key_map[k] for k in table.key],np.int32);mass=table.mass.to_numpy();order=np.argsort(mass);sorted_mass=mass[order]
    dataset=pd.read_parquet(R32/'data/training_identities.parquet');ids=np.load(R34/'inputs/development_ids.npy')
    meta=dataset.iloc[ids].reset_index(drop=True);true=np.array([key_map[k] for k in meta.key])
    observed=np.load(HERE/'inputs/development_observed.npz');loaded={}
    for arm in ARMS[:3]:
        with np.load(HERE/f'ranking/development_union_20_{arm}.npz') as z:loaded[arm]={k:z[k] for k in ['ids','scores','offsets']}
    wanted=np.unique(loaded['pretrained']['ids']);rows=np.flatnonzero(np.isin(g,wanted))
    formulas=np.full(len(table),'',object);isotope=np.zeros(len(table),bool)
    for j,i in enumerate(rows):
        m=Chem.MolFromSmiles(table.smiles.iloc[i]);assert m is not None
        formulas[i]=rdMolDescriptors.CalcMolFormula(m);isotope[i]=any(a.GetIsotope()!=0 for a in m.GetAtoms())
        if (j+1)%25000==0:log('POSTHOC_FORMULA_PROGRESS',done=j+1,total=len(rows))
    counts={a:dict(catalog_absent=0,outside_window=0,operational_first=0,
        wrong_only_same_formula_predecessors=0,wrong_any_other_formula_predecessor=0,
        strict_only_same_formula=0,strict_any_other_formula=0,tied_without_strictly_better=0,
        top1_recovered_by_formula_oracle=0) for a in ARMS[:3]}
    restricted={a:[] for a in ARMS[:3]};detailed=[];isotopic_queries=0;ambiguous_ids=set()
    for q,target in enumerate(true):
        raw=[]
        for nm,pre in zip(observed['neutral'][q],observed['precursor'][q]):
            tolerance=pre*20e-6;lo=np.searchsorted(sorted_mass,nm-tolerance,'left');hi=np.searchsorted(sorted_mass,nm+tolerance,'right');raw.append(order[lo:hi])
        ix=np.unique(np.concatenate(raw));assert np.all(formulas[ix]!='')
        good=set(g[ix[formulas[ix]==str(meta.formula.iloc[q])]].tolist())
        mismatch=set(g[ix[formulas[ix]!=str(meta.formula.iloc[q])]].tolist())
        ambiguous_ids.update(good&mismatch);isotopic_queries+=int(isotope[ix].any())
        detail=dict(q=q,window_representations=len(ix),window_keys=len(set(g[ix])),same_formula_keys=len(good))
        for a in ARMS[:3]:
            z=loaded[a];lo,hi=z['offsets'][q:q+2];candidates=z['ids'][lo:hi];scores=z['scores'][lo:hi]
            match=np.array([int(i) in good for i in candidates]);v,rr=recalculate(candidates[match],scores[match],target);restricted[a].append(v)
            hit=np.flatnonzero(candidates==target);c=counts[a]
            if not len(hit):c['outside_window']+=1;detail[a]='outside_window';continue
            assert int(target) in good,'Gold formula missing from true candidate representations in observed window'
            at=int(hit[0]);strict=scores>scores[at]+1e-6
            if at==0:c['operational_first']+=1;detail[a]='first'
            else:
                label='wrong_any_other_formula_predecessor' if (~match[:at]).any() else 'wrong_only_same_formula_predecessors'
                c[label]+=1;detail[a]=label
                if rr==1:c['top1_recovered_by_formula_oracle']+=1
            if strict.any():
                label='strict_any_other_formula' if (~match[strict]).any() else 'strict_only_same_formula';c[label]+=1
            elif at>0:c['tied_without_strictly_better']+=1
        detailed.append(detail)
    result_arms={};groups=meta.scaffold_group.to_numpy()
    for a in ARMS[:3]:
        values=np.asarray(restricted[a]);restricted[a]=values
        raw=np.load(HERE/f'results/development_union_20_{a}_per_query.npz')['metrics']
        assert np.all(values[:,0]>=raw[:,0]-1e-12)
        result_arms[a]=dict(counts=counts[a],formula_oracle={name:float(values[:,j].mean()) for j,name in enumerate(NAMES)},
            formula_oracle_minus_open_mrr=float((values[:,0]-raw[:,0]).mean()),
            formula_oracle_minus_open_ci95=intervals(values[:,0]-raw[:,0],groups)[0].tolist())
        np.savez_compressed(HERE/f'results/posthoc_formula_{a}.npz',metrics=values)
    delta=restricted['pretrained'][:,0]-restricted['scratch'][:,0]
    raw_coco=pq.read_table(COCONUT,columns=['inchikey'],use_threads=False).column(0).to_pylist()
    plain_keys={str(k)[:14] for k in raw_coco if k is not None}
    plain_present=meta.key.isin(plain_keys).to_numpy()
    metric_coco=set(table.loc[(table.source&2)!=0,'key']);metric_present=meta.key.isin(metric_coco).to_numpy()
    extra=np.flatnonzero(metric_present&~plain_present)
    result=dict(status='POSTHOC_DIAGNOSTIC_COMPLETE',utc=utc(),seconds=time.monotonic()-start,
        primary_protocol_unchanged=True,gold_formula_used_only_after_scoring=True,parameters_fit=0,
        arms=result_arms,formula_restricted_pretrained_minus_scratch=dict(delta_mrr25=float(delta.mean()),ci95=intervals(delta,groups)[0].tolist()),
        catalogue_representations_parsed=len(rows),queries_with_isotopic_rival=isotopic_queries,
        admitted_isotopic_representations=int(isotope[rows].sum()),keys_with_multiple_formulas_in_query_windows=len(ambiguous_ids),
        coconut_coverage=dict(original_raw_inchikey14=int(plain_present.sum()),canonical_metric_key=int(metric_present.sum()),
            extra_canonical_queries=extra.tolist(),canonicalization_adds=len(extra)),
        known_limitations=['Observed development; formula oracle not a model','Union contains all query structures by provenance',
            'Precursor-error selection previously used formula-derived metadata; recovery gate does not demonstrate generalization'])
    pd.DataFrame(detailed).to_parquet(HERE/'results/posthoc_error_categories.parquet',index=False)
    save(HERE/'POSTHOC_COMPOSITION.json',result)
    log('POSTHOC_DIAGNOSTIC_COMPLETE',seconds=result['seconds'],summary={a:counts[a] for a in ARMS[:3]})

if __name__=='__main__':main()
