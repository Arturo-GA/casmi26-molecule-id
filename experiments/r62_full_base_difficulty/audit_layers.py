"""Attribute observed errors to archived, actual pipeline layers; no tuning."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import json,hashlib,importlib.util
from functools import lru_cache
from datetime import datetime,timezone
import pandas as pd
HERE=Path(__file__).resolve().parent
BRIDGE=HERE.parent/'r61_full_base_bridge96'
OUT=BRIDGE/'output'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    assert not(HERE/'LAYER_ATTRIBUTION.json').exists()
    spec=importlib.util.spec_from_file_location('metric',HERE.parent/'r61_full_base_contract/upload/metric_key.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    key=lru_cache(maxsize=20000)(mod.metric_key)
    truth=pd.read_csv(BRIDGE/'per_query.csv').set_index('molecule_id')
    integrity=json.loads((OUT/'r61_runtime_integrity.json').read_text())
    paths={'frozen0465':OUT/'submission_baseline0465.csv',
           'V1':HERE/'layer_exports/variants/submission_V1.csv',
           'V2':HERE/'layer_exports/variants/submission_V2.csv',
           'CUSTOM':HERE/'layer_exports/variants/submission_CUSTOM.csv',
           'final0480':OUT/'r61_baseline_0480_masked.csv'}
    assert sha(paths['V2'])==integrity['merge']['input_sha256']['v2']
    assert sha(paths['CUSTOM'])==integrity['merge']['input_sha256']['custom']
    assert sha(paths['final0480'])==integrity['merge']['output_sha256']
    # The wrapper overwrites this mutable control filename with CUSTOM later.
    # Immutable variant exports match the runtime provenance hashes above.
    assert sha(HERE/'layer_exports/submission_control_V2.csv')==sha(paths['CUSTOM'])
    frames={n:pd.read_csv(p,dtype=str).set_index('molecule_id') for n,p in paths.items()}
    for n,f in frames.items():assert set(f.index)==set(truth.index)
    ranks=pd.DataFrame(index=truth.index)
    for n,f in frames.items():
        ranks[n]=[([key(s) for s in f.loc[mid,'smiles'].split(';')].index(truth.loc[mid,'true_key'])+1) for mid in truth.index]
    report={n:{'top1':int((ranks[n]==1).sum()),'mrr25':float((1/ranks[n]).mean())} for n in frames}
    frag=pd.read_csv(HERE/'layer_exports/spectral_parallax_audit.csv').set_index('molecule_id')
    harmed=(ranks.CUSTOM==1)&(ranks.final0480>1)
    assert set(ranks.index[harmed])==set(integrity['merge']['moved_ids'])
    evidence=pd.read_parquet(OUT/'frozen_candidate_evidence.parquet')
    matches=evidence.merge(truth[['true_key']],left_on='molecule_id',right_index=True)
    matches=matches[matches.metric_key==matches.true_key]
    assert len(matches)==96
    neural={n:pd.read_parquet(OUT/p) for n,p in [('public','neural_public.parquet'),('second','neural_ours.parquet'),('ensemble','neural_candidate_features.parquet')]}
    cases=[]
    for mid in ranks.index[ranks.final0480>1]:
        t=truth.loc[mid,'true_key'];nn={}
        for n,f in neural.items():
            g=f[f.molecule_id==mid];keys=[key(s) for s in g.smiles];scores=g.neural_score.to_numpy();s=scores[keys.index(t)]
            greater=int((scores>s).sum());ties=int((scores==s).sum())
            nn[n]={'first_rank':greater+1,'tied_candidates':ties,'expected_rank':greater+(ties+1)/2}
            assert ties==1,'Legacy reciprocal-MRR rank labels require no ties to equal actual rank'
        cases.append(dict(molecule_id=mid,true_ranks={n:int(ranks.loc[mid,n]) for n in frames},
             fragment_audit={k:(v.item() if hasattr(v,'item') else v) for k,v in frag.loc[mid].to_dict().items() if pd.notna(v)},neural_ranks=nn))
    result=dict(utc=datetime.now(timezone.utc).isoformat(),status='EXACT_ARCHIVED_LAYER_ATTRIBUTION',n=96,layers=report,
         cases=cases,absolute_main_true_rank_counts={str(k):int(v) for k,v in matches.main_rank.value_counts().items()},
         conclusion='All three lost Top1 introduced by fragment-check leader moves; no Top1 lost in V1/V2/CUSTOM neural fusion. Tail rank damage separated in case table.',
         mutable_control_filename='submission_control_V2.csv equals CUSTOM export, not V2. Attribution uses immutable variants verified against runtime hashes.',
         limits='Observed saturated training-exposed panel. Descriptive, not permission to tune deployment weights; individual motor order conditional on frozen25 is not a retrieval ablation.',
         files={str(p.relative_to(HERE.parent.parent)):sha(p) for p in [Path(__file__),*paths.values(),HERE/'layer_exports/spectral_parallax_audit.csv',OUT/'r61_runtime_integrity.json']})
    (HERE/'LAYER_ATTRIBUTION.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
