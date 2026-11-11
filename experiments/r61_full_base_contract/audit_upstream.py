"""Check R61v1's completed frozen pipeline, without opening outcome labels."""
import os
for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[n]='1'
from pathlib import Path
import hashlib, json, importlib.util
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import rdkit

HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    assert rdkit.__version__=='2026.03.3'
    out=HERE/'output_v1';extra=HERE/'output_v1_extra'
    archived=read(HERE/'V1_TERMINAL_RECONCILIATION.json')
    assert archived['kernel_status']=='ERROR'
    for name,item in archived['files'].items():assert sha(out/name)==item['sha256'],name
    log=(out/'r61_full_base.log').read_text(encoding='utf-8')
    assert "FileNotFoundError: [Errno 2] No such file or directory: '/kaggle/working/ours_bundle/final_model.pt'" in log
    assert log.count('Traceback (most recent call last):')==1
    receipt=read(out/'v43_execution_receipt.json');execution=read(out/'execution_receipt.json')
    assert execution['source_sha256']==read(HERE/'SOURCE_CONTRACT.json')['frozen_sha256']
    assert execution['is_full_run'] and execution['processed_molecules']==12
    assert receipt['rdkit']=='2026.03.3' and receipt['placeholder_rows']==receipt['main_errors']==0
    assert receipt['processed_molecules']==receipt['input_molecules']==receipt['output_rows']==12
    for name,stage in receipt['stages'].items():
        assert stage['status']=='ok' and not stage.get('errors'),name
        assert not stage.get('n_pred_fail',0) and not stage.get('n_feat_fail',0),name
    assert sha(extra/'v43_mounted_input_hashes.json')==receipt['mounted_input_inventory']['sha256']
    assert sha(out/'submission_baseline0465.csv')==receipt['submission']['sha256']
    assert sha(HERE/'inputs/queries_smoke12.parquet')==receipt['test']['sha256']
    q=pd.read_parquet(HERE/'inputs/queries_smoke12.parquet').sort_values('spectrum_id').reset_index(drop=True)
    effective=pd.read_parquet(out/'effective_query_spectra.parquet').sort_values('spectrum_id').reset_index(drop=True)
    assert set(effective.columns)-set(q.columns)=={'nm'}
    for col in q.columns:
        for a,b in zip(q[col],effective[col]):
            if isinstance(a,(np.ndarray,list)):np.testing.assert_array_equal(a,b)
            else:assert (pd.isna(a) and pd.isna(b)) or a==b,(col,a,b)
    sample=pd.read_csv(HERE/'inputs/sample_smoke12.csv',dtype=str,keep_default_na=False)
    baseline=pd.read_csv(out/'submission_baseline0465.csv',dtype=str,keep_default_na=False)
    assert baseline.molecule_id.tolist()==sample.molecule_id.tolist()
    f=pd.read_parquet(out/'frozen_candidate_evidence.parquet')
    assert len(f)==300 and f.processed.all() and f.molecule_id.nunique()==12
    spec=importlib.util.spec_from_file_location('r61_metric',HERE/'upload/metric_key.py')
    metric=importlib.util.module_from_spec(spec);spec.loader.exec_module(metric)
    for mid,smis in baseline.itertuples(index=False):
        g=f[f.molecule_id==mid].sort_values('baseline_rank')
        assert smis.split(';')==g.smiles.tolist()
        keys=[metric.metric_key(s) for s in g.smiles]
        assert keys==g.metric_key.tolist() and len(set(keys))==25
        assert g.baseline_rank.tolist()==list(range(1,26))
    for name in ('main','engine2'):
        r=read(out/f'r61_reference_{name}.json')
        assert r['status']=='PASS' and r['identities_removed']==312 and r['remaining_forbidden']==0
    pub=pd.read_parquet(out/'neural_public.parquet');wrong=pd.read_parquet(out/'neural_ours.parquet')
    pd.testing.assert_frame_equal(pub,wrong)
    assert pub.neural_ok.all() and np.isfinite(pub.neural_score).all()
    payload=read(extra/'e004_candidate_inputs.json')
    assert set(payload['prefusion'])==set(sample.molecule_id)
    outsider=pd.read_parquet(out/'outsider_evidence.parquet')
    spec=importlib.util.spec_from_file_location('r61_outsiders',HERE/'source/outsiders.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    rebuilt=mod.collect(payload,f,mod.load_identity(HERE/'source/frozen_0465.ipynb'),20,30)
    pd.testing.assert_frame_equal(rebuilt,outsider)
    names=['submission_baseline0465.csv','frozen_candidate_evidence.parquet','effective_query_spectra.parquet',
           'execution_receipt.json','v43_execution_receipt.json','r61_reference_main.json','r61_reference_engine2.json',
           'r61_candidate_context.json','frozen_run_info.json','neural_public.parquet','outsider_evidence.parquet']
    sources={n:'output_v1/'+n for n in names}
    sources.update({n:'output_v1_extra/'+n for n in ('e004_candidate_inputs.json','v43_mounted_input_hashes.json')})
    inventory=read(extra/'v43_mounted_input_hashes.json')
    prior=[r for r in inventory if r['path'].endswith('/pool_popularity.csv')];assert len(prior)==1
    result=dict(status='PASS_UPSTREAM_REUSE_ONLY',utc=datetime.now(timezone.utc).isoformat(),
        source_kernel='jarturo/casmi26-r61-full-base-masked-smoke',source_version=1,
        queries=12,spectra=51,candidates=300,outsiders=240,official_metric_keys_recomputed=True,
        query_values_exact=True,reference_mask_pass=True,core_runtime_errors=0,
        simulator_scored_queries={k:v['n_mols_scored'] for k,v in receipt['stages'].items()},
        simulator_coverage_not_all_queries=True,public_scorer_duplicated_in_invalid_v1=True,
        files={n:dict(source=rel,sha256=sha(HERE/rel)) for n,rel in sources.items()},
        prior_same_run_fingerprint=prior[0],prior_fingerprint_is_partial=True,
        second_scorer_and_all_downstream_layers_must_be_recomputed=True,
        accuracy_evaluated=False,sealed_reserves_opened=False,full0480_result_valid=False)
    (HERE/'UPSTREAM_REUSE_AUDIT.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('files','prior_same_run_fingerprint')},indent=2))
if __name__=='__main__':main()
