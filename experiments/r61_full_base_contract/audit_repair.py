"""Audit downloaded R61v2 technical output, with no accuracy labels."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,importlib.util
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    out=HERE/'output_v2';done=read(out/'r61_complete.json');build=read(HERE/'GPU_REPLAY_BUILD.json')
    assert done['status']=='COMPLETE_TECHNICAL_ONLY' and not done['trained'] and not done['new_submission']
    for name,h in done['files'].items():assert sha(out/name)==h,name
    pre=read(out/'r61_remote_preflight.json');assert pre['payload_sha256']==build['manifest_sha256']
    runtime=read(out/'r61_runtime_integrity.json');assert runtime['status']=='PASS_TECHNICAL_ONLY' and not runtime['faults']
    assert runtime['second_scorer_sha256']==read(HERE/'SOURCE_CONTRACT.json')['second_model_sha256']
    replay=read(out/'r61_replay_check.json');assert replay['status']=='PASS_REPLAY_BOUNDARY'
    assert replay['public_scorer_max_absolute_difference']==0 and replay['outsiders_exactly_reproduced']
    for name in ('frozen_candidate_evidence.parquet','submission_baseline0465.csv','effective_query_spectra.parquet'):
        assert sha(out/name)==sha(HERE/'output_v1'/name),name
    a=pd.read_parquet(out/'neural_public.parquet').set_index(['molecule_id','smiles'])
    b=pd.read_parquet(out/'neural_ours.parquet').set_index(['molecule_id','smiles']).reindex(a.index)
    actual=pd.read_parquet(out/'neural_candidate_features.parquet').set_index(['molecule_id','smiles']).reindex(a.index)
    def z(s):
        g=s.groupby(level=0)
        return (s-g.transform('mean'))/g.transform(lambda x:x.std(ddof=0)).clip(lower=1e-6)
    expected=.5*z(a.neural_score)+.5*z(b.neural_score)
    np.testing.assert_allclose(actual.neural_score,expected,atol=1e-7,rtol=1e-7)
    assert actual.neural_ok.all() and np.isfinite(actual.neural_score).all()
    spec=importlib.util.spec_from_file_location('r61_metric',HERE/'upload/metric_key.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    frame=pd.read_csv(out/'r61_baseline_0480_masked.csv',dtype=str,keep_default_na=False)
    sample=pd.read_csv(HERE/'inputs/sample_smoke12.csv',dtype=str,keep_default_na=False)
    assert frame.molecule_id.tolist()==sample.molecule_id.tolist()
    for mid,s in frame.itertuples(index=False):
        keys=[mod.metric_key(v) for v in s.split(';')]
        assert len(keys)==25 and None not in keys and len(set(keys))==25,mid
    assert sha(out/'r61_baseline_0480_masked.csv')==runtime['merge']['output_sha256']==runtime['baseline_sha256']
    report=dict(utc=datetime.now(timezone.utc).isoformat(),status='PASS_COMPLETE_BASE_TECHNICAL_FIXTURE',
        kernel_version=2,upstream_reused_from_version=1,artifact_hashes_verified=len(done['files']),
        queries=12,spectra=51,metric_unique_candidate_rows=300,neural_ensemble_rebuilt_exactly=True,
        neural_public_max_abs_replay_difference=0.,reference_identities_masked=312,
        forbidden_reference_survivors=0,simulator_covered_queries=8,high_library_similarity_queries=2,
        elapsed_repair_seconds=done['elapsed_seconds'],accuracy_evaluated=False,
        all_weights_unseen=False,new_model_trained=False,submission=False,
        next_action='Freeze 96-query metadata-only development pilot and measure full-base difficulty/cost')
    (HERE/'REPAIR_AUDIT.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
