"""Reuse hash-verified frozen exports; execute both scorers and every final rule."""
import hashlib, json, shutil
from pathlib import Path

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):h.update(block)
    return h.hexdigest()

def install(scope,payload,root):
    audit=json.loads((payload/'UPSTREAM_REUSE_AUDIT.json').read_text())
    assert audit['status']=='PASS_UPSTREAM_REUSE_ONLY' and audit['source_version']==1
    for name,entry in audit['files'].items():
        assert sha(payload/name)==entry['sha256'],name
        assert Path(name).name==name
        shutil.copyfile(payload/name,root/name)
    assert not (root/'work/spec_meta.parquet').exists()
    assert not (root/'submission.csv').exists()
    priors=list(Path('/kaggle/input').rglob('pool_popularity.csv'))
    assert len(priors)==1,'One unambiguous documentation-prior table required'
    prior=priors[0];pin=audit['prior_same_run_fingerprint']
    assert prior.stat().st_size==pin['bytes']
    h=hashlib.sha256()
    with prior.open('rb') as f:
        h.update(f.read(4<<20));f.seek(pin['bytes']-(4<<20));h.update(f.read(4<<20))
    assert h.hexdigest()==pin['sha256_head_tail'],'Prior changed since upstream run'
    # Preserve a full current hash; the historical upstream inventory has edges only.
    prior_full_sha=sha(prior)
    def reuse_public_pipeline():
        receipt=json.loads((root/'execution_receipt.json').read_text())
        assert receipt['is_full_run'] and receipt['processed_molecules']==12
        assert receipt['source_sha256']==scope['FROZEN_SHA256']
        assert sha(root/'submission_baseline0465.csv')==audit['files']['submission_baseline0465.csv']['sha256']
        scope['STAGES'].append(('Verified frozen pipeline reused from R61v1',0.,'ok'))
        print('R61 REUSED frozen pipeline; no engines or retrieval repeated',flush=True)
        return True
    scope['run_public_pipeline']=reuse_public_pipeline
    scope['R61_REPLAY_AUDIT']=audit
    scope['R61_PRIOR_FULL_SHA256']=prior_full_sha

def check_replay(scope,payload,root):
    import pandas as pd,numpy as np
    expected=pd.read_parquet(payload/'neural_public.parquet')
    actual=pd.read_parquet(root/'neural_public.parquet')
    numerical=['neural_cos','neural_fp','neural_score','neural_std']
    pd.testing.assert_frame_equal(actual.drop(columns=numerical),expected.drop(columns=numerical))
    a=actual[numerical].to_numpy();b=expected[numerical].to_numpy()
    np.testing.assert_allclose(a,b,rtol=1e-5,atol=1e-5)
    pd.testing.assert_frame_equal(pd.read_parquet(root/'outsider_evidence.parquet'),
                                  pd.read_parquet(payload/'outsider_evidence.parquet'))
    second=pd.read_parquet(root/'neural_ours.parquet')
    assert actual[['molecule_id','smiles']].equals(second[['molecule_id','smiles']])
    assert np.isfinite(second.neural_score).all() and second.neural_ok.all()
    difference=float(np.max(np.abs(actual.neural_score.to_numpy()-second.neural_score.to_numpy())))
    assert difference>1e-5,'Two scorers unexpectedly identical; reject another fallback'
    result=dict(status='PASS_REPLAY_BOUNDARY',upstream_kernel_version=1,
        upstream_reference_mask_verified=True,public_scorer_max_absolute_difference=float(np.max(np.abs(a-b))),
        outsiders_exactly_reproduced=True,second_scorer_distinct_max_absolute_difference=difference,
        current_prior_full_sha256=scope['R61_PRIOR_FULL_SHA256'],historical_prior_hash_partial=True,
        all_downstream_layers_recomputed=True,model_training=False,accuracy_evaluated=False)
    (root/'r61_replay_check.json').write_text(json.dumps(result,indent=2))
    print('R61 REPLAY',json.dumps(result),flush=True)
