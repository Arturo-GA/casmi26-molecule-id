import subprocess as _sp, sys as _sys, json as _json, hashlib as _hash, shutil as _shutil
from pathlib import Path as _Path

assert PIPELINE_DONE and NEURAL_OK and CONSENSUS_OK and OUTSIDERS_OK
assert MERGE_REPORT.get('status')=='applied', MERGE_REPORT
_receipt=_json.loads((ROOT/'v43_execution_receipt.json').read_text())
assert not _receipt['main_errors'], _receipt
if IS_RERUN:
    assert not _receipt['placeholder_rows'], 'Full scoring run cannot contain placeholders'
else:
    assert _receipt['processed_molecules']==min(12,len(SAMPLE_IDS)), _receipt
_physical=PARALLAX_DIAGNOSTICS
assert not _physical.get('error') and not _physical.get('time_budget_exceeded')
assert 'skipped' not in str(_physical.get('status',''))
for _stage in _receipt['stages']:
    _item=_receipt['stages'][_stage] if isinstance(_receipt['stages'],dict) else _stage
    if isinstance(_item,dict):
        assert _item.get('status')=='ok' and not _item.get('error') and not _item.get('errors'),_item
        assert not _item.get('n_pred_fail',0) and not _item.get('n_feat_fail',0),_item
        assert _item.get('returncode',0) in (0,None),_item
_payloads=[p.parent for p in _Path('/kaggle/input').rglob('manifest.json')
           if 'r14-family-inference' in str(p)]
assert len(_payloads)==1,_payloads
_payload=_payloads[0];_manifest=_json.loads((_payload/'manifest.json').read_text())
for _name,_expected in _manifest['files'].items():
    assert _hash.sha256((_payload/_name).read_bytes()).hexdigest()==_expected,_name
_work=ROOT/'r14_families';_work.mkdir(exist_ok=True)
_shutil.copyfile(ROOT/'submission.csv',ROOT/'submission_base.csv')
_base_hash=_hash.sha256((ROOT/'submission_base.csv').read_bytes()).hexdigest()
_base=pd.read_csv(ROOT/'submission_base.csv',dtype=str,keep_default_na=False)
_processed=set(_receipt['processed_ids'])
_active=_base[_base.molecule_id.isin(_processed)].copy()
assert len(_active)==len(_processed)>0
_active.to_csv(_work/'baseline_active.csv',index=False)
_sp.run([_sys.executable,str(_payload/'pack.py'),'--queries',str(COMP/'test.parquet'),
         '--baseline',str(_work/'baseline_active.csv'),'--out',str(_work)],check=True,timeout=600)
_sp.run([_sys.executable,str(_payload/'score.py'),'--payload',str(_payload),'--work',str(_work),
         '--weights','/kaggle/input'],check=True,timeout=900)
_sp.run([_sys.executable,str(_payload/'finalize.py'),'--work',str(_work),
         '--baseline',str(_work/'baseline_active.csv'),'--library',str(ROOT/'neural_candidate_features.parquet'),
         '--output',str(_work/'submission_active.csv')],check=True,timeout=300)
_updated=pd.read_csv(_work/'submission_active.csv',dtype=str,keep_default_na=False).set_index('molecule_id').smiles.to_dict()
_result=_base.copy()
_result['smiles']=[_updated.get(mid,answer) for mid,answer in _base.itertuples(index=False)]
_result.to_csv(ROOT/'submission.csv',index=False)
assert _result.molecule_id.tolist()==SAMPLE_IDS
assert _result[~_result.molecule_id.isin(_processed)].equals(_base[~_base.molecule_id.isin(_processed)])
(_work/'run_scope.json').write_text(_json.dumps(dict(scoring_rerun=IS_RERUN,processed=len(_active),
    total_rows=len(_result),placeholder_rows=_receipt['placeholder_rows'],
    public_gain_validated=False,competition_submission=False),indent=2))
assert _hash.sha256((ROOT/'submission_base.csv').read_bytes()).hexdigest()==_base_hash
print('R14 integrated. Original base retained; competition submission not automatically sent.')
