"""Validate immutable artifacts and population contracts; no fitting or spectra."""
import hashlib,json,math,time
from pathlib import Path

HERE=Path(__file__).resolve().parent
CPU0=time.process_time()
def load(name):return json.loads((HERE/name).read_text(encoding='utf-8'))
def sha(name):return hashlib.sha256((HERE/name).read_bytes()).hexdigest()

def main():
    result=load('SUMMARY.json');freeze=load('FREEZE.json');part=load('PARTITION.json');features=load('FEATURE_AUDIT.json')
    checks={
      'code':sha('run.py')==freeze['code_sha256'],
      'protocol':sha('PROTOCOL.txt')==freeze['protocol_sha256'],
      'partition':sha('PARTITION.json')==freeze['partition_sha256'],
      'identities':sha('data/identities.json')==freeze['identities_sha256'],
      'components':sha('data/components.json')==part['components_sha256'],
      'scores':sha('data/all_scores.json')==result['all_scores_sha256'],
      'metrics':sha('data/metrics.json')==result['metrics_sha256'],
      'features':sha('FEATURE_AUDIT.json')==result['feature_audit_sha256'],
      'freeze':sha('FREEZE.json')==result['freeze_sha256']}
    assert all(checks.values())
    records={r['metric_key']:r for r in load('data/identities.json')}
    scores=load('data/all_scores.json');metrics=load('data/metrics.json');assert len(scores)==len(metrics)==59
    assert len({r['metric_key'] for r in scores})==len(scores)
    fit={k for k,r in records.items() if r['connected'] and r['unambiguous'] and r['split']=='train'}
    fit_components={records[k]['component_id'] for k in fit}
    eligible={k for k,r in records.items() if r['ranking_eligible'] and r['split']=='heldout'}
    assert set(r['metric_key'] for r in scores)==eligible
    effective_count=0;heldout_pool_with_train_candidate=0;target_tied_count=0
    for score,metric in zip(scores,metrics):
        key=score['metric_key'];record=records[key]
        assert score['component_id']==record['component_id'] and score['component_id'] not in fit_components
        assert score['candidates']==record['candidates'] and key in score['candidates']
        assert len(score['candidates'])==len(set(score['candidates']))>=2
        assert all(records[c]['formulas']==record['formulas'] for c in score['candidates'])
        assert metric['scores']==score['scores'] and metric['metric_key']==key
        assert set(score['scores'])=={'A','Cbag','Cedge','Cperm0','Cperm1','Cperm2'}
        for arm,values in score['scores'].items():
            assert len(values)==len(score['candidates']) and all(math.isfinite(x) for x in values)
            assert -1.000000001<=min(values)<=max(values)<=1.000000001
        effective_count+=any(score['feature_effective'])
        heldout_pool_with_train_candidate+=bool(set(score['candidates']) & fit)
        target_tied_count+=any(x['true_tie_size']>1 for x in metric['metrics'].values())
    assert effective_count==result['effective']['identities']==27
    assert result['primary']['components']==25 and result['effective']['components']==14
    assert not result['student_design_gate_passed'] and result['status']=='NO_PASS'
    assert all(v['max_solve_residual']<1e-9 and v['finite'] for v in result['fit_checks'].values())
    assert all(v['max_abs_train_train_delta']>0 and v['max_abs_heldout_train_delta']>0 for v in features['kernel_effectiveness'].values())
    selected=load('data/selected_rows.json');assert len(selected)==len(set(selected))==features['selected_rows']
    out={'status':'PASS','scope':'artifact integrity/population/finite scores; independent metric audit separate',
         'hash_checks':checks,'query_identities':len(scores),'query_components':25,'fit_identities':len(fit),
         'effective_queries':effective_count,'effective_components':14,
         'queries_with_at_least_one_fit_identity_as_candidate':heldout_pool_with_train_candidate,
         'queries_with_target_tie_in_any_arm':target_tied_count,
         'pool_scope':'all915 local structures, true formula; rivals may be fitted identities by frozen contract',
         'null_kernels_changed_on_train_and_heldout':True,'trained_student':False,'competitive_integration':False,
         'summary_sha256':sha('SUMMARY.json'),'validator_sha256':sha('validate.py'),
         'cpu_seconds':time.process_time()-CPU0}
    (HERE/'VALIDATION.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(out))

if __name__=='__main__':main()
