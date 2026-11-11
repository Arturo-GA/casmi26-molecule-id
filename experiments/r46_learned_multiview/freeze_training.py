import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
import numpy as np,pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)

def main():
    assert not (HERE/'TRAINING_FREEZE.json').exists();disk()
    smoke=read(HERE/'checks/selector_smoke.json');assert set(smoke['models'])=={'per_view','context','metadata'}
    v=loadz(HERE/'inputs/fit_views.npz');meta=pd.read_parquet(R32/'data/training_identities.parquet',columns=['formula','identity_group'])
    neg=np.load(HERE/'inputs/fit_negatives_alias_filtered.npy');valid=neg>=0;safe=np.maximum(neg,0);ids=v['identity_indices'];role=np.load(R34/'inputs/identity_role.npy')
    assert (role[ids]==0).all() and (role[neg[valid]]==0).all()
    formula=meta.formula.to_numpy();group=meta.identity_group.to_numpy()
    assert np.all((formula[safe]==formula[ids,None])|~valid)
    assert np.all((group[safe]!=group[ids,None])|~valid)
    for p,h in read(HERE/'FIT_CACHE_COMPLETE.json')['files'].items():assert sha(HERE/p)==h
    for name,record in read(HERE/'VALIDATION_CACHE_COMPLETE.json')['panels'].items():
        for key,digest in [('features','sha256'),('logits','logits_sha256'),('views','views_sha256')]:assert sha(ROOT/record[key])==record[digest]
    paths=list(HERE.glob('*.py'))+list(HERE.glob('*.ps1'))+[HERE/'TRAINING_PLAN.txt',HERE/'TRAINING_IMPLEMENTATION.txt',HERE/'ENCODER_FREEZE.json',HERE/'FIT_CACHE_COMPLETE.json',HERE/'VALIDATION_CACHE_COMPLETE.json',HERE/'CANDIDATE_CACHE_COMPLETE.json',HERE/'checks/selector_smoke.json',HERE/'checks/negative_alias_audit.json']
    paths+=list((HERE/'inputs').glob('*'))+[HERE/'cache'/n for n in ('fit_logits.npy','fit_features.npy','A_features.npy','B_features.npy','A_candidates.npz','B_candidates.npz')]
    paths += [R32/'data/fingerprints_train.npy',R32/'data/training_identities.parquet',R34/'inputs/target_statistics.json',R34/'inputs/identity_role.npy']
    save(HERE/'TRAINING_FREEZE.json',dict(utc=utc(),files={p.relative_to(ROOT).as_posix():sha(p) for p in paths},fit_identities=len(ids),fit_negative_pairs=int(valid.sum()),same_formula_negatives_verified=True,identity_alias_negatives_excluded=True,sealed_read=False))
    state('READY_FOR_SELECTOR_TRAINING',active_process=False,pid=None,eta_minutes=None,spectra_done=len(v['rows']),spectra_total=len(v['rows']))

if __name__=='__main__':main()
