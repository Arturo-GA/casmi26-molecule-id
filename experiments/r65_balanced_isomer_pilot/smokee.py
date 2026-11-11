import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from infere import *

assert not(E/'INFERENCE_SMOKE.json').exists()
cfg,data,contract,encoder,heads,tail=load()
identity=np.load(E/'pair_identity.npy')[0];oldpairs=np.load(c.R63/'inputs/train_pairs.npy')
position=np.flatnonzero(data.arrays['molecule'][oldpairs[:,0]]==identity[0]);assert len(position)==1
batch=r.a.old.batch(data,oldpairs[position]);old,new=dual_features(encoder,tail,batch,contract,np.zeros(2,int))
values=score_candidates(contract.fp[identity],old,new,old['logits'][0].cpu().numpy(),heads,heads['ordinary'])
error=float(np.max(abs(values['pair_unfrozen']-values['pair_frozen'])))
assert error<.002 and np.array_equal(values['ordinary'],values['pair_frozen'])
assert np.array_equal(values['ordinary'],values['baseline_replay'])
permuted=score_candidates(contract.fp[identity[::-1]],old,new,old['logits'][0].cpu().numpy(),heads,heads['ordinary'])
perr=max(float(np.max(abs(values[k][::-1]-permuted[k]))) for k in values);assert perr<2e-4
c.save(E/'INFERENCE_SMOKE.json',dict(utc=c.utc(),status='PASS',fit_only=True,no_training=True,
       initial_unfrozen_score_error=error,identical_head_predictions=True,candidate_permutation_error=perr,
       two_views_same_identity=True,optional_table_dependencies_not_required=True,
       source_pins={str(p.relative_to(c.ROOT)):c.sha(p) for p in [Path(__file__),E/'infere.py',E/'runtimee.py']}))
print('INFERENCE_SMOKE PASS',dict(initial_score_error=error,permutation_error=perr),flush=True)

