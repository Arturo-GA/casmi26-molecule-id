import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r34_common import *
from runtime import *
from evaluation import evaluate

torch_settings(torch);cfg=read(HERE/'config.json');prep=read(HERE/'prepared.json');data=TrainingData(R32/'data');contract=Targets()
nets,opts,scheds=build(cfg,prep['total_steps']);restore(HERE/'checks/technical_resume.pt',nets,opts,scheds)
result=evaluate(nets,data,contract,'technical','pipeline_check')
pairs=np.load(HERE/'checks/technical_pairs.npy');ids=np.asarray(data.arrays['molecule'][pairs[:,0]])
target=np.unpackbits(contract.fp[ids],axis=1);negative=np.load(HERE/'checks/technical_negatives.npy')
checks={}
for arm in nets:
    logits=np.load(HERE/f'evaluation/technical/pipeline_check_{arm}_logits.npy')
    saved=np.load(HERE/f'evaluation/technical/pipeline_check_{arm}_per_identity.npz')
    expected=np.logaddexp(0,-np.asarray(logits,float)*(2*target.astype(float)-1)).mean(1)
    np.testing.assert_allclose(expected,saved['bce'],rtol=1e-12,atol=1e-12)
    rankings=[]
    for q,row in enumerate(negative):
        candidate=[int(ids[q])]+[int(v) for v in row if v>=0];bits=np.unpackbits(contract.fp[candidate],axis=1)
        scores=np.sum(bits*np.asarray(logits[q],float),axis=1);truth=scores[0]
        above=sum(v>truth+1e-6 for v in scores);tied=sum(abs(v-truth)<=1e-6 for v in scores);positions=range(above+1,above+tied+1)
        rankings.append([sum(1/x for x in positions if x<=25)/tied,int(above==0)/tied,sum(x<=3 for x in positions)/tied,(2*above+tied+1)/2])
    np.testing.assert_allclose(rankings,saved['ranked'],rtol=1e-12,atol=1e-12)
    checks[arm]=dict(rankings_replayed=8,proper_losses_replayed=8)
report=dict(status='PASS_R34_EVALUATION_PREFLIGHT',utc=utc(),technical_only=True,checks=checks,
    evaluation_code_sha256=sha(HERE/'evaluation.py'),preflight_code_sha256=sha(Path(__file__)),
    cpu_postprocessing='independent summed candidate scores and logistic loss',confirmation_access=False)
save(HERE/'checks/evaluation_preflight.json',report);print(json.dumps(report,indent=2))
