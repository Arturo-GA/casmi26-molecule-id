import sys,copy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from learning import *

@torch.inference_mode()
def main():
    assert not (HERE/'B_RESULTS.json').exists();settings();start=time.monotonic();selection=read(HERE/'SELECTION_FREEZE.json');x=loadz(HERE/'cache/B_features.npz');weights={};replays={}
    for arm in ARMS:
        arms=[]
        for seed in SEEDS:
            item=selection['arms'][arm][str(seed)];path=ROOT/item['path'];assert sha(path)==item['sha256'];ck=torch.load(path,map_location='cpu',weights_only=True);net=Gate(arm).cuda();net.load_state_dict(ck['model']);net.eval();w=net(torch.tensor(x['features'],device='cuda'),torch.tensor(x['valid'],device='cuda')).cpu().numpy();cpu=copy.deepcopy(net).cpu();expected=cpu(torch.tensor(x['features']),torch.tensor(x['valid'])).numpy();err=float(abs(w-expected).max());assert err<2e-6;replays[f'{arm}_{seed}']=err;weights[f'{arm}_{seed}']=w;arms.append(w);del net,cpu
        weights[arm]=np.mean(np.stack(arms).astype(float),axis=0)
    weights['uniform']=x['valid']/x['valid'].sum(1,keepdims=True)
    for k in range(5):
        rng=np.random.default_rng(51000+k);w=weights['public_context'].copy()
        for q,n in enumerate(x['valid'].sum(1)):w[q,:n]=w[q,rng.permutation(n)]
        weights[f'shuffle_{k}']=w
    dest=HERE/'evaluation/B_predictions.npz';np.savez_compressed(dest,**weights);save(HERE/'B_PREDICTION_FREEZE.json',dict(utc=utc(),sha256=sha(dest),selection_sha256=sha(HERE/'SELECTION_FREEZE.json'),cpu_gpu_weight_replay_errors=replays,B_truth_joined=False))
    B=Panel('B');names=list(weights);metrics=np.stack([B.metrics(weights[name]) for name in names]);reports={name:summary(metrics[i]) for i,name in enumerate(names)};u=metrics[names.index('uniform')];primary=metrics[names.index('public_context')];groups=B.c['groups'];delta=contrast(primary,u,groups)
    competitors={name:contrast(primary,metrics[names.index(name)],groups) for name in ('own_context','metadata_public','shuffled_public')};seeds={str(seed):contrast(metrics[names.index(f'public_context_{seed}')],u,groups) for seed in SEEDS};control=contrast(primary,np.mean([metrics[names.index(f'shuffle_{k}')] for k in range(5)],0),groups)
    guards=dict(mrr_effect=delta['mrr25']['delta']>=.005,top1=delta['top1']['delta']>=-.01,recall25=delta['recall25']['delta']>=-.005,all_seeds_nonnegative=all(v['mrr25']['delta']>=0 for v in seeds.values()),own_objective_not_better=competitors['own_context']['mrr25']['delta']>=0,shuffled_supervision_not_better=competitors['shuffled_public']['mrr25']['delta']>=0)
    passed=all(guards.values());status='DESTINATION_SELECTOR_PASSES_B_SCREEN' if passed else 'DESTINATION_SELECTOR_B_SCREEN_FAILED'
    np.savez_compressed(HERE/'evaluation/B_metrics.npz',metrics=metrics,names=np.array(names,dtype=str),groups=np.array(groups,dtype=str))
    result=dict(utc=utc(),status=status,screen_passed=passed,queries=len(u),reports=reports,primary=delta,competitor_contrasts=competitors,seed_contrasts=seeds,correct_assignment=control,guards=guards,seconds=time.monotonic()-start,screen_is_development_only=True,no_outer_evaluation_yet=True,sealed_read=False)
    save(HERE/'B_RESULTS.json',result);state('B_SCREEN_PENDING_AUDIT',active_process=False,pid=None,scientific_status=status);log('B_SCREEN',status=status,primary=delta,guards=guards)

if __name__=='__main__':main()
