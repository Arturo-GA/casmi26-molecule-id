"""Lock architecture using A, then report B without tuning or unsealing reserves."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from selector_model import *
from panel import Panel,summary,contrast,eligible

def main():
    assert not (HERE/'RESULTS.json').exists()
    settings(); start=time.monotonic(); panel_a=Panel('A')
    selection={}; ensemble_a={}; seed_models={}
    for arm in ARMS:
        per_seed=[]; seed_models[arm]={}
        for seed in SEEDS:
            path=HERE/f'models/{seed}_{arm}_best.pt'
            checkpoint_=torch.load(path,map_location='cpu',weights_only=False)
            assert checkpoint_['training_freeze_sha256']==sha(HERE/'TRAINING_FREEZE.json')
            epoch=checkpoint_['epoch']
            saved=loadz(HERE/f'evaluation/A_{seed}_{arm}_epoch{epoch}.npz')
            per_seed.append(saved['weights'])
            seed_models[arm][str(seed)]=dict(epoch=epoch,path=path.relative_to(ROOT).as_posix(),sha256=sha(path))
        weights=np.mean(np.stack(per_seed).astype(float),axis=0)
        metrics=panel_a.evaluate(weights)
        ensemble_a[arm]=weights
        selection[arm]=dict(metrics=summary(metrics),eligible=eligible(metrics,panel_a.baseline),models=seed_models[arm])
    allowed=[a for a in ARMS if selection[a]['eligible']]
    winner=max(allowed,key=lambda a:(selection[a]['metrics']['mrr25'],-ARMS.index(a))) if allowed else None
    # This file is written BEFORE reading/evaluating any B predictions with learned weights.
    lock=dict(utc=utc(),winner=winner,ensemble='equal_mean_of_three_A_selected_seed_weight_vectors',arms=selection,
        baseline_A=summary(panel_a.baseline),tie_order=list(ARMS),training_complete_sha256=sha(HERE/'TRAINING_COMPLETE.json'),
        training_freeze_sha256=sha(HERE/'TRAINING_FREEZE.json'),B_selected=False,sealed_read=False)
    assert not (HERE/'SELECTION_FREEZE.json').exists()
    save(HERE/'SELECTION_FREEZE.json',lock)
    state('EVALUATING_LOCKED_B',active_process=True,pid=os.getpid(),winner=winner)
    panel_b=Panel('B'); groups=panel_b.cache['groups']; reports={}; arrays={'uniform':panel_b.baseline,'groups':groups}
    weights_out={}
    for arm in ARMS:
        per_seed=[]; seed_reports={}
        for seed in SEEDS:
            record=seed_models[arm][str(seed)]
            path=ROOT/record['path'];assert sha(path)==record['sha256']
            net=Selector(arm).cuda()
            net.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['model'])
            w=weights_for(net,panel_b.features,panel_b.views['offsets']); del net
            metrics=panel_b.evaluate(w);per_seed.append(w)
            seed_reports[str(seed)]=dict(metrics=summary(metrics),delta_mrr=float((metrics[:,0]-panel_b.baseline[:,0]).mean()),epoch=record['epoch'])
            weights_out[f'{arm}_{seed}']=w;arrays[f'{arm}_{seed}']=metrics
        ensemble=np.mean(np.stack(per_seed).astype(float),axis=0)
        metrics=panel_b.evaluate(ensemble);arrays[arm]=metrics;weights_out[arm]=ensemble
        comparison=contrast(metrics,panel_b.baseline,groups)
        reports[arm]=dict(metrics=summary(metrics),comparison=comparison,seeds=seed_reports,guards=eligible(metrics,panel_b.baseline),
            targetlike=summary(metrics[panel_b.cache['tims']]),rare=summary(metrics[panel_b.cache['rare']]))
    np.savez_compressed(HERE/'evaluation/B_metrics.npz',**arrays)
    np.savez_compressed(HERE/'evaluation/B_weights.npz',**weights_out)
    passed=False
    if winner is not None:
        r=reports[winner]; d=r['comparison']['mrr25']
        passed=bool(d['delta']>=.005 and d['ci95'][0]>0 and r['guards'] and all(s['delta_mrr']>=0 for s in r['seeds'].values()))
    comparisons=dict(context_vs_per_view=contrast(arrays['context'],arrays['per_view'],groups),context_vs_metadata=contrast(arrays['context'],arrays['metadata'],groups))
    result=dict(utc=utc(),status='LEARNED_MULTIVIEW_PASSES_DEVELOPMENT_B' if passed else 'LEARNED_MULTIVIEW_INCREMENT_NOT_ESTABLISHED',
        winner=winner,gate_passed=passed,baseline_B=summary(panel_b.baseline),arms=reports,comparisons=comparisons,seconds=time.monotonic()-start,
        selection_sha256=sha(HERE/'SELECTION_FREEZE.json'),public_0480_improvement_established=False,sealed_read=False,
        interpretation='A/B reused internal development; all arms get identical real views. Metadata selector still combines spectral logits.',
        next_action='FROZEN_OUTER_MULTIVIEW_AND_CONTROLS_THEN_MATCHED_0480' if passed else 'AUDIT_FAILURE_AND_SELECT_DISTINCT_JUSTIFIED_HYPOTHESIS_NO_EXTRA_EPOCHS')
    save(HERE/'RESULTS.json',result)
    state('COMPLETE_PENDING_AUDIT',active_process=False,pid=None,scientific_status=result['status'],eta_minutes=0)
    log('LOCKED_B_COMPLETE',status=result['status'],winner=winner,baseline=result['baseline_B'])

if __name__=='__main__':main()
