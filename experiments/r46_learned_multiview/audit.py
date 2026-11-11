"""Post-fit file, selection, rank, and GPU replay audit. No label-based choices."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from selector_model import *
from panel import Panel,eligible,summary

def main():
    assert not (HERE/'COMPLETED_REVIEW.json').exists();settings();start=time.monotonic()
    pins=read(HERE/'TRAINING_FREEZE.json')['files']
    for p,h in pins.items():assert sha(ROOT/p)==h,p
    result=read(HERE/'RESULTS.json');selection=read(HERE/'SELECTION_FREEZE.json')
    assert sha(HERE/'SELECTION_FREEZE.json')==result['selection_sha256']
    panel_a=Panel('A');panel_b=Panel('B');rankings=0;replays={}
    for arm in ARMS:
        for seed in SEEDS:
            possible=[]
            for epoch in range(9):
                saved=loadz(HERE/f'evaluation/A_{seed}_{arm}_epoch{epoch}.npz')
                actual=panel_a.evaluate(saved['weights'])
                np.testing.assert_array_equal(actual,saved['metrics']);rankings+=len(actual)
                if epoch==0 or eligible(actual,panel_a.baseline):possible.append((float(actual[:,0].mean()),-epoch))
            selected=-max(possible)[1]
            record=selection['arms'][arm]['models'][str(seed)]
            assert selected==record['epoch']
            path=ROOT/record['path'];assert sha(path)==record['sha256']
            net=Selector(arm).cuda();net.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['model'])
            actual=weights_for(net,panel_a.features,panel_a.views['offsets'])
            expected=loadz(HERE/f'evaluation/A_{seed}_{arm}_epoch{selected}.npz')['weights']
            error=float(abs(actual-expected).max());assert error<=2e-6
            net.eval()
            ix,mask=indices(panel_b.views['offsets'],np.arange(32))
            x=torch.tensor(np.asarray(panel_b.features[ix]),device='cuda');valid=torch.tensor(mask,device='cuda')
            with torch.no_grad():
                w=net(x,valid);perm=torch.tensor([5,0,3,1,4,2],device='cuda')
                wp=net(x[:,perm],valid[:,perm]);perr=float((wp-w[:,perm]).abs().max());assert perr<2e-6
            replays[f'{arm}_{seed}']=dict(A_weight_max_error=error,B_permutation_max_error=perr);del net
    metrics=loadz(HERE/'evaluation/B_metrics.npz');weights=loadz(HERE/'evaluation/B_weights.npz')
    for arm,w in weights.items():
        actual=panel_b.evaluate(w);np.testing.assert_array_equal(actual,metrics[arm]);rankings+=len(actual)
    report=dict(utc=utc(),status='AUDIT_PASSED',scientific_status=result['status'],pinned_files_verified=len(pins),rankings_reconstructed=rankings,
        model_replays=replays,seconds=time.monotonic()-start,sealed_read=False,public_base_transfer_established=False,
        result_sha256=sha(HERE/'RESULTS.json'),selection_sha256=sha(HERE/'SELECTION_FREEZE.json'))
    save(HERE/'COMPLETED_REVIEW.json',report)
    lines=[f"R46 {result['status']}",f"A-selected winner: {result['winner']}",f"B uniform MRR {result['baseline_B']['mrr25']:.6f}; Top1 {result['baseline_B']['top1']:.6f}"]
    for arm,r in result['arms'].items():lines.append(f"{arm}: MRR {r['metrics']['mrr25']:.6f}; Top1 {r['metrics']['top1']:.6f}; delta {r['comparison']['mrr25']}")
    lines.extend(['Development panels previously observed. No verified improvement on public0.480.',result['next_action'],f'Audit: {rankings} rankings reconstructed;9 selected models replayed.'])
    (HERE/'REVIEWED_RESULTS.txt').write_text('\n'.join(lines)+'\n',encoding='utf8')
    state('COMPLETE_AUDITED',active_process=False,pid=None,scientific_status=result['status'],eta_minutes=0)
    log('AUDIT_COMPLETE',**report)

if __name__=='__main__':main()
