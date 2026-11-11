"""Read-only provenance and prediction replay from completed R34 checkpoints."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r34_common import *
import numpy as np,torch,copy,gc
from runtime import AcquisitionStructural,make_heads,digest_model
from foundation_model import SpectrumFoundation
from training_io import TrainingData

def state_digest(state):
    h=hashlib.sha256()
    for name,v in state.items():h.update(name.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def independent_outputs(out,stats,n):
    f=np.asarray(stats['fp_frequency'],np.float32);w=np.asarray(stats['positive_weight'],np.float32)
    prior=np.log(f/(1-f));logits=out['fingerprint_logits'].detach().cpu().numpy()
    weighted=np.where(np.array(stats['fp_active']),logits,prior+np.log(w))
    props=out['property_values'].detach().cpu().numpy();props=np.where(np.array(stats['property_active']),props,0.)
    return (weighted-np.log(w)).reshape(n,2,-1).mean(1),props.reshape(n,2,-1).mean(1)

def main():
    start=time.monotonic();assert read(HERE/'checks/completed_metrics_audit.json')['status']=='PASS_R34_COMPLETED_METRIC_AUDIT'
    torch_settings(torch);cfg=read(HERE/'config.json');stats=read(HERE/'inputs/target_statistics.json');done=read(HERE/'TRAINING_COMPLETE.json')
    evaluation=read(HERE/'evaluation/development/best_internal.json');initial=torch.load(HERE/'models/initial.pt',map_location='cpu',weights_only=False)
    for arm,source in [('pretrained','best_development.pt'),('scratch','initial.pt')]:
        old=torch.load(R33/f'models/{source}',map_location='cpu',weights_only=False)['model'];checked=0
        for name,tensor in initial['models'][arm].items():
            if name.startswith(('fingerprint.','properties.')):continue
            assert torch.equal(tensor,old[name]),(arm,name);checked+=1
        print('INITIAL_BACKBONE_PROVENANCE',arm,checked,flush=True);del old
    for name,value in initial['models']['pretrained'].items():
        if name.startswith(('fingerprint.','properties.')):
            assert torch.equal(value,initial['models']['scratch'][name]) and torch.equal(value,initial['models']['acquisition'][name])
    assert not initial['models']['pretrained']['fingerprint.2.weight'].any()
    assert not initial['models']['pretrained']['properties.2.weight'].any()
    last=torch.load(HERE/'models/last.pt',map_location='cpu',weights_only=False)
    assert last['position']['epoch']==8 and last['position']['step']==54062 and last['position']['presentations']==1704496
    assert last['position']['freeze_sha256']==sha(HERE/'RUN_FREEZE.json')
    data=TrainingData(R32/'data');pairs=np.load(HERE/'inputs/development_pairs.npy');lengths=data.lengths[pairs].sum(1)
    sample=np.unique(np.r_[np.random.default_rng(340349).choice(len(pairs),48,replace=False),np.argsort(lengths)[-2:]])
    cpu_sample=np.array([i for i in sample if lengths[i]<=1500][:8]);assert len(cpu_sample)==8
    reports={};numeric_diagnostics={};torch.cuda.reset_peak_memory_stats()
    for arm in cfg['arms']:
        path=HERE/f'models/{arm}_best_internal.pt';selected=torch.load(path,map_location='cpu',weights_only=False)
        assert selected['run_freeze_sha256']==sha(HERE/'RUN_FREEZE.json') and selected['epoch']==done['best'][arm]['epoch']
        assert selected['criterion']==done['best'][arm]['criterion']
        if selected['epoch']==8:assert state_digest(selected['model'])==state_digest(last['models'][arm])
        sentinels=['net.0.weight','net.2.weight'] if arm=='acquisition' else ['peak_input.0.weight','local.layers.0.linear1.weight','global_.layers.0.linear1.weight']
        assert all(not torch.equal(selected['model'][name],initial['models'][arm][name]) for name in sentinels)
        if arm=='acquisition':
            heads=make_heads(cfg,stats);net=AcquisitionStructural(*heads)
        else:net=SpectrumFoundation(**cfg['model'])
        net.load_state_dict(selected['model']);net.eval().requires_grad_(False)
        assert digest_model(net)==evaluation['model_hashes'][arm]
        stored=np.load(HERE/f'evaluation/development/best_internal_{arm}_logits.npy',mmap_mode='r')
        stored_props=np.load(HERE/f'evaluation/development/best_internal_{arm}_properties.npy',mmap_mode='r')
        with torch.no_grad():
            cb,_=data.batch(pairs[cpu_sample].reshape(-1),device='cpu');output=net(cb)
            cpu_logits,cpu_props=independent_outputs(output,stats,len(cpu_sample))
            default_error=[float(abs(cpu_logits-stored[cpu_sample]).max()),float(abs(cpu_props-stored_props[cpu_sample]).max())]
            default_pass=bool(np.allclose(cpu_logits,stored[cpu_sample],rtol=1e-4,atol=.002) and np.allclose(cpu_props,stored_props[cpu_sample],rtol=1e-4,atol=.002))
            cpu_backend='default'
            if not default_pass:
                # Investigate CPU fused Transformer arithmetic without changing
                # weights, stored GPU predictions, or the original tolerance.
                fastpath=torch.backends.mha.get_fastpath_enabled()
                try:
                    torch.backends.mha.set_fastpath_enabled(False);output=net(cb)
                    cpu_logits,cpu_props=independent_outputs(output,stats,len(cpu_sample));cpu_backend='unfused_math'
                finally:torch.backends.mha.set_fastpath_enabled(fastpath)
            pools=read(HERE/'inputs/development_pools.json');fp=np.load(R32/'data/fingerprints_train.npy',mmap_mode='r');rank_changes=[];order_details=[]
            development_ids=np.load(HERE/'inputs/development_ids.npy')
            for j,index in enumerate(cpu_sample):
                bits=np.unpackbits(fp[pools[index]],axis=1).astype(float)
                first=bits@np.asarray(cpu_logits[j],float);second=bits@np.asarray(stored[index],float)
                rank_changes.append(int(np.any((first[:,None]-first[None,:]>1e-6)!=(second[:,None]-second[None,:]>1e-6))))
                if rank_changes[-1]:
                    truth=pools[index].index(int(development_ids[index]))
                    def truth_result(scores):
                        above=int((scores>scores[truth]+1e-6).sum());tied=int((abs(scores-scores[truth])<=1e-6).sum());positions=list(range(above+1,above+tied+1))
                        return dict(expected_rank=sum(positions)/tied,mrr25=sum(1/p for p in positions if p<=25)/tied,top1=int(above==0)/tied,top3=sum(p<=3 for p in positions)/tied)
                    order_details.append(dict(development_index=int(index),candidates=len(first),cpu=truth_result(first),gpu=truth_result(second),max_candidate_score_difference=float(abs(first-second).max())))
            numeric_diagnostics[arm]=dict(default_cpu_max_errors=default_error,default_cpu_original_tolerance_pass=default_pass,
                checked_cpu_backend=cpu_backend,checked_cpu_max_errors=[float(abs(cpu_logits-stored[cpu_sample]).max()),float(abs(cpu_props-stored_props[cpu_sample]).max())],
                cpu_fingerprint_tolerance_pass=bool(np.allclose(cpu_logits,stored[cpu_sample],rtol=1e-4,atol=.002)),
                cpu_max_probability_difference=float(abs(1/(1+np.exp(-np.clip(cpu_logits,-60,60)))-1/(1+np.exp(-np.clip(stored[cpu_sample],-60,60)))).max()),
                cpu_property_tolerance_pass=bool(np.allclose(cpu_props,stored_props[cpu_sample],rtol=1e-4,atol=.002)),
                changed_candidate_order_queries=sum(rank_changes),changed_orders=order_details,cpu_queries=len(cpu_sample),original_tolerance=dict(rtol=1e-4,atol=.002))
            save(HERE/'checks/cpu_numeric_diagnostics.json',numeric_diagnostics)
            # Preserve/report the failed CPU logit tolerance, not loosen it.
            # The primary experiment ran on GPU; verify that exact backend below
            # and require unchanged candidate ordering in the CPU sample.
            assert np.isfinite(cpu_logits).all()
            assert np.isfinite(cpu_props).all()
            net=net.cuda();errors=[];per_query=[]
            # Individual pairs change batching/padding from the original inference.
            for index in sample:
                b,_=data.batch(pairs[index],device='cuda')
                assert set(b)=={'peaks','peak_mask','block_sample','block_order','block_counts','conditions','adduct','instrument','hide_mass','hide_intensity'}
                out=net(b);logits,props=independent_outputs(out,stats,1)
                np.testing.assert_allclose(logits[0],stored[index],rtol=1e-4,atol=.002)
                np.testing.assert_allclose(props[0],stored_props[index],rtol=1e-4,atol=.002)
                errors.append([float(abs(logits[0]-stored[index]).max()),float(abs(props[0]-stored_props[index]).max())]);per_query.append(int(index))
        reports[arm]=dict(best_epoch=selected['epoch'],checkpoint_sha256=sha(path),model_digest=evaluation['model_hashes'][arm],
            gpu_queries=len(sample),cpu_queries=len(cpu_sample),gpu_max_errors=np.max(errors,axis=0).tolist(),
            cpu_max_errors=[float(abs(cpu_logits-stored[cpu_sample]).max()),float(abs(cpu_props-stored_props[cpu_sample]).max())],
            cpu_numeric_diagnostic=numeric_diagnostics[arm],backbone_updates_verified=sentinels,query_indices=per_query)
        print('CHECKPOINT_REPLAY',arm,json.dumps({k:v for k,v in reports[arm].items() if k!='query_indices'}),flush=True)
        del net,selected,out,output;gc.collect();torch.cuda.empty_cache()
    cpu_logits_pass=all(v['cpu_fingerprint_tolerance_pass'] for v in numeric_diagnostics.values())
    cpu_order_preserved=not any(v['changed_candidate_order_queries'] for v in numeric_diagnostics.values())
    result=dict(status='PASS_R34_CHECKPOINT_REPLAY' if cpu_logits_pass and cpu_order_preserved else 'VERIFIED_GPU_REPLAY_WITH_CPU_PORTABILITY_LIMIT',utc=utc(),seconds=time.monotonic()-start,arms=reports,
        same_initial_structural_heads=True,initial_backbones_match_R33_sources=True,technical_weights_not_reused=True,
        final_checkpoint_position_verified=True,trained_weights_match_evaluation=True,no_model_updates=True,
        peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,confirmation_access=False,
        code_sha256=sha(Path(__file__)),sample_seed=340349,external_independent_review=False,
        gpu_replay_original_tolerance_pass=True,cpu_logit_tolerance_all_pass=cpu_logits_pass,cpu_candidate_order_unchanged=cpu_order_preserved,
        cpu_portability_caveat='CPU FP32 can exceed the original logit tolerance and alter candidate ordering. Primary metrics use the original GPU predictions; test each deployment backend before adoption.')
    save(HERE/'checks/completed_checkpoint_replay.json',result)
    save(HERE/'checks/review_state.json',dict(stage='COMPLETION_CHECKS_FINISHED',utc=utc(),pid=None,cpu_logit_tolerance_all_pass=cpu_logits_pass))
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
