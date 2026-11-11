import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import sys,time,traceback
from pathlib import Path
import numpy as np,pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];R37=HERE.parent/'r37_strong_base_transfer';R48=HERE.parent/'r48_public_base_transfer';R49=HERE.parent/'r49_tims_public_reliability'
sys.path.insert(0,str(R49));from r49_common import read,save,sha,utc,loadz,disk,R10,R46
sys.path.insert(0,str(R37));from core import fuse,metric,summary,bootstrap

def state(stage,**kw):save(HERE/'state.json',dict(utc=utc(),experiment='R52',stage=stage,**kw))

def main():
    assert not (HERE/'RESULTS.json').exists() and not (HERE/'PREDICTION_FREEZE.json').exists();disk();start=time.monotonic();state('SCORING_CACHED_OWN_RETRIEVAL',active_process=True,pid=os.getpid())
    (HERE/'predictions').mkdir(exist_ok=True);paths=[Path(__file__),HERE/'PROTOCOL.txt',R37/'core.py',R37/'common.py',R37/'inputs/candidate_pools.json',R37/'inputs/representations.parquet',R37/'inputs/fingerprints.npy',R37/'inputs/spectra.npz',R37/'inputs/query_ids.json',R37/'inputs/spectrum_ids.json',R37/'predictions/pretrained_query_logits.npy',R37/'predictions/pretrained_spectral_logits.npy',R37/'predictions/candidate_scores.npz',R37/'predictions/frozen_selected_rankings.npz',R48/'cache/external_weights.npz',R48/'EXTERNAL_WEIGHTS_READY.json',R46/'SELECTION_FREEZE.json']
    save(HERE/'INPUT_FREEZE.json',dict(utc=utc(),files={p.relative_to(ROOT).as_posix():sha(p) for p in paths},sealed_read=False))
    pools=read(R37/'inputs/candidate_pools.json');ids=read(R37/'inputs/query_ids.json');sids=read(R37/'inputs/spectrum_ids.json');data=loadz(R37/'inputs/spectra.npz');gates=loadz(R48/'cache/external_weights.npz');assert ids==gates['query_ids'].tolist() and sids==gates['spectrum_ids'].tolist() and ids==[p['molecule_id'] for p in pools];np.testing.assert_array_equal(data['query'],gates['query'])
    names=[k for k in gates if k not in ('query','query_ids','spectrum_ids')];z=np.load(R37/'predictions/pretrained_spectral_logits.npy',mmap_mode='r');oldz=np.load(R37/'predictions/pretrained_query_logits.npy',mmap_mode='r');packed=np.load(R37/'inputs/fingerprints.npy',mmap_mode='r');reps=pd.read_parquet(R37/'inputs/representations.parquet');old=loadz(R37/'predictions/candidate_scores.npz');oldorders=loadz(R37/'predictions/frozen_selected_rankings.npz');orders={k:[] for k in ('fp','fp_mass16')};scores={k:[] for k in orders};counts=[];max_error=0.;independent_scores=0
    for q,pool in enumerate(pools):
        rows=np.flatnonzero(data['query']==q);counts.append(len(rows));repids=np.array(sorted({r for item in pool['identities'] for r in item['representations']}),int);lookup={int(r):i for i,r in enumerate(repids)};bits=np.unpackbits(packed[repids],axis=1).astype(float);weights=np.stack([gates[k][rows] for k in names]).astype(float);weights/=weights.sum(1,keepdims=True);u=gates['uniform'][rows].astype(float);u/=u.sum()
        logits=np.asarray(oldz[q],float)[None,:]+(weights-u[None,:])@np.asarray(z[rows],float);raw=logits@bits.T
        ppm=np.min(abs(reps.mass.to_numpy()[repids,None]-data['neutral'][rows][None,:])/data['precursor'][rows][None,:]*1e6,axis=1);penalty=16*old['scale'][q]*(ppm/20)**2
        gi=[np.array([lookup[r] for r in item['representations']],int) for item in pool['identities']];values={'fp':np.stack([raw[:,group].max(1) for group in gi],1),'fp_mass16':np.stack([(raw[:,group]-penalty[group]).max(1) for group in gi],1)};lo,hi=old['offsets'][q:q+2]
        for arm in orders:
            error=float(abs(values[arm][names.index('uniform')]-old[arm][lo:hi]).max());max_error=max(max_error,error);assert error<1e-9
            # Preserve the exact published float64 control when weights did not
            # change; matrix-matrix and matrix-vector BLAS can differ in last bits.
            for wi,w in enumerate(weights):
                if np.array_equal(w,u):values[arm][wi]=old[arm][lo:hi]
            ranks=np.stack([fuse(pool,s,arm,1.) for s in values[arm]]);np.testing.assert_array_equal(ranks[names.index('uniform')],oldorders['solo_'+arm][lo:hi]);orders[arm].append(ranks);scores[arm].append(values[arm])
        if q<32:
            # Alternate summation pathway verifies the learned shift itself.
            j=names.index('context');wanted=bits@np.asarray(oldz[q],float)
            for row,delta in zip(rows,weights[j]-u):wanted+=float(delta)*(bits@np.asarray(z[row],float))
            np.testing.assert_allclose(wanted,raw[j],atol=1e-9,rtol=0);independent_scores+=len(repids)
    arrays={k:np.concatenate(v,axis=1) for k,v in orders.items()};dest=HERE/'predictions/rankings.npz';np.savez_compressed(dest,**arrays,names=np.array(names,dtype=str),offsets=old['offsets'],counts=np.array(counts));np.savez_compressed(HERE/'predictions/scores.npz',**{k:np.concatenate(v,axis=1) for k,v in scores.items()},offsets=old['offsets'],names=np.array(names,dtype=str))
    save(HERE/'PREDICTION_FREEZE.json',dict(utc=utc(),rankings_sha256=sha(dest),scores_sha256=sha(HERE/'predictions/scores.npz'),uniform_score_max_error=max_error,uniform_query_arm_rankings_replayed=1024,independent_representation_scores_checked=independent_scores,query_answers_read=False,sealed_read=False))
    labels={r['molecule_id']:r for r in read(R10/'upload/labels.json')};groups=np.array([labels[p['molecule_id']]['scaffold'] for p in pools],dtype=str);eligible=(np.array(counts)>=2)&(np.array(counts)<=6);assert int(eligible.sum())==175;metrics={};base=[];outside=[]
    for q,pool in enumerate(pools):
        keys=[v['key'] for v in pool['identities']];true=keys.index(labels[pool['molecule_id']]['key']) if labels[pool['molecule_id']]['key'] in keys else -1;base.append(metric(np.arange(len(keys)),true)[0]);outside.append(true>=25 or true<0)
    base=np.stack(base);outside=np.array(outside);reports={};comparison={}
    for arm in arrays:
        m=np.zeros((len(names),len(pools),5));ranks_all=np.zeros((len(names),len(pools)),int)
        for q,pool in enumerate(pools):
            keys=[v['key'] for v in pool['identities']];true=keys.index(labels[pool['molecule_id']]['key']) if labels[pool['molecule_id']]['key'] in keys else -1;lo,hi=old['offsets'][q:q+2]
            for wi,name in enumerate(names):
                ranking=arrays[arm][wi,lo:hi];m[wi,q],rank=metric(ranking,true);ranks_all[wi,q]=rank
                np.testing.assert_array_equal(np.sort(ranking),np.arange(len(keys)));inverse=np.empty(len(keys),int);inverse[ranking]=np.arange(1,len(keys)+1);indrank=int(inverse[true]) if true>=0 else 0;assert indrank==rank
                independent=np.zeros(5) if true<0 else np.array([1/indrank if indrank<=25 else 0,float(indrank==1),float(indrank<=3),float(indrank<=25),1.]);np.testing.assert_array_equal(m[wi,q],independent)
        metrics[arm]=m;reports[arm]={name:dict(all=summary(m[wi]),eligible=summary(m[wi,eligible]),outside_public25_recovered=int(((m[wi,:,3]>0)&outside).sum())) for wi,name in enumerate(names)}
        delta=m[names.index('context')]-m[names.index('uniform')];ci=bootstrap(delta[eligible,:4],groups[eligible]);comparison[arm]={key:dict(delta=float(delta[eligible,i].mean()),ci95=ci[i].tolist()) for i,key in enumerate(('mrr25','top1','top3','recall25'))}
    m=metrics['fp_mass16'];u=m[names.index('uniform')];primary=m[names.index('context')];new=int((outside&(primary[:,3]>0)&(u[:,3]==0)).sum());lost=int((outside&(primary[:,3]==0)&(u[:,3]>0)).sum());assignment=primary-np.mean([m[names.index(f'shuffle_{k}')] for k in range(5)],0);aci=bootstrap(assignment[eligible,0],groups[eligible])[0];seed_delta={str(s):float((m[names.index(f'context_{s}'),eligible,0]-u[eligible,0]).mean()) for s in (420,421,422)};p=comparison['fp_mass16'];guards=dict(mrr_effect=p['mrr25']['delta']>=.005,mrr_lower_positive=p['mrr25']['ci95'][0]>0,top1=p['top1']['delta']>=-.01,all_seeds_nonnegative=all(v>=0 for v in seed_delta.values()),correct_assignment=bool(aci[0]>0),new_outside_public25_recoveries=new>=3)
    passed=all(guards.values());result=dict(utc=utc(),status='OWN_MULTIVIEW_EXTERNAL_RECOVERY_SIGNAL' if passed else 'OWN_MULTIVIEW_EXTERNAL_RECOVERY_NOT_ESTABLISHED',gate_passed=passed,queries=512,eligible=175,reports=reports,contrasts=comparison,seed_deltas=seed_delta,outside_public25_new_recoveries=new,outside_public25_lost_recoveries=lost,correct_assignment=dict(delta=float(assignment[eligible,0].mean()),ci95=aci.tolist()),public_baseline=summary(base),guards=guards,seconds=time.monotonic()-start,sealed_read=False,observed_development=True,whole_0480_stack=False,query_energy_unknown=True,competition_submission=False,next_action='DESIGN_FROZEN_PROTECTED_RECOVERY_FUSION' if passed else 'REVIEW_DOMAIN_SHIFT_AND_CANDIDATE_SPECIFIC_EVIDENCE;NO_MORE_R10_WEIGHT_GRID')
    for path,h in read(HERE/'INPUT_FREEZE.json')['files'].items():assert sha(ROOT/path)==h,path
    save(HERE/'RESULTS.json',result);save(HERE/'COMPLETED_REVIEW.json',dict(utc=utc(),status='AUDIT_PASSED',source_pins_verified=len(paths),uniform_score_max_error=max_error,uniform_rankings_replayed=1024,rank_metrics_checked=2*len(names)*512,independent_representation_scores_checked=independent_scores,result_sha256=sha(HERE/'RESULTS.json'),no_new_gpu_or_training=True,sealed_read=False));state('COMPLETE_AUDITED',active_process=False,pid=None,scientific_status=result['status'])
    central=ROOT/'experiments/research_cycle_20261104.json';cycle=read(central);assert cycle['current_experiment']=='R52';cycle.update(updated_utc=utc(),active_process=False,next_action=result['next_action'])
    for item in cycle['experiments']:
        if item['id']=='R52':item.update(stage='COMPLETE_AUDITED',scientific_status=result['status'])
    save(central,cycle)
    with (ROOT/'experiments/STATUS.txt').open('a',encoding='utf8') as out:out.write('\n\n'+utc()+' R52 '+result['status']+'; learned own-model measurement weights on fixedR37external pool, no publicweight adjustments or newtraining. Newoutside25 recoveries='+str(new)+', lost='+str(lost)+'. No0.480claim/submission/reserve. Next:'+result['next_action']+'\n')
    print({k:result[k] for k in ('status','contrasts','outside_public25_new_recoveries','outside_public25_lost_recoveries','guards')},flush=True)

if __name__=='__main__':
    try:main()
    except BaseException as ex:state('ERROR_NEEDS_INSPECTION',active_process=False,pid=None,error=repr(ex),traceback=traceback.format_exc());raise
