"""Independent dense mass matching, CPU inference and complete metric reconstruction."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
import torch
from train import Presence

def main():
    began=time.monotonic();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    training=read(HERE/'training_result.json');freeze=read(HERE/'training_freeze.json');pf=read(HERE/'development_prediction_freeze.json')
    sf=read(HERE/'development_score_freeze.json');result=read(HERE/'results/development_results.json');per=read(HERE/'results/development_per_query.json')
    pins=0
    for name,digest in freeze['code'].items():assert sha(HERE/name)==digest,name;pins+=1
    for bundle in [pf,sf]:
        for name,digest in bundle['files'].items():assert sha(HERE/name)==digest,name;pins+=1
    assert pf['training_result_sha256']==sha(HERE/'training_result.json')
    assert sf['prediction_manifest_sha256']==sha(HERE/'development_prediction_freeze.json')
    assert pf['utc']<sf['utc']<result['utc']
    offsets=np.load(R27/'inputs/offsets.npy');ion_ids=np.load(R27/'results/development_ion_ids.npy')
    mfp=np.load(R27/'inputs/molecule_fp.npy');ifp=np.load(R27/'inputs/ion_fp.npy',mmap_mode='r');desc=np.load(R27/'inputs/descriptors.npy',mmap_mode='r')
    probs={};rng=np.random.default_rng(27091);selected=rng.choice(len(ion_ids),256,replace=False);ions=ion_ids[selected];mids=np.searchsorted(offsets,ions,side='right')-1
    cpu_predictions=0
    for rec in training['models']:
        path=HERE/rec['path'];assert sha(path)==rec['sha256'];pins+=1
        ck=torch.load(path,map_location='cpu',weights_only=True);history=read(HERE/f"results/history_{rec['kind']}_{rec['seed']}.json")
        best=min(history,key=lambda e:e['cross_entropy']);assert best['epoch']==ck['epoch']==rec['best_epoch']
        assert all(v['steps']==256 for v in history) and ck['training_data_sha256']==pf['prepared_manifest_sha256']
        for k in ['cross_entropy','mrr','top1','n']:assert ck['validation'][k]==best[k]
        name=f"{rec['kind']}_{rec['seed']}";p=np.load(HERE/f'results/predictions_{name}.npz')['p'];probs[name]=p
        model=Presence(ck['input_dim'],ck['kind']);model.load_state_dict(ck['state_dict']);model.eval()
        for e in range(3):
            one=np.eye(3,dtype=np.float32)[np.full(len(ions),e)]
            x=np.concatenate([np.unpackbits(mfp[mids],axis=1),np.unpackbits(ifp[ions],axis=1),(desc[ions,None,:]*one[:,:,None]).reshape(len(ions),-1),one],axis=1)
            with torch.inference_mode():pred=torch.sigmoid(model(torch.tensor(x))-np.log(ck['pos_weight'])).numpy()
            np.testing.assert_allclose(pred,p[selected,e],rtol=8e-4,atol=4e-6);cpu_predictions+=len(pred)
    del mfp,ifp,desc
    old=np.load(R27/'results/development_scores.npz')
    panel=read(R27/'inputs/development.json');structures=read(R27/'inputs/structures.json');idx={s['key']:i for i,s in enumerate(structures)}
    archive=np.load(R27/'inputs/views.npz');mz=archive['mz'];vo=archive['offsets'];vm=read(R27/'inputs/views.json');vi={(v['molecule'],v['energy']):i for i,v in enumerate(vm)}
    masses=np.load(R27/'inputs/ion_mass.npy',mmap_mode='r');stored=np.load(HERE/'results/development_scores.npz');so=stored['offsets'];dense_checks=0;scoring_checks=0
    for qi,q in enumerate(panel):
        for ci,key in enumerate(q['candidate_keys']):
            a,b=offsets[idx[key]:idx[key]+2];pa,pb=np.searchsorted(ion_ids,[a,b]);theory=masses[a:b];acc={name:[] for name in ['uniform',*probs]}
            for e,energy in enumerate([20,40,60]):
                v=vi[idx[q['key']],energy];query=mz[vo[v]:vo[v+1]];distance=np.abs(query[:,None]-theory[None,:]);nearest=distance.argmin(axis=1)
                accepted=distance[np.arange(len(query)),nearest]<=np.maximum(.005,5e-6*np.maximum(query,theory[nearest]));observed=np.zeros(len(theory));observed[np.unique(nearest[accepted])]=1
                acc['uniform'].append(float(observed.sum()/np.sqrt(len(theory)*max(1,len(query)))))
                for name,values in probs.items():
                    p=values[pa:pb,e].astype(np.float64);acc[name].append(float(np.dot(observed,p)/(np.linalg.norm(p)*np.sqrt(max(1,len(query))))))
                dense_checks+=1
            for name,v in acc.items():
                np.testing.assert_allclose(np.mean(v),stored[name][so[qi]+ci],rtol=2e-10,atol=2e-12);scoring_checks+=1
    for name in old.files:
        if name!='offsets':np.testing.assert_array_equal(stored['initial_'+name if name!='uniform' else name],old[name])
    names=[n for n in stored.files if n!='offsets'];rankings={};checks=0
    for name in names:
        rr=[];ties=0
        for i,q in enumerate(panel):
            values=stored[name][so[i]:so[i+1]];target=q['candidate_keys'].index(q['key']);other=[j for j in range(len(values)) if j!=target]
            rank=1+sum(values[j]>=values[target]-1e-12 for j in other);rr.append(rank);assert per[i]['ranks'][name]==rank
            ties+=sum(values>=max(values)-1e-12)>1;checks+=1
        ranks=np.array(rr);rankings[name]=ranks;m=result['metrics'][name]
        np.testing.assert_allclose(np.mean(1/ranks),m['mrr'],rtol=0,atol=1e-14)
        assert int(sum(ranks==1))==m['top1'] and int(sum(ranks<=3))==m['top3'] and ties==m['top_score_ties']
        for st,ms in m['strata'].items():
            r=ranks[[i for i,q in enumerate(panel) if q['stratum']==st]]
            assert len(r)==ms['n'] and sum(r==1)==ms['top1'];np.testing.assert_allclose(np.mean(1/r),ms['mrr'])
    seeds=[27011,27012,27013];full=np.mean([1/rankings[f'full_{s}'] for s in seeds],axis=0);groups=sorted({q['scaffold'] for q in panel})
    for baseline,contrast in result['contrasts_mean_seed_mrr'].items():
        base=np.mean([1/rankings[f'{baseline}_{s}'] for s in seeds],axis=0) if baseline!='uniform' else 1/rankings[baseline]
        delta=full-base;group_rows=[np.array([i for i,q in enumerate(panel) if q['scaffold']==g]) for g in groups]
        totals=np.array([delta[ix].sum() for ix in group_rows]);n=np.array([len(ix) for ix in group_rows]);rng=np.random.default_rng(28031)
        draws=rng.integers(len(groups),size=(5000,len(groups)));boot=np.array([totals[d].sum()/n[d].sum() for d in draws])
        np.testing.assert_allclose(np.quantile(boot,[.025,.975]),contrast['ci95'],rtol=0,atol=1e-14)
        np.testing.assert_allclose(delta.mean(),contrast['delta'],rtol=0,atol=1e-14)
    report=dict(status='PASS_COMPLETE_DEVELOPMENT_AUDIT',utc=utc(),seconds=time.monotonic()-began,hash_pins=pins,cpu_gpu_probabilities=cpu_predictions,
        dense_mass_matching_conditions=dense_checks,independent_scores=scoring_checks,rankings=checks,bootstrap_contrasts=3,
        confirmation_query_read=False,source_result_sha256=sha(HERE/'results/development_results.json'),code_sha256=sha(Path(__file__)))
    save(HERE/'checks/development_audit.json',report);print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
