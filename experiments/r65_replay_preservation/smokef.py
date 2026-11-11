"""Query-only smoke across FIT, outer, external and shared-condition paths."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from inferf import *

@torch.no_grad()
def main():
    assert not(R/'INFERENCE_SMOKE.json').exists()
    cfg,data,contract,encoder,teacher,heads,tails=load()
    for m in [encoder,teacher,*heads.values(),*tails.values()]:m.eval().requires_grad_(False)
    init_error=baseline_error=raw_error=permutation_error=feature_error=0.;checks=0
    fp=np.load(c.R35/'catalogue/fingerprints.npy',mmap_mode='r');groups=np.load(A/'inputs/catalogue_groups.npy')
    mass=np.load(A/'inputs/catalogue_mass.npy');order=np.argsort(mass,kind='stable');masses=mass[order]
    pairs=np.load(c.R34/'inputs/development_pairs.npy');obs=npz(c.R35/'inputs/development_observed.npz');ref=npz(E/'outer_scores.npz')
    for q in (0,2048,4095):
        rows=pairs[q];f=encode_all(encoder,tails,e.r.a.old.batch(data,rows[None,:]),contract,np.zeros(2,int))
        ix=window(masses,order,obs['neutral'][q],obs['precursor'][q],20);gi,inv=np.unique(groups[ix],return_inverse=True)
        values=packed_scores(fp[ix],f,heads,teacher);lo,hi=ref['offsets'][q:q+2];assert np.array_equal(gi,ref['ids'][lo:hi])
        for n,v in values.items():
            grouped=np.full(len(gi),-np.inf);np.maximum.at(grouped,inv,v)
            if n in NEW_ARMS:init_error=max(init_error,float(abs(v-values['baseline']).max(initial=0.)))
            elif n=='baseline':baseline_error=max(baseline_error,float(abs(grouped-ref[n][lo:hi]).max(initial=0.)))
            else:raw_error=max(raw_error,float(abs(grouped-ref[n][lo:hi]).max(initial=0.)))
        if len(ix):
            short=fp[ix[:8]];normal=packed_scores(short,f,heads,teacher);rev=packed_scores(short[::-1].copy(),f,heads,teacher)
            permutation_error=max(permutation_error,max(float(abs(normal[n][::-1]-rev[n]).max()) for n in normal))
        checks+=1
    ext=npz(c.R37/'inputs/spectra.npz');pools=c.read(c.R37/'inputs/candidate_pools.json');efp=np.load(c.R37/'inputs/fingerprints.npy');ref=npz(E/'external_scores.npz')
    for q in (0,256,511):
        rows=np.flatnonzero(ext['query']==q);f=encode_all(encoder,tails,external_batch(ext,rows),contract,np.zeros(len(rows),int));pool=pools[q]
        reps=np.array(sorted({j for item in pool['identities'] for j in item['representations']}),int);where={int(j):i for i,j in enumerate(reps)}
        values=packed_scores(efp[reps],f,heads,teacher);lo,hi=ref['offsets'][q:q+2]
        for n,v in values.items():
            val=np.array([max(v[where[j]] for j in item['representations']) for item in pool['identities']])
            if n in NEW_ARMS:init_error=max(init_error,float(abs(v-values['baseline']).max(initial=0.)))
            elif n=='baseline':baseline_error=max(baseline_error,float(abs(val-ref[n][lo:hi]).max(initial=0.)))
            else:raw_error=max(raw_error,float(abs(val-ref[n][lo:hi]).max(initial=0.)))
        checks+=1
    views=np.load(D/'query_views.npy');over=np.load(D/'query_condition_override.npy');mask=np.load(D/'query_override_mask.npy')
    for q in np.flatnonzero(mask)[[0,-1]]:
        rows=views[q][views[q]>=0];batch=e.r.a.old.batch(data,rows[None,:]);batch['conditions']=torch.tensor(np.broadcast_to(over[q],(len(rows),6)).copy(),device='cuda')
        f=encode_all(encoder,tails,batch,contract,np.zeros(len(rows),int))
        for n in NEW_ARMS:
            feature_error=max(feature_error,float(abs(f[n]['logits']-f['baseline']['logits']).max()),float(abs(f[n]['global_mean']-f['baseline']['global_mean']).max()))
        checks+=1
    assert init_error<.002 and baseline_error<.002 and raw_error<1e-8 and permutation_error<.002 and feature_error<2e-4
    out=dict(status='PASS',utc=c.utc(),queries=checks,no_labels_joined=True,training=False,
        initial_score_error=init_error,baseline_error=baseline_error,raw_error=raw_error,
        permutation_error=permutation_error,shared_condition_feature_error=feature_error,
        same_math_backend=True,source_pins={str(p.relative_to(c.ROOT)):c.sha(p) for p in [Path(__file__),R/'inferf.py',R/'runtimef.py']})
    c.save(R/'INFERENCE_SMOKE.json',out);print(c.c.json.dumps(out),flush=True)

if __name__=='__main__':main()
