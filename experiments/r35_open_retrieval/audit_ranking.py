"""Independent real-data replay without accessing any query answer."""
from r35_common import *
import numpy as np,pandas as pd

def main():
    start=time.monotonic();manifest=read(HERE/'ranking/manifest.json')
    assert not manifest['query_labels_read']
    table=pd.read_parquet(HERE/'catalogue/representations.parquet')
    fp=np.load(HERE/'catalogue/fingerprints.npy',mmap_mode='r')
    identity_keys=read(HERE/'ranking/identity_keys.json');mapping={k:i for i,k in enumerate(identity_keys)}
    gids=np.array([mapping[k] for k in table.key]);source=table.source.to_numpy();mass=table.mass.to_numpy()
    stats=read(R34/'inputs/target_statistics.json');p=np.clip(np.array(stats['fp_frequency']),1e-6,1-1e-6);prior=np.log(p/(1-p))
    rng=np.random.default_rng(SEED+1);checks=0;maxerr=0.;queries={}
    for panel in ('internal','development'):
        obs=np.load(HERE/f'inputs/{panel}_observed.npz');logits={a:np.load(prediction_path(panel,a),mmap_mode='r') for a in ARMS[:3]}
        queries[panel]=sorted(rng.choice(4096,32,replace=False).tolist())
        for cat in CATALOGS:
            for ppm in PPMS:
                outputs={a:np.load(HERE/f'ranking/{panel}_{cat}_{ppm}_{a}.npz') for a in ARMS}
                for q in queries[panel]:
                    low=obs['neutral'][q]-obs['precursor'][q]*ppm*1e-6;high=obs['neutral'][q]+obs['precursor'][q]*ppm*1e-6
                    admitted=((mass[:,None]>=low)&(mass[:,None]<=high)).any(1)
                    if cat=='coconut':admitted&=(source&2)!=0
                    ix=np.flatnonzero(admitted);expected_ids=set(gids[ix]);allbits=np.unpackbits(np.asarray(fp[ix]),axis=1)
                    for a in ARMS:
                        b=outputs[a];lo,hi=b['offsets'][q:q+2];saved_ids=b['ids'][lo:hi];saved_scores=b['scores'][lo:hi]
                        assert set(saved_ids)==expected_ids,('Candidate set mismatch',panel,cat,ppm,q,a)
                        if a=='mass_only':
                            raw=-np.min(abs(mass[ix,None]-obs['neutral'][q])/obs['precursor'][q]*1e6,axis=1) if len(ix) else np.empty(0)
                        else:
                            z=np.array(logits[a][q],dtype=np.float64) if a in logits else prior
                            raw=np.array([sum(z[np.flatnonzero(bits)].tolist()) for bits in allbits])
                        independent={}
                        for gid,value in zip(gids[ix],raw):independent[int(gid)]=max(independent.get(int(gid),-np.inf),float(value))
                        expected=np.array([independent[int(gid)] for gid in saved_ids])
                        error=float(np.max(abs(saved_scores-expected))) if len(expected) else 0.
                        maxerr=max(maxerr,error);assert error<1e-8,('Independent score mismatch',error)
                        if len(expected):assert expected.max()-expected[0]<=1e-8
                        checks+=1
    result=dict(status='PASS',utc=utc(),seconds=time.monotonic()-start,real_queries=queries,rankings_replayed=checks,
        max_absolute_score_error=maxerr,query_answers_read=False,candidate_sets_exhaustive_mass_test=True,
        source_filter_test=True,bit_sum_and_group_max_independent=True,independent_external_reviewer=False)
    save(HERE/'checks/ranking_replay.json',result);log('RANKING_REPLAY_PASS',checks=checks,max_error=maxerr)
