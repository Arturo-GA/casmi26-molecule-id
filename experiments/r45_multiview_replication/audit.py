import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r44_common import *
import pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)
def main():
    for manifest in ('INPUT_FREEZE.json','EVALUATION_FREEZE.json'):
        for p,h in read(HERE/manifest)['files'].items():assert sha(ROOT/p)==h,p
    for n,h in read(HERE/'prediction_freeze.json')['files'].items():assert sha(HERE/'predictions'/n)==h
    v=loadz(HERE/'inputs/views.npz');m=loadz(HERE/'evaluation/metrics.npz');s=loadz(HERE/'evaluation/scores.npz');meta=pd.read_parquet(R32/'data/training_identities.parquet').iloc[v['identity_indices']]
    keys=read(R35/'ranking/identity_keys.json');lookup={k:i for i,k in enumerate(keys)};checked=0
    for q in range(len(meta)):
        lo,hi=s['offsets'][q:q+2];hit=np.flatnonzero(s['keys'][lo:hi]==lookup[meta.iloc[q].key])
        for j in range(2):
            want=np.zeros(4)
            if len(hit):
                a=s['scores'][lo:hi,j];x=a[hit[0]];before=np.count_nonzero(a>x+1e-6);nt=np.count_nonzero(abs(a-x)<=1e-6)
                want=np.mean([[1/r if r<=25 else 0,r==1,r<=3,r<=25] for r in range(before+1,before+nt+1)],axis=0)
            np.testing.assert_allclose(want,m['metrics'][j,q],atol=1e-12,rtol=0);checked+=1
        vl,vh=v['offsets'][q:q+2];individual=m['individual'][vl:vh];nold=int(v['original_count'][q]);extra=vh-vl-nold
        np.testing.assert_allclose(m['metrics'][2,q],individual.mean(0),atol=1e-12,rtol=0)
        assert abs(m['metrics'][3,q,0]-individual[:nold,0].max())<1e-12
        assert abs(m['metrics'][4,q,0]-individual[:,0].max())<1e-12
        if extra==0:np.testing.assert_array_equal(m['metrics'][0,q],m['metrics'][1,q])
    # Independently replay 32 candidate-score groups directly from cached per-spectrum logits.
    f=loadz(R36/'features/internal.npz');fp=np.load(R35/'catalogue/fingerprints.npy',mmap_mode='r');z=np.load(HERE/'predictions/spectral_logits.npy',mmap_mode='r')
    sample=np.random.default_rng(44045).choice(len(meta),32,replace=False);maxerr=0.
    for q in sample:
        original=int(v['query_indices'][q]);lo,hi=f['offsets'][original:original+2];vl,vh=v['offsets'][q:q+2];nold=int(v['original_count'][q])
        x=np.unpackbits(fp[f['rep_ids'][lo:hi]],axis=1).astype(float);addition=x@np.asarray(z[vl+nold:vh],float).T
        raw=(f['fp'][lo:hi]*nold+addition.sum(1))/(vh-vl)-16*f['scale'][original]*f['penalties'][lo:hi,3]
        keys,inv=np.unique(f['keys'][lo:hi],return_inverse=True);score=np.full(len(keys),-np.inf);np.maximum.at(score,inv,raw)
        sl,sh=s['offsets'][q:q+2];np.testing.assert_array_equal(keys,s['keys'][sl:sh]);err=float(abs(score-s['scores'][sl:sh,1]).max());assert err<1e-8;maxerr=max(maxerr,err)
    r=read(HERE/'RESULTS.json');report=dict(status='COMPLETE_AUDITED',utc=utc(),scientific_status=r['status'],rankings_reconstructed=checked,
      query_score_replays=32,max_score_error=maxerr,original_logits_replayed=True,oracle_explicit=True,no_sealed_read=True,no_submission=True,next_action=r['next_action'])
    save(HERE/'COMPLETED_REVIEW.json',report);state('COMPLETE_AUDITED',active_process=False,pid=None,scientific_status=r['status']);log('AUDIT_COMPLETE',**report)
    lines=['R45 completo y auditado: '+r['status'],'Panel:B2001 preexistente, politica elegida enA; no reserva de confirmacion independiente.']
    for name,vv in r['reports'].items():lines.append(name+': global '+str(vv['all'])+'; timsTOF con extras '+str(vv['targetlike_extra']))
    lines += ['Contrastes: '+json.dumps(r['contrasts']),'El oraculo usa respuestas y NO es un predictor. Este resultado NO mide incremento sobre0.480.',r['next_action']]
    (HERE/'REVIEWED_RESULTS.txt').write_text('\n'.join(lines)+'\n',encoding='utf8')
if __name__=='__main__':main()
