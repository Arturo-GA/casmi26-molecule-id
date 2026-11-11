import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r42_common import *
import numpy as np,pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)
def main():
    start=time.monotonic();freeze=read(HERE/'RUN_FREEZE.json')
    for p,h in freeze['files'].items():assert sha(ROOT/p)==h,p
    train=read(HERE/'TRAINING_COMPLETE.json');assert train['steps']==read(HERE/'prepared.json')['total_steps']==4210
    assert train['views_per_arm']==131072 and train['cpu_threads']==1 and train['peak_gpu_gib']<=6
    for a in ARMS:
        hist=train['internal_history'];initial=hist[0]['arms'][a];best=dict(epoch=0,**initial)
        for row in hist[1:]:
            v=row['arms'][a]
            if v['open_mrr']>=initial['open_mrr']-.01 and v['conditional_mrr']>best['conditional_mrr']+1e-10:best=dict(epoch=row['epoch'],**v)
        assert best==train['selection'][a]
        assert sha(HERE/f'models/{a}_best.pt')==train['selected_hashes'][a]
    pred=read(HERE/'prediction_freeze.json')
    for name,h in pred['files'].items():
        p=HERE/'predictions'/name;assert sha(p)==h;assert np.isfinite(np.load(p,mmap_mode='r')).all()
    ids=np.load(R34/'inputs/development_ids.npy');meta=pd.read_parquet(R32/'data/training_identities.parquet').iloc[ids];keys=read(R35/'ranking/identity_keys.json');keymap={k:i for i,k in enumerate(keys)}
    metric=loadz(HERE/'evaluation/final/own_metrics.npz');checked=0
    for filename,slot in [('own_scores.npz','primary'),('conditional_scores.npz','conditional')]:
        z=loadz(HERE/'evaluation/final'/filename)
        for q in range(len(ids)):
            lo,hi=z['offsets'][q:q+2];hit=np.flatnonzero(z['keys'][lo:hi]==keymap[meta.iloc[q].key])
            for j in range(4):
                expected=np.zeros(4)
                if len(hit):
                    scores=z['scores'][lo:hi,j];s=scores[hit[0]];r0=np.count_nonzero(scores>s+1e-6);nt=np.count_nonzero(np.abs(scores-s)<=1e-6)
                    expected=np.mean([[1/r if r<=25 else 0,r==1,r<=3,r<=25] for r in range(r0+1,r0+nt+1)],axis=0)
                np.testing.assert_allclose(expected,metric[slot][j,q],rtol=0,atol=1e-12);checked+=1
    raw=read(HERE/'RESULTS.json');assert read(HERE/'checks/completed_gpu_replay.json')['status']=='PASS'
    own=raw['own'];valid=own['initial_open_guard'] and all(all(x.values()) for x in own['gates'].values())
    assert valid==(raw['status']=='POSITIVE_COMPONENT_DEVELOPMENT')
    result=dict(status='COMPLETE_AUDITED',utc=utc(),seconds=time.monotonic()-start,source_pins=len(freeze['files']),
        independently_reconstructed_rankings=checked,gpu_replay='PASS',selection_reconstructed=True,scientific_status=raw['status'],
        not_independent_human_review=True,no_submission=True,no_sealed_access=True,
        next_action='PREPARE_MATCHED_0480_TRANSFER' if valid else 'NEXT_HYPOTHESIS_FINGERPRINT_SCORE_CALIBRATION_OR_NEW_DOMAIN_VALIDATION')
    save(HERE/'COMPLETED_REVIEW.json',result);save(HERE/'DECISION.json',dict(utc=utc(),adopt_public=False,component_positive=valid,next_action=result['next_action']))
    lines=['R42 COMPLETO Y AUDITADO','Tres brazos: continuacion, bits aleatorios igualados y bits discriminantes.',
      'Estado cientifico: '+raw['status'],'Entrenamiento: %.1f minutos; pico GPU %.3fGiB.'%(train['seconds']/60,train['peak_gpu_gib']),
      'Desarrollo observado; no confirmacion independiente ni score Kaggle.']
    for a,r in own['reports'].items():lines.append(a+': abierta MRR %.6f, Top1 %.4f; dentro de formula MRR %.6f.'%(r['open']['mrr25'],r['open']['top1'],r['conditional']['mrr25']))
    for a,r in own['contrasts'].items():lines.append('Focal menos '+a+': MRR condicional '+str(r['conditional']['mrr25'])+'; abierta '+str(r['open']['mrr25']))
    lines.extend(['No enviar automaticamente este componente: falta demostrar aporte sobre0.480.',result['next_action']])
    (HERE/'REVIEWED_RESULTS.txt').write_text('\n'.join(lines)+'\n',encoding='utf8');state('COMPLETE_AUDITED',active_process=False,pid=None,scientific_status=raw['status']);log('AUDIT_COMPLETE',**result)
if __name__=='__main__':main()
