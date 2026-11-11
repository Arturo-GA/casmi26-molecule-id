"""Post-run receipt and metric checks; does not train or alter any frozen output."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common65 import *
import numpy as np,pandas as pd

def main():
    assert not(HERE/'REVIEW_AUDIT.json').exists();res=read(HERE/'RESULTS.json');trained=read(HERE/'TRAINING_COMPLETE.json');scores=read(HERE/'SCORE_FREEZE.json')
    for info in (trained,scores):
        for n,h in info['files'].items():assert sha(HERE/n)==h,n
    assert sha(HERE/'per_query.csv')==res['per_query_sha256'];assert sha(HERE/'SCORE_FREEZE.json')==res['score_freeze_sha256']
    assert trained['utc']<scores['utc']<read(HERE/'LABEL_JOIN.json')['utc']<res['utc']
    events=[c.json.loads(s) for s in (HERE/'training.jsonl').read_text(encoding='utf-8').splitlines()]
    assert [r['step'] for r in events]==list(range(1,2401)) and events[-1]['views']==75642
    first=[events[0]['arms'][a]['ranking_loss'] for a in ARMS];assert max(first)-min(first)<1e-12
    assert trained['encoder_unchanged']
    df=pd.read_csv(HERE/'per_query.csv');assert len(df)==512*4+128*4+512*4+512*5+29
    assert not df.duplicated(['panel','index','arm']).any();maxerr=0.
    for (panel,a),d in df.groupby(['panel','arm']):
        expected=res['reports'][f'{panel}/{a}'];assert len(d)==expected['n']
        for m in ('mrr25','top1','recall25'):maxerr=max(maxerr,abs(float(d[m].mean())-expected[m]))
    assert maxerr<1e-12
    lengths=np.diff(np.load(R32/'data/offsets.npy',mmap_mode='r'))
    repeated={}
    for panel in ('internal','fit_check'):
        pairs=np.load(R63/f'inputs/{panel}_pairs.npy');assert int(lengths[pairs].sum())==scores['counts'][panel]['all_peaks']
        repeated[panel]=int((pairs[:,0]==pairs[:,1]).sum())
    with np.load(R37/'inputs/spectra.npz') as z:assert int(z['offsets'][-1])==scores['counts']['external512']['all_peaks']
    losses={a:dict(first200_mean=float(np.mean([r['arms'][a]['ranking_loss'] for r in events[:200]])),
                   last200_mean=float(np.mean([r['arms'][a]['ranking_loss'] for r in events[-200:]]))) for a in ARMS}
    last_delta=float(np.mean([r['arms']['local']['ranking_loss']-r['arms']['global']['ranking_loss'] for r in events[-200:]]))
    out=dict(status='PASS_POSTRUN_HASH_CHRONOLOGY_AND_METRIC_REPLAY',utc=utc(),rows=len(df),steps=len(events),initial_losses_equal=True,
             encoder_unchanged=True,all_evaluation_peaks_counted=True,repeated_view_pairs=repeated,maximum_metric_replay_error=maxerr,
             training_loss_descriptive_only=losses,last200_local_minus_global_loss=last_delta,results_sha256=sha(HERE/'RESULTS.json'),no_training=True,no_new_labels=True)
    save(HERE/'REVIEW_AUDIT.json',out);print(c.json.dumps(out),flush=True)
if __name__=='__main__':main()
